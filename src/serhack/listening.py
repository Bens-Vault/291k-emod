"""Blind self-listening kit: stimulus selection, blinding, the offline rating page, and the ratings analysis.

Blinding rules (tested in tests/test_listening.py):
  * every stimulus is re-written as a plain 16-bit WAV under a random 8-hex name; nothing about condition, actor,
    sentence or emotion is in any file name, in the audio header or in the rating page;
  * files are written in trial order, so file timestamps carry no condition information either;
  * the only link back is KEY_DO_NOT_OPEN.json, which the rating page never loads;
  * the ratings CSV holds the opaque name, the answers and a timestamp only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

KEY_NAME = "KEY_DO_NOT_OPEN.json"
CHOICES = ("neutral", "happy", "angry", "sad", "other")
CSV_COLUMNS = ("trial", "name", "emotion", "intensity", "naturalness", "artifact", "plays", "timestamp")


# ------------------------------------------------------------------------------------------------ selection
def pick_cells(clips: pd.DataFrame, cells: list[str], per_cell: int = 4, seed: int = 0) -> dict[str, list[str]]:
    """Assign ``per_cell`` distinct source clips to every cell. Within a cell the clips come from different actors
    and are balanced across sexes where possible; no clip is used twice; actors are used as evenly as possible.

    ``clips`` needs columns clip_id, actor_id, sex. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    pool = clips.sort_values("clip_id").reset_index(drop=True)
    used: set[str] = set()
    load = {a: 0 for a in pool["actor_id"].unique()}
    sexes = sorted(pool["sex"].unique())
    out: dict[str, list[str]] = {}
    for cell in cells:
        chosen, actors = [], set()
        for k in range(per_cell):
            want = sexes[k % len(sexes)]
            cand = pool[~pool["clip_id"].isin(used) & ~pool["actor_id"].isin(actors)]
            pref = cand[cand["sex"] == want]
            cand = pref if len(pref) else cand
            if cand.empty:
                raise ValueError(f"not enough clips for cell {cell!r}")
            least = min(load[a] for a in cand["actor_id"].unique())
            options = sorted(a for a in cand["actor_id"].unique() if load[a] == least)
            actor = options[int(rng.integers(len(options)))]
            rows = cand[cand["actor_id"] == actor]
            clip = rows["clip_id"].iloc[int(rng.integers(len(rows)))]
            chosen.append(clip)
            used.add(clip)
            actors.add(actor)
            load[actor] += 1
        out[cell] = chosen
    return out


# ------------------------------------------------------------------------------------------------ blinding
def opaque_names(n: int, rng: np.random.Generator) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        names.add("".join(f"{int(b):02x}" for b in rng.integers(0, 256, size=4)))
    out = sorted(names)
    rng.shuffle(out)
    return out


def build_kit(stimuli: pd.DataFrame, out_dir: str | Path, seed: int = 0, repeat_fraction: float = 0.10) -> dict:
    """Write the blinded kit. ``stimuli``: one row per stimulus with a ``path`` column plus any descriptive columns
    (emotion, condition, actor, ...), all of which go into the key and nowhere else.

    Returns {"n_trials", "n_stimuli", "n_repeats", "gain_db", "peak_before"}."""
    out_dir = Path(out_dir)
    audio = out_dir / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    for old in audio.glob("*.wav"):
        old.unlink()
    rng = np.random.default_rng(seed)
    stimuli = stimuli.reset_index(drop=True)
    n = len(stimuli)
    n_rep = int(round(repeat_fraction * n))
    reps = sorted(rng.choice(n, size=n_rep, replace=False).tolist()) if n_rep else []
    trials = [(i, False) for i in range(n)] + [(i, True) for i in reps]
    order = rng.permutation(len(trials))
    trials = [trials[k] for k in order]
    for _ in range(200):  # keep a repeat at least 8 trials away from its original
        pos = {}
        bad = False
        for t, (i, _) in enumerate(trials):
            if i in pos and abs(t - pos[i]) < 8:
                bad = True
            pos[i] = t
        if not bad:
            break
        trials = [trials[k] for k in rng.permutation(len(trials))]
    names = opaque_names(len(trials), rng)

    waves = {i: sf.read(str(stimuli.at[i, "path"]), dtype="float32", always_2d=False) for i in range(n)}
    peak = max(float(np.max(np.abs(w))) for w, _ in waves.values())
    gain = min(1.0, 0.999 / peak) if peak > 0 else 1.0  # one global gain for the whole set, only if needed
    gain_db = 20 * math.log10(gain)
    key = {}
    for t, ((i, is_rep), name) in enumerate(zip(trials, names)):
        w, sr = waves[i]
        sf.write(str(audio / f"{name}.wav"), (w * gain).astype(np.float32), sr, subtype="PCM_16")  # plain header, written in trial order
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in stimuli.loc[i].to_dict().items()}
        row = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
        key[name] = {**row, "path": str(row["path"]), "trial": t + 1, "stimulus_index": int(i), "is_repeat": bool(is_rep)}
    (out_dir / KEY_NAME).write_text(json.dumps({"seed": seed, "global_gain_db": gain_db, "stimuli": key}, indent=1), encoding="utf-8")
    (out_dir / "rate.html").write_text(rating_page(names, kit_id=f"{seed}-{names[0]}"), encoding="utf-8")
    return {"n_trials": len(trials), "n_stimuli": n, "n_repeats": n_rep, "gain_db": gain_db, "peak_before": peak}


def rating_page(names: list[str], kit_id: str) -> str:
    return _HTML.replace("__TRIALS__", json.dumps(names)).replace("__KIT__", json.dumps(kit_id))


_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening test</title>
<style>
  :root { --bg:#f6f5f1; --card:#ffffff; --ink:#1c1c1a; --muted:#6b6a64; --line:#d9d7cf; --accent:#2a5fb0; --accent-ink:#ffffff; --warn:#8a5a00; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#161615; --card:#222220; --ink:#ecebe6; --muted:#a3a199; --line:#3a3936; --accent:#7aa7ea; --accent-ink:#10100f; --warn:#e2b45c; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 640px; margin: 0 auto; padding: 24px 16px 64px; }
  h1 { font-size: 20px; margin: 0 0 8px; }
  .note { border-left: 3px solid var(--warn); padding: 8px 12px; color: var(--muted); font-size: 14px; margin-bottom: 20px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 20px; }
  .progress { display:flex; justify-content:space-between; align-items:baseline; color:var(--muted); font-size:14px; margin-bottom:12px; }
  .bar { height:4px; background:var(--line); border-radius:2px; margin-bottom:20px; overflow:hidden; }
  .bar > div { height:100%; background:var(--accent); width:0; }
  fieldset { border:0; padding:0; margin: 20px 0 0; }
  legend { font-weight:600; margin-bottom:8px; padding:0; }
  .opts { display:flex; flex-wrap:wrap; gap:8px; }
  .opts label { border:1px solid var(--line); border-radius:8px; padding:8px 14px; cursor:pointer; min-width:48px; text-align:center; user-select:none; }
  .opts input { position:absolute; opacity:0; pointer-events:none; }
  .opts label:has(input:checked) { background:var(--accent); color:var(--accent-ink); border-color:var(--accent); }
  .opts label:has(input:focus-visible) { outline:2px solid var(--accent); outline-offset:2px; }
  .scale small { display:block; color:var(--muted); margin-top:6px; }
  button { font:inherit; border-radius:8px; border:1px solid var(--line); background:var(--card); color:var(--ink); padding:10px 18px; cursor:pointer; }
  button.primary { background:var(--accent); color:var(--accent-ink); border-color:var(--accent); font-weight:600; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-top:24px; }
  .check { display:flex; gap:8px; align-items:center; margin-top:20px; }
  .hint { color:var(--muted); font-size:14px; }
  .foot { margin-top:20px; display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
</style>
</head>
<body>
<main>
  <h1>Listening test</h1>
  <div class="note">Use headphones. Set a comfortable volume now and keep it fixed for the whole session. Rate in one sitting if you can. There is no way to go back to an earlier clip.</div>
  <div class="card" id="card">
    <div class="progress"><span id="count"></span><span id="saved" class="hint"></span></div>
    <div class="bar"><div id="fill"></div></div>
    <div id="trial">
      <div class="row" style="margin-top:0">
        <button class="primary" id="play" type="button">Play</button>
        <span class="hint" id="plays"></span>
      </div>
      <audio id="audio" preload="auto"></audio>
      <fieldset><legend>Which emotion do you hear?</legend>
        <div class="opts" id="emotion"></div>
      </fieldset>
      <fieldset class="scale"><legend>How strong is that emotion?</legend>
        <div class="opts" id="intensity"></div><small>1 = barely there, 5 = very strong</small>
      </fieldset>
      <fieldset class="scale"><legend>How natural does the voice sound?</legend>
        <div class="opts" id="naturalness"></div><small>1 = clearly artificial, 5 = fully natural</small>
      </fieldset>
      <label class="check"><input type="checkbox" id="artifact"> I hear a processing artifact</label>
      <div class="row">
        <button class="primary" id="next" type="button" disabled>Next</button>
        <span class="hint" id="why">Play the clip and answer all three questions.</span>
      </div>
    </div>
    <div id="done" hidden>
      <p><strong>All clips rated.</strong> Download the CSV and keep it with the kit.</p>
    </div>
  </div>
  <div class="foot">
    <button id="csv" type="button">Download ratings (CSV)</button>
    <button id="reset" type="button">Start over</button>
    <span class="hint" id="status"></span>
  </div>
</main>
<script>
const TRIALS = __TRIALS__;
const KIT = __KIT__;
const STORE = "listening-" + KIT;
const CHOICES = ["neutral", "happy", "angry", "sad", "other"];
const $ = (id) => document.getElementById(id);
let state = { answers: [] };
try { const s = JSON.parse(localStorage.getItem(STORE) || "null"); if (s && Array.isArray(s.answers)) state = s; } catch (e) {}
let plays = 0;

function radios(id, values) {
  $(id).innerHTML = values.map((v) => `<label><input type="radio" name="${id}" value="${v}">${v}</label>`).join("");
  $(id).addEventListener("change", check);
}
radios("emotion", CHOICES); radios("intensity", [1, 2, 3, 4, 5]); radios("naturalness", [1, 2, 3, 4, 5]);
const picked = (id) => { const e = document.querySelector(`input[name=${id}]:checked`); return e ? e.value : null; };

function check() {
  const ok = plays > 0 && picked("emotion") && picked("intensity") && picked("naturalness");
  $("next").disabled = !ok;
  $("why").textContent = ok ? "" : (plays ? "Answer all three questions." : "Play the clip and answer all three questions.");
}
function save() {
  try { localStorage.setItem(STORE, JSON.stringify(state)); $("saved").textContent = "progress saved"; }
  catch (e) { $("saved").textContent = "could not save progress in this browser"; }
}
function show() {
  const i = state.answers.length, n = TRIALS.length;
  $("fill").style.width = (100 * i / n) + "%";
  if (i >= n) { $("trial").hidden = true; $("done").hidden = false; $("count").textContent = `${n} of ${n} done`; return; }
  $("count").textContent = `Clip ${i + 1} of ${n}`;
  plays = 0; $("plays").textContent = ""; $("play").textContent = "Play";
  $("audio").src = "audio/" + TRIALS[i] + ".wav";
  document.querySelectorAll("#trial input[type=radio]").forEach((e) => { e.checked = false; });
  $("artifact").checked = false;
  check();
}
$("play").addEventListener("click", () => { const a = $("audio"); a.currentTime = 0; a.play(); });
$("audio").addEventListener("play", () => { plays += 1; $("plays").textContent = `played ${plays}×`; $("play").textContent = "Replay"; check(); });
$("audio").addEventListener("error", () => { $("status").textContent = "Audio file could not be loaded. Open this page from its own folder."; });
$("next").addEventListener("click", () => {
  const i = state.answers.length;
  state.answers.push({ trial: i + 1, name: TRIALS[i], emotion: picked("emotion"), intensity: picked("intensity"),
    naturalness: picked("naturalness"), artifact: $("artifact").checked ? 1 : 0, plays: plays, timestamp: new Date().toISOString() });
  $("audio").pause(); save(); show();
});
$("csv").addEventListener("click", () => {
  const cols = ["trial", "name", "emotion", "intensity", "naturalness", "artifact", "plays", "timestamp"];
  const text = [cols.join(",")].concat(state.answers.map((a) => cols.map((c) => a[c]).join(","))).join("\\n") + "\\n";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  link.download = "ratings.csv"; document.body.appendChild(link); link.click(); link.remove();
  $("status").textContent = `${state.answers.length} of ${TRIALS.length} ratings downloaded`;
});
$("reset").addEventListener("click", () => {
  if (confirm("Delete all ratings saved in this browser and start again?")) { state = { answers: [] }; save(); $("trial").hidden = false; $("done").hidden = true; show(); }
});
show();
</script>
</body>
</html>
"""


# ------------------------------------------------------------------------------------------------ analysis
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_ratings(csv_path: str | Path, key_path: str | Path) -> pd.DataFrame:
    """Ratings joined with the key (one row per rated trial)."""
    r = pd.read_csv(csv_path, dtype={"name": str})
    missing = set(CSV_COLUMNS) - set(r.columns)
    if missing:
        raise ValueError(f"ratings CSV is missing columns {sorted(missing)}")
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))["stimuli"]
    unknown = sorted(set(r["name"]) - set(key))
    if unknown:
        raise ValueError(f"{len(unknown)} rated names are not in the key (wrong kit?): {unknown[:3]}")
    if r["name"].duplicated().any():
        raise ValueError("a clip was rated more than once")
    k = pd.DataFrame.from_dict(key, orient="index").rename_axis("name").reset_index().drop(columns=["trial"])
    df = r.merge(k, on="name", how="left", suffixes=("", "_target"))
    return df.rename(columns={"emotion": "heard", "emotion_target": "target"})


def _prop(mask: pd.Series) -> dict:
    k, n = int(mask.sum()), int(len(mask))
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": 100 * k / n if n else float("nan"), "lo": 100 * lo, "hi": 100 * hi}


def condition_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, cond), g in df.groupby(["target", "condition"], sort=False):
        t, a = _prop(g["heard"] == target), _prop(g["artifact"] == 1)
        row = {"target": target, "condition": cond, "n": len(g), "pct_target": t["pct"], "pct_target_lo": t["lo"], "pct_target_hi": t["hi"],
               "mean_intensity": g["intensity"].mean(), "mean_intensity_when_target": g.loc[g["heard"] == target, "intensity"].mean(),
               "mean_naturalness": g["naturalness"].mean(), "pct_artifact": a["pct"], "pct_artifact_lo": a["lo"], "pct_artifact_hi": a["hi"]}
        for c in CHOICES:
            row[f"pct_heard_{c}"] = 100 * float((g["heard"] == c).mean())
        if "judge_argmax" in g:
            row["pct_agree_with_crowd_judges"] = 100 * float((g["heard"] == g["judge_argmax"]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def self_consistency(df: pd.DataFrame) -> dict:
    from serhack.metrics.classification import cohen_kappa

    pairs = []
    for _, g in df.groupby("stimulus_index"):
        if len(g) == 2 and g["is_repeat"].sum() == 1:
            a, b = g[~g["is_repeat"]].iloc[0], g[g["is_repeat"]].iloc[0]
            pairs.append((a, b))
    if not pairs:
        return {"n_pairs": 0}
    first, second = [a["heard"] for a, _ in pairs], [b["heard"] for _, b in pairs]
    return {"n_pairs": len(pairs), "emotion_agreement": float(np.mean([x == y for x, y in zip(first, second)])),
            "emotion_kappa": cohen_kappa(first, second, list(CHOICES)),
            "intensity_mad": float(np.mean([abs(a["intensity"] - b["intensity"]) for a, b in pairs])),
            "naturalness_mad": float(np.mean([abs(a["naturalness"] - b["naturalness"]) for a, b in pairs])),
            "artifact_agreement": float(np.mean([a["artifact"] == b["artifact"] for a, b in pairs]))}


def compare(df: pd.DataFrame, target: str, cond_a: str, cond_b: str, heard: str | None = None) -> dict:
    """Share of clips heard as ``heard`` (default: the target) in condition a vs b, with Wilson CIs and Fisher's exact test."""
    from scipy.stats import fisher_exact

    heard = heard or target
    a = df[(df["target"] == target) & (df["condition"] == cond_a)]
    b = df[(df["target"] == target) & (df["condition"] == cond_b)]
    pa, pb = _prop(a["heard"] == heard), _prop(b["heard"] == heard)
    p = fisher_exact([[pa["k"], pa["n"] - pa["k"]], [pb["k"], pb["n"] - pb["k"]]])[1] if pa["n"] and pb["n"] else float("nan")
    return {"target": target, "heard_as": heard, "a": cond_a, "b": cond_b,
            "a_pct": pa["pct"], "a_ci": f"[{pa['lo']:.0f}, {pa['hi']:.0f}]", "a_n": pa["n"],
            "b_pct": pb["pct"], "b_ci": f"[{pb['lo']:.0f}, {pb['hi']:.0f}]", "b_n": pb["n"], "fisher_p": p,
            "a_mean_intensity": a["intensity"].mean(), "b_mean_intensity": b["intensity"].mean()}
