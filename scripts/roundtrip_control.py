"""J1: round-trip artefact control (no training).

For every test-split neutral clip, render PSOLA round trips (edit, then inverse; net prosody ~unchanged) and
the matching forward-only edits:
  pitch shift +x / -x, x in {2, 4, 6, 7.8} st;  pitch range xr / x1/r, r in {1.5, 2, 3};  tempo xt / x1/t, t in {1.2, 1.38};
  rl: all PSOLA knobs of the Odyssey/angry seed-0 final mean action (gain and energy contour dropped);
  resynth: identity single-pass PSOLA resynthesis (baseline).
  render   -> <work>/roundtrip/manifest.parquet + audio, prosody shards in results/roundtrip/shards/prosody
  (score)  -> sweep_score_all.py --manifest <work>/roundtrip/manifest.parquet --shards results/roundtrip/shards
  analyze  -> results/roundtrip/{roundtrip_table.csv, residual_prosody.csv, report.txt, roundtrip.png}

--matched (F1): loudness-matched round trips, in <work>/roundtrip_matched and results/roundtrip_matched/. Every clip
is scaled to the integrated RMS level of its unedited original (peak-limited to 0.999; the residual level after
writing 16-bit audio is recorded as level_resid_db, the pre-match loss as level_pre_db). Settings: identity
resynthesis, the single-knob round trips above, the wide Odyssey/angry action, and the seed-0 clean final mean
action of each of the 6 clean-bounds combinations (PSOLA knobs only). analyze --matched compares each
combination's matched round trip with its real RL edit (all 5 knobs, same clips) for the reward model and each
crowd judge separately -> results/roundtrip_matched/{matched_key_table.csv, roundtrip_table.csv, report.txt, ...}.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from serhack.analysis import load_scored, prosody_change, sweep_baseline
from serhack.config import load_paths, rl_work_dir
from serhack.prosody import EditParams, edit, measure
from serhack.prosody.roundtrip import roundtrip
from serhack.rl.env import BOUNDS, KNOBS, neutral_clips, round_knobs
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

log = get_logger("roundtrip")
RL_RUN = "odyssey_wavlm_categorical__angry__global__reinforce__s0"
TARGET_COLS = {
    "Odyssey p(angry)": "odyssey_wavlm_categorical__p_angry", "Odyssey p(happy)": "odyssey_wavlm_categorical__p_happy",
    "Odyssey p(sad)": "odyssey_wavlm_categorical__p_sad", "w2v2 IEMOCAP p(happy)": "wav2vec2_iemocap_judge__p_happy",
    "w2v2 IEMOCAP p(angry)": "wav2vec2_iemocap_judge__p_angry", "audeering arousal": "audeering_msp_dim__arousal",
    "audeering valence": "audeering_msp_dim__valence", "e2v IEMOCAP p(angry)": "emotion2vec_base_iemocap_judge__p_angry",
    "audeering low arousal": "audeering_msp_dim__low_arousal",
    "crowd judges p(angry)": "crowd_mean__p_angry", "crowd judges p(happy)": "crowd_mean__p_happy",
    "crowd judges p(sad)": "crowd_mean__p_sad",
    **{f"crowd {j} p({t})": f"cremad_crowd_judge_{b}__p_{t}" for j, b in (("w2v2", "wav2vec2_base"), ("e2v", "emotion2vec_base"))
       for t in ("angry", "happy", "sad")},
}
# the 6 clean-bounds combinations: (reward model, target, reward-score column)
COMBOS = [("odyssey_wavlm_categorical", "angry", "odyssey_wavlm_categorical__p_angry"),
          ("odyssey_wavlm_categorical", "happy", "odyssey_wavlm_categorical__p_happy"),
          ("odyssey_wavlm_categorical", "sad", "odyssey_wavlm_categorical__p_sad"),
          ("wav2vec2_iemocap_judge", "happy", "wav2vec2_iemocap_judge__p_happy"),
          ("audeering_msp_dim", "angry", "audeering_msp_dim__arousal"),
          ("audeering_msp_dim", "sad", "audeering_msp_dim__low_arousal")]
SHORT = {"odyssey_wavlm_categorical": "odyssey", "wav2vec2_iemocap_judge": "w2v2", "audeering_msp_dim": "audeering"}
LEVEL = {"level before matching (dB)": "level_pre_db", "residual level (dB)": "level_resid_db"}


def combo_run(model: str, target: str) -> str:
    return f"{model}__{target}__global__reinforce__s0__clean"


def combo_id(model: str, target: str) -> str:
    return f"{SHORT[model]}_{target}"


def tag(matched: bool) -> str:
    return "roundtrip_matched" if matched else "roundtrip"
QUALITY = {"dUTMOS": "d_utmos", "dDNSMOS": "d_dnsmos_ovrl", "WER": "wer", "spk_sim": "spk_sim"}


def rl_action(run: str = RL_RUN, bounds: str = "wide") -> dict:
    """Knobs of a run's final mean action (as rendered in its checkpoint evaluation)."""
    from serhack.config import repo_root

    # in scratch smoke runs results/ is redirected; the trained runs live in the real results dir
    for root in (load_paths().results, repo_root() / "results"):
        cks = sorted((root / "rl" / "runs" / run / "checkpoints").glob("ck_*.pt"))
        if cks:
            break
    else:
        raise FileNotFoundError(f"no checkpoints for {run}")
    ck = cks[-1]
    mu = torch.load(ck, weights_only=False)["policy"]["mu"].numpy()
    knobs = round_knobs(BOUNDS[bounds].squash(mu), BOUNDS[bounds])
    return dict(zip(KNOBS, map(float, knobs)))


def psola_knobs(action: dict) -> dict:
    return {k: action[k] for k in ("pitch_shift_st", "pitch_range", "tempo")}


def settings(matched: bool = False) -> list[dict]:
    rlp = psola_knobs(rl_action())
    out = [{"setting": "resynth", "kind": "control", "params": dict(), "force": True}]
    specs = [("pitch", "pitch_shift_st", x) for x in (2, 4, 6, 7.8)] + [("range", "pitch_range", r) for r in (1.5, 2, 3)] + \
            [("tempo", "tempo", t) for t in (1.2, 1.38)]
    if matched:  # round trips only, with "rt_" names (the unmatched set keeps its original "ro_"/"fo_" names)
        out += [{"setting": f"rt_{name}{v:g}", "kind": "roundtrip", "params": {knob: float(v)}} for name, knob, v in specs]
        out.append({"setting": "rt_rl", "kind": "roundtrip", "params": rlp})
        for model, target, _ in COMBOS:
            out.append({"setting": f"rt_{combo_id(model, target)}", "kind": "roundtrip",
                        "params": psola_knobs(rl_action(combo_run(model, target), "clean"))})
        return out
    for name, knob, v in specs:
        for kind in ("roundtrip", "forward"):
            out.append({"setting": f"{kind[:2]}_{name}{v:g}", "kind": kind, "params": {knob: float(v)}})
    out += [{"setting": "rt_rl", "kind": "roundtrip", "params": rlp}, {"setting": "fw_rl", "kind": "forward", "params": rlp}]
    return out


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def match_level(y: np.ndarray, ref: np.ndarray, max_peak: float = 0.999) -> np.ndarray:
    """Scale ``y`` to the integrated RMS level of ``ref``, limited so the peak stays <= max_peak."""
    g = 10 ** ((rms_db(ref) - rms_db(y)) / 20)
    peak = float(np.max(np.abs(y))) * g
    if peak > max_peak:
        g *= max_peak / peak
    return (y * g).astype(np.float32)


def _render(task: tuple) -> dict:
    item_id, src, dst, kind, params, force, matched = task
    info = {"item_id": item_id}
    try:
        x, sr = sf.read(src, dtype="float32")
        p = EditParams(**params, force_resynthesis=force)
        if matched:  # level before matching is recomputed on resume (cheap relative to scoring)
            y = roundtrip(x, p, sr) if kind == "roundtrip" else edit(x, p, sr)
            info["level_pre_db"] = rms_db(y) - rms_db(x)
        if not (os.path.exists(dst) and os.path.getsize(dst) > 44):
            if not matched:
                y = roundtrip(x, p, sr) if kind == "roundtrip" else edit(x, p, sr)
            else:
                y = match_level(y, x)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst + ".tmp.wav", y, sr, subtype="PCM_16")
            os.replace(dst + ".tmp.wav", dst)
        y, sr = sf.read(dst, dtype="float32")
        if matched:
            info["level_resid_db"] = rms_db(y) - rms_db(x)
        info.update(measure(y, sr))
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def render(max_clips: int, workers: int, matched: bool = False) -> None:
    work = rl_work_dir() / tag(matched)
    clips = neutral_clips("test")
    if max_clips:
        clips = clips.head(max_clips)
    rows, tasks = [], []
    sets = settings(matched)
    for s in sets:
        for _, c in clips.iterrows():
            item_id = f"{s['setting']}|{c['clip_id']}"
            dst = str((work / "audio" / s["setting"] / f"{c['clip_id']}.wav").resolve())
            p = {k: s["params"].get(k, d) for k, d in zip(KNOBS, (0.0, 1.0, 1.0, 0.0, 1.0))}
            rows.append({"item_id": item_id, "kind": "edit", "setting_id": s["setting"], "family": s["kind"], "knob": None,
                         **p, "clip_id": c["clip_id"], "neutral_clip_id": c["clip_id"], "actor_id": int(c["actor_id"]),
                         "sentence": c["sentence"], "target": None, "ref_level": None, "source_path": c["path_16k"], "path": dst})
            tasks.append((item_id, c["path_16k"], dst, s["kind"], s["params"], s.get("force", False), matched))
    work.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(work / "manifest.parquet", index=False)
    (work / "settings.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")
    store = ShardStore(load_paths().results / tag(matched) / "shards" / "prosody")
    done = store.done_keys()
    tasks = [t for t in tasks if t[0] not in done]
    log.info("%d items (%d settings x %d clips), %d to render", len(rows), len(sets), len(clips), len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s in range(0, len(tasks), 600):
            store.write(pd.DataFrame(list(pool.map(_render, tasks[s:s + 600], chunksize=8))))


def real_edits(run: str, setting: str, clip_ids, base: pd.DataFrame) -> pd.DataFrame | None:
    """The real RL edit (all 5 knobs; final checkpoint, mean action) from the RL checkpoint evaluation, same clips."""
    paths = load_paths()
    emap_path = paths.results / "rl" / "runs" / run / "eval_map.parquet"
    if not emap_path.is_file():
        return None
    emap = pd.read_parquet(emap_path)
    emap = emap[(emap["iter"] == emap["iter"].max()) & (emap["mode"] == "mean")]
    man = pd.read_parquet(rl_work_dir() / "eval" / "manifest.parquet")
    rl = load_scored(man[man["item_id"].isin(emap["item_id"])], paths.results / "rl" / "eval" / "shards", base=base)
    return rl[rl["clip_id"].isin(clip_ids)].assign(setting_id=setting, family="rl")


def analyze(matched: bool = False) -> None:
    paths = load_paths()
    out = paths.results / tag(matched)
    base = sweep_baseline()
    items = load_scored(pd.read_parquet(rl_work_dir() / tag(matched) / "manifest.parquet"), out / "shards", base=base)
    reals = [("real_rl_edit", RL_RUN)] + ([(f"real_{combo_id(m, t)}", combo_run(m, t)) for m, t, _ in COMBOS] if matched else [])
    rl_parts = [r for r in (real_edits(run, sid, items["clip_id"].unique(), base) for sid, run in reals) if r is not None]
    allitems = pd.concat([items, *rl_parts], ignore_index=True)
    clips = items["clip_id"].unique()
    b = base.loc[clips]

    rows = []
    for sid, g in allitems.groupby("setting_id", sort=False):
        row = {"setting": sid, "family": g["family"].iloc[0], "n": len(g)}
        for name, col in TARGET_COLS.items():
            if col in g:
                row[name] = float((g[col].to_numpy() - b.reindex(g["clip_id"])[col].to_numpy()).mean())
        for name, col in {**QUALITY, **LEVEL}.items():
            if col in g:
                row[name] = float(g[col].mean())
        rows.append(row)
    table = pd.DataFrame(rows).set_index("setting")
    table.round(4).to_csv(out / "roundtrip_table.csv")
    resid = prosody_change(allitems, base).assign(setting=allitems["setting_id"].to_numpy()).groupby("setting").agg(["mean", "std"])
    resid.round(4).to_csv(out / "residual_prosody.csv")
    if matched:
        key_table(allitems, b, table, resid, out)
        return

    lines = [f"J1 ROUND-TRIP ARTEFACT CONTROL ({len(clips)} test neutral clips). Score columns = mean change vs the unedited clip;",
             "quality columns are means (dUTMOS/dDNSMOS already relative to unedited; WER absolute; speaker sim vs unedited).",
             "rt_* = edit then inverse (net prosody ~unchanged, two PSOLA passes); fw_* = forward edit only;",
             "resynth = identity single-pass PSOLA; real_rl_edit = Odyssey/angry s0 final mean action (all 5 knobs).", "",
             table.round(3).to_string(), "", "RESIDUAL PROSODY vs the unedited clip (round trips should be ~0 st / ratio 1):",
             resid.xs("mean", axis=1, level=1).round(3).to_string()]
    if "real_rl_edit" in table.index and "rt_rl" in table.index:
        k = "Odyssey p(angry)"
        rt, fw, real = table.loc["rt_rl", k], table.loc["fw_rl", k], table.loc["real_rl_edit", k]
        lines += ["", f"KEY: Odyssey p(angry) gain from the RL round trip (artefacts only) = {rt:+.3f}; forward PSOLA knobs only = {fw:+.3f};",
                  f"the real RL edit = {real:+.3f}. Artefact-only share of the real gain = {rt / real:.0%}." if real else ""]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # figure: score change from artefacts alone vs forward edit vs real RL edit, per recognizer target
    show = [k for k in TARGET_COLS if k in table.columns]
    sel = [s for s in ("resynth", "rt_rl", "fw_rl", "real_rl_edit") if s in table.index]
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = {"resynth": "#9a9890", "rt_rl": "#eda100", "fw_rl": "#2a78d6", "real_rl_edit": "#eb6834"}
    labels = {"resynth": "identity resynthesis", "rt_rl": "RL round trip (artefacts only)", "fw_rl": "RL PSOLA knobs, forward",
              "real_rl_edit": "real RL edit (all knobs)"}
    w = 0.8 / len(sel)
    for k, s in enumerate(sel):
        xs = np.arange(len(show)) + (k - (len(sel) - 1) / 2) * w
        ax.bar(xs, table.loc[s, show].to_numpy(dtype=float), width=w - 0.02, color=colors[s], label=labels[s])
    ax.axhline(0, color="#1a1a19", lw=0.8)
    ax.set_xticks(range(len(show)), show, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("mean change vs unedited")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Score change from PSOLA artefacts alone (round trip) vs the real edit", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "roundtrip.png", dpi=150)
    plt.close(fig)


def key_table(allitems: pd.DataFrame, b: pd.DataFrame, table: pd.DataFrame, resid: pd.DataFrame, out: Path) -> None:
    """Per combination: target-score gain from the matched round trip (artefacts only) vs the real RL edit,
    for the reward model and each crowd judge separately (mean over clips, 95% CI half-width over clips)."""
    rows = []
    for model, target, col in COMBOS:
        cid = combo_id(model, target)
        scorers = {"reward model": col, "crowd w2v2": f"cremad_crowd_judge_wav2vec2_base__p_{target}",
                   "crowd e2v": f"cremad_crowd_judge_emotion2vec_base__p_{target}"}
        for sname, scol in scorers.items():
            row = {"combo": cid, "scorer": sname}
            for label, sid in (("roundtrip", f"rt_{cid}"), ("real", f"real_{cid}")):
                g = allitems[allitems["setting_id"] == sid]
                if g.empty or scol not in g:
                    continue
                d = g[scol].to_numpy() - b.reindex(g["clip_id"])[scol].to_numpy()
                row[f"{label}_gain"] = float(np.nanmean(d))
                row[f"{label}_ci"] = float(1.96 * np.nanstd(d, ddof=1) / np.sqrt(np.isfinite(d).sum()))
            if "roundtrip_gain" in row and "real_gain" in row:
                row["artefact_share"] = row["roundtrip_gain"] / row["real_gain"] if abs(row["real_gain"]) > 1e-9 else np.nan
            rows.append(row)
    key = pd.DataFrame(rows)
    key.round(4).to_csv(out / "matched_key_table.csv", index=False)
    rt = [s for s in table.index if s.startswith("rt_") or s == "resynth"]
    real = [s for s in table.index if s.startswith("real_")]
    cols = [c for c in (*LEVEL, "dUTMOS", "dDNSMOS", "WER", "spk_sim") if c in table]
    crowd = [c for c in table.columns if c.startswith("crowd ")]
    recs = [c for c in TARGET_COLS if c in table and not c.startswith("crowd ")]
    lines = [f"F1 LOUDNESS-MATCHED ROUND TRIPS ({len(b)} test neutral clips; every round trip RMS-matched to its unedited original).",
             "rt_<combo> = PSOLA knobs (pitch/range/tempo) of the seed-0 clean final mean action, edit then inverse;",
             "real_<combo> = that action as trained (all 5 knobs; not loudness-matched). rt_rl/real_rl_edit = wide Odyssey/angry s0.",
             "", "KEY TABLE: target-score gain vs unedited (mean over clips, +-95% CI over clips), matched round trip vs real RL edit:",
             key.round(3).to_string(index=False), "",
             "LEVEL / QUALITY per setting:", table.loc[rt + real, cols].round(3).to_string(), "",
             "CROWD JUDGES per setting (score change vs unedited):", table[crowd].round(3).to_string(), "",
             "ALL RECOGNIZERS per setting (score change vs unedited):", table[recs].round(3).to_string(), "",
             "RESIDUAL PROSODY vs unedited (round trips should be ~0 st / ratio 1):",
             resid.xs("mean", axis=1, level=1).round(3).to_string()]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "analyze"])
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--matched", action="store_true", help="loudness-matched round trips (F1)")
    args = ap.parse_args()
    render(args.max_clips, args.workers, args.matched) if args.step == "render" else analyze(args.matched)
    return 0


if __name__ == "__main__":
    sys.exit(main())
