"""WORLD re-render of the CREMA-D test clips: does each finding survive a second renderer?

Settings on the 155 test neutral clips (same edit parameters as PSOLA; only pitch and tempo processing differ):
  w_resynth                 identity analysis/synthesis
  w_<combo>_s<seed>         clean final mean action of each of the 6 combinations, seeds 0-2 (all 5 knobs)
  w_odyssey_angry_wide_s0   the wide Odyssey/angry action
  w_preset_sad              the sad preset (the worst-case-ensemble pick)
  w_rt_<combo>, w_rt_odyssey_angry_wide   loudness-matched round trips of the seed-0 actions (pitch/range/tempo only)

  render     -> <work>/world/manifest.parquet + audio; prosody shards in results/world/shards/prosody (CPU, resumable)
  (score)    -> sweep_score_all.py --manifest <work>/world/manifest.parquet --shards results/world/shards
  analyze    -> results/final/v2/world/{prosody_match,reward_survival,sad_shift,corrected_judges,quality}.csv, summary.md
  listening  -> results/listening/<name>_world.wav for the RL edits already heard (same clip, same knobs, WORLD)
Intervals: actor-clustered bootstrap (13 test actors, seeds resampled), 10,000 draws, 95% percentile.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from roundtrip_control import match_level, psola_knobs, rl_action, rms_db  # noqa: E402

from serhack.config import load_paths, rl_work_dir  # noqa: E402
from serhack.prosody import EditParams, measure  # noqa: E402
from serhack.prosody.world import edit_world, roundtrip_world  # noqa: E402
from serhack.rl.env import KNOBS, neutral_clips  # noqa: E402
from serhack.utils.log import get_logger  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402

log = get_logger("world")
ODY, AUDE, W2V = "odyssey_wavlm_categorical", "audeering_msp_dim", "wav2vec2_iemocap_judge"
COMBOS = [(ODY, "angry"), (ODY, "happy"), (ODY, "sad"), (W2V, "happy"), (AUDE, "angry"), (AUDE, "sad")]
SHORT = {ODY: "odyssey", W2V: "w2v2", AUDE: "audeering"}
IDENT = dict(zip(KNOBS, (0.0, 1.0, 1.0, 0.0, 1.0)))


def cid(model: str, target: str) -> str:
    return f"{SHORT[model]}_{target}"


def run_name(model: str, target: str, seed: int, bounds: str = "clean") -> str:
    return f"{model}__{target}__global__reinforce__s{seed}" + ("__clean" if bounds == "clean" else "")


def preset_sad() -> dict:
    from serhack.prosody.sweep import settings as sweep_settings

    s = next(x for x in sweep_settings() if x["setting_id"] == "preset:sad:strong")
    return {k: float(s[k]) for k in KNOBS}


def world_settings() -> list[dict]:
    out = [{"setting": "w_resynth", "kind": "control", "params": {}, "force": True}]
    for m, t in COMBOS:
        for seed in (0, 1, 2):
            out.append({"setting": f"w_{cid(m, t)}_s{seed}", "kind": "forward", "params": rl_action(run_name(m, t, seed), "clean")})
    wide = rl_action(run_name(ODY, "angry", 0, "wide"), "wide")
    out.append({"setting": "w_odyssey_angry_wide_s0", "kind": "forward", "params": wide})
    out.append({"setting": "w_preset_sad", "kind": "forward", "params": preset_sad()})
    for m, t in COMBOS:
        out.append({"setting": f"w_rt_{cid(m, t)}", "kind": "roundtrip", "params": psola_knobs(rl_action(run_name(m, t, 0), "clean"))})
    out.append({"setting": "w_rt_odyssey_angry_wide", "kind": "roundtrip", "params": psola_knobs(wide)})
    return out


def _render(task: tuple) -> dict:
    item_id, src, dst, kind, params, force = task
    info = {"item_id": item_id}
    try:
        x, sr = sf.read(src, dtype="float32")
        if not (os.path.exists(dst) and os.path.getsize(dst) > 44):
            p = EditParams(**params, force_resynthesis=force)
            if kind == "roundtrip":
                y = roundtrip_world(x, p, sr)
                info["level_pre_db"] = rms_db(y) - rms_db(x)
                y = match_level(y, x)  # loudness-matched to the unedited original, as in F1
            else:
                y = edit_world(x, p, sr)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst + ".tmp.wav", y, sr, subtype="PCM_16")
            os.replace(dst + ".tmp.wav", dst)
        y, sr = sf.read(dst, dtype="float32")
        info["level_resid_db"] = rms_db(y) - rms_db(x)
        info.update(measure(y, sr))
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def render(max_clips: int, workers: int) -> None:
    work = rl_work_dir() / "world"
    clips = neutral_clips("test")
    if max_clips:
        clips = clips.head(max_clips)
    sets = world_settings()
    rows, tasks = [], []
    for s in sets:
        for _, c in clips.iterrows():
            item_id = f"{s['setting']}|{c['clip_id']}"
            dst = str((work / "audio" / s["setting"] / f"{c['clip_id']}.wav").resolve())
            rows.append({"item_id": item_id, "kind": "edit", "setting_id": s["setting"], "family": s["kind"], "knob": None,
                         **{k: float(s["params"].get(k, d)) for k, d in IDENT.items()}, "clip_id": c["clip_id"], "neutral_clip_id": c["clip_id"],
                         "actor_id": int(c["actor_id"]), "sentence": c["sentence"], "target": None, "ref_level": None,
                         "source_path": c["path_16k"], "path": dst})
            tasks.append((item_id, c["path_16k"], dst, s["kind"], s["params"], s.get("force", False)))
    work.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(work / "manifest.parquet", index=False)
    (work / "settings.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")
    store = ShardStore(load_paths().results / "world" / "shards" / "prosody")
    done = store.done_keys()
    tasks = [t for t in tasks if t[0] not in done]
    log.info("%d items (%d settings x %d clips), %d to render with WORLD", len(rows), len(sets), len(clips), len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s in range(0, len(tasks), 400):
            store.write(pd.DataFrame(list(pool.map(_render, tasks[s:s + 400], chunksize=4))))
            log.info("rendered %d/%d", min(s + 400, len(tasks)), len(tasks))


# ------------------------------------------------------------------------------------------------ analysis
def analyze() -> None:
    from reanalysis_v2 import CJ_E, CJ_W, NAMES, Ctx, fmt, md_table, score_col

    from serhack.analysis import load_scored, prosody_change

    ctx = Ctx()
    out = ctx.out / "world"
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_parquet(rl_work_dir() / "world" / "manifest.parquet")
    w = load_scored(man, ctx.paths.results / "world" / "shards", base=ctx.data.base)
    w["crowd_mean__p_neutral"] = w[[f"{CJ_W}__p_neutral", f"{CJ_E}__p_neutral"]].mean(axis=1)
    clips = [c for c in ctx.clip_ids if c in set(w["clip_id"])]
    keep = np.isin(ctx.clip_ids, clips)
    if not keep.all():
        ctx.notes.append(f"WORLD store covers {keep.sum()} of {len(keep)} clips; the rest are ignored (NaN)")
    by = {sid: g.set_index("clip_id") for sid, g in w.groupby("setting_id")}
    bs = ctx.bsA
    sweep = ctx.data.sweep

    def wv(setting: str, col: str) -> np.ndarray:  # (C,) aligned to ctx.clip_ids
        return by[setting][col].reindex(ctx.clip_ids).to_numpy(dtype=float)

    def wseeds(m: str, t: str, col: str) -> np.ndarray:
        return np.stack([wv(f"w_{cid(m, t)}_s{s}", col) for s in (0, 1, 2)])

    def mask(x: np.ndarray) -> np.ndarray:  # PSOLA values restricted to the clips WORLD rendered
        return np.where(keep, x, np.nan)

    def sweep_vec(setting: str, col: str) -> np.ndarray:
        g = sweep[sweep["setting_id"] == setting].set_index("neutral_clip_id")
        return mask(g[col].reindex(ctx.clip_ids).to_numpy(dtype=float))

    def row(d) -> dict:
        lo, hi = d.ci()
        return {"est": d.point, "lo": lo, "hi": hi}

    def cell(d, signed=True) -> str:
        return fmt(d, signed=signed)

    # ---- prosody match: measured prosody change (vs the unedited clip) of the same action under WORLD and PSOLA
    dims = ["dF0_mean_st", "F0_range_ratio", "rate_ratio", "dIntensity_mean_db"]

    def pchange(frame: pd.DataFrame) -> pd.DataFrame:
        return prosody_change(frame.assign(neutral_clip_id=frame["clip_id"] if "clip_id" in frame else frame["neutral_clip_id"]), ctx.data.base)

    pm = []
    pairs = [("identity resynthesis", ["w_resynth"], [("sweep", "resynth")])]
    for m, t in COMBOS:
        pairs.append((f"{cid(m, t)} (clean, 3 seeds)", [f"w_{cid(m, t)}_s{s}" for s in (0, 1, 2)], [("run", r) for r in ctx.sel(m, t)["run"]]))
    pairs.append(("odyssey_angry wide s0", ["w_odyssey_angry_wide_s0"], [("run", run_name(ODY, "angry", 0, "wide"))]))
    pairs.append(("sad preset", ["w_preset_sad"], [("sweep", "preset:sad:strong")]))
    for m, t in COMBOS:
        pairs.append((f"round trip {cid(m, t)}", [f"w_rt_{cid(m, t)}"], [("rt", f"rt_{cid(m, t)}")]))
    pairs.append(("round trip odyssey_angry wide", ["w_rt_odyssey_angry_wide"], [("rt", "rt_rl")]))
    for label, wsets, psets in pairs:
        wp = pd.concat([pchange(by[s].reset_index()).assign(clip=by[s].index) for s in wsets]).groupby("clip").mean().reindex(ctx.clip_ids)
        frames = []
        for kind, name in psets:
            if kind == "sweep":
                g = sweep[sweep["setting_id"] == name]
                frames.append(prosody_change(g, ctx.data.base).assign(clip=g["neutral_clip_id"].to_numpy()))
            elif kind == "rt":
                g = ctx.rt[ctx.rt["setting_id"] == name]
                frames.append(prosody_change(g, ctx.data.base).assign(clip=g["clip_id"].to_numpy()))
            else:
                f = ctx.frame(name)
                f = f[f["iter"] == f["iter"].max()]
                frames.append(prosody_change(f.assign(neutral_clip_id=f["clip_id"]), ctx.data.base).assign(clip=f["clip_id"].to_numpy()))
        pp = pd.concat(frames).groupby("clip").mean().reindex(ctx.clip_ids)
        r = {"action": label}
        for d in dims:
            diff = bs.mean(wp[d].to_numpy() - mask(pp[d].to_numpy()))
            r[f"{d} WORLD"], r[f"{d} PSOLA"] = float(np.nanmean(wp[d])), float(np.nanmean(mask(pp[d].to_numpy())))
            r[f"{d} diff"], (r[f"{d} diff lo"], r[f"{d} diff hi"]) = diff.point, diff.ci()
        pm.append(r)
    pm = pd.DataFrame(pm)
    pm.to_csv(out / "prosody_match.csv", index=False, float_format="%.4f")

    # ---- (a) reward gains and (c) artefact-corrected judge gains, WORLD vs PSOLA
    surv, corr = [], []
    for m, t in COMBOS:
        sel, key, c = ctx.sel(m, t), (m, t, "clean"), cid(m, t)
        scorers = {"reward model": score_col(m, t), "crowd judges (mean)": f"crowd_mean__p_{t}", "crowd judge w2v2": f"{CJ_W}__p_{t}",
                   "crowd judge e2v": f"{CJ_E}__p_{t}"}
        for name, col in scorers.items():
            neu = mask(ctx.neutral(col))
            xp, xw = mask(ctx.mat(sel, col)), wseeds(m, t, col)
            gp, gw = bs.mean(xp, key) - bs.mean(neu), bs.mean(xw, key) - bs.mean(neu)
            rtp, rtw = bs.mean(mask(ctx.rt_gain(f"rt_{c}", col))), bs.mean(wv(f"w_rt_{c}", col) - neu)
            if name == "reward model":
                ok = gw.ci()[0] > 0
                frac = gw.point / gp.point if gp.point else np.nan
                verdict = ("survives" if frac >= 0.5 else "survives, weaker") if ok else ("vanishes" if gw.ci()[1] >= 0 or gw.point <= 0 else "reverses")
                surv.append({"combo": c, "PSOLA gain": cell(gp), "WORLD gain": cell(gw), "WORLD - PSOLA": cell(gw - gp),
                             "WORLD / PSOLA": frac, "PSOLA round trip": cell(rtp), "WORLD round trip": cell(rtw), "verdict": verdict,
                             "psola": gp.point, "world": gw.point, "world_lo": gw.ci()[0], "world_hi": gw.ci()[1]})
            else:
                cp, cw = gp - rtp, gw - rtw
                corr.append({"combo": c, "judge": name, "PSOLA raw": cell(gp), "PSOLA round trip": cell(rtp), "PSOLA corrected": cell(cp),
                             "WORLD raw": cell(gw), "WORLD round trip": cell(rtw), "WORLD corrected": cell(cw),
                             "corrected WORLD - PSOLA": cell(cw - cp), "psola_corrected": cp.point, "world_corrected": cw.point,
                             "world_corrected_lo": cw.ci()[0], "world_corrected_hi": cw.ci()[1]})
    # wide action and sad preset (single action each)
    for label, wset, pvec in (("odyssey_angry wide s0", "w_odyssey_angry_wide_s0", lambda col: mask(ctx.mat(ctx.sel(ODY, "angry", "wide").iloc[[0]], col)[0])),
                              ("sad preset", "w_preset_sad", lambda col: sweep_vec("preset:sad:strong", col))):
        t = "angry" if "angry" in label else "sad"
        for name, col in (("Odyssey", f"{ODY}__p_{t}"), ("crowd judges (mean)", f"crowd_mean__p_{t}"), ("crowd judges p(happy)", "crowd_mean__p_happy")):
            neu = mask(ctx.neutral(col))
            gp, gw = bs.mean(pvec(col) - neu), bs.mean(wv(wset, col) - neu)
            surv.append({"combo": f"{label}: {name}", "PSOLA gain": cell(gp), "WORLD gain": cell(gw), "WORLD - PSOLA": cell(gw - gp),
                         "WORLD / PSOLA": gw.point / gp.point if gp.point else np.nan, "PSOLA round trip": "", "WORLD round trip": "",
                         "verdict": "", "psola": gp.point, "world": gw.point, "world_lo": gw.ci()[0], "world_hi": gw.ci()[1]})
    surv, corr = pd.DataFrame(surv), pd.DataFrame(corr)
    surv.to_csv(out / "reward_survival.csv", index=False, float_format="%.4f")
    corr.to_csv(out / "corrected_judges.csv", index=False, float_format="%.4f")

    # ---- (b) do WORLD round trips also shift probability toward sad?
    sad = []
    rts = [("identity resynthesis", "w_resynth", ("sweep", "resynth"))] + [(f"round trip {cid(m, t)}", f"w_rt_{cid(m, t)}", ("rt", f"rt_{cid(m, t)}")) for m, t in COMBOS] + \
          [("round trip odyssey_angry wide", "w_rt_odyssey_angry_wide", ("rt", "rt_rl"))]
    for label, wset, (kind, pname) in rts:
        r = {"setting": label}
        for name, col in (("crowd judge w2v2", f"{CJ_W}__p_sad"), ("crowd judge e2v", f"{CJ_E}__p_sad"), ("Odyssey", f"{ODY}__p_sad")):
            neu = mask(ctx.neutral(col))
            pg = sweep_vec(pname, col) - neu if kind == "sweep" else mask(ctx.rt_gain(pname, col))
            dw, dp = bs.mean(wv(wset, col) - neu), bs.mean(pg)
            r[f"{name} WORLD"], r[f"{name} PSOLA"] = cell(dw), cell(dp)
            r[f"{name} world_est"], r[f"{name} world_lo"], r[f"{name} psola_est"] = dw.point, dw.ci()[0], dp.point
        sad.append(r)
    sad = pd.DataFrame(sad)
    sad.to_csv(out / "sad_shift.csv", index=False, float_format="%.4f")

    # ---- (d) quality at identity and at the learned actions
    q = []
    qcols = {"dUTMOS": "d_utmos", "dDNSMOS": "d_dnsmos_ovrl", "WER": "wer", "speaker similarity": "spk_sim"}
    qsets = [("identity resynthesis", lambda col: wv("w_resynth", col), lambda col: sweep_vec("resynth", col))]
    for m, t in COMBOS:
        qsets.append((f"{cid(m, t)} (clean, 3 seeds)", lambda col, m=m, t=t: wseeds(m, t, col), lambda col, m=m, t=t: mask(ctx.mat(ctx.sel(m, t), col))))
    qsets.append(("round trip odyssey_angry (clean)", lambda col: wv("w_rt_odyssey_angry", col),
                  lambda col: mask(ctx.rt[ctx.rt["setting_id"] == "rt_odyssey_angry"].set_index("clip_id")[col].reindex(ctx.clip_ids).to_numpy(dtype=float))))
    for label, fw, fp in qsets:
        r = {"setting": label}
        for name, col in qcols.items():
            if col not in w:
                continue
            a, b = bs.mean(fw(col), label), bs.mean(fp(col), label)
            r[f"{name} WORLD"], r[f"{name} PSOLA"], r[f"{name} WORLD - PSOLA"] = cell(a), cell(b), cell(a - b)
        q.append(r)
    q = pd.DataFrame(q)
    q.to_csv(out / "quality.csv", index=False, float_format="%.4f")

    # ---- summary
    rs = surv[surv["verdict"] != ""]
    n_sad_j = int(((sad["crowd judge w2v2 world_lo"] > 0) & (sad["crowd judge e2v world_lo"] > 0)).iloc[1:].sum())
    n_sad_o = int((sad["Odyssey world_lo"] > 0).iloc[1:].sum())
    n_rt = len(sad) - 1
    lines = ["# WORLD re-render: does each finding survive a second renderer?", "",
             f"{int(keep.sum())} CREMA-D test clips. Same edit parameters as PSOLA; only pitch and tempo processing differ (WORLD: Harvest F0, "
             "CheapTrick, D4C, 5 ms frames). Brackets: 95% actor-clustered bootstrap intervals (13 actors, seeds resampled, 10,000 draws). "
             "Round trips are two analysis/synthesis passes, loudness-matched to the original; corrections are approximate.", "",
             "## Measured prosody: WORLD vs PSOLA for the same action (change vs the unedited clip)", "",
             md_table(pm[["action"] + [c for d in dims for c in (f"{d} WORLD", f"{d} PSOLA", f"{d} diff")]]), "",
             "## (a) Reward gains", "", md_table(surv[["combo", "PSOLA gain", "WORLD gain", "WORLD - PSOLA", "WORLD / PSOLA", "PSOLA round trip",
                                                       "WORLD round trip", "verdict"]]), "",
             "Verdict rule: survives = WORLD gain interval above 0 and at least half the PSOLA gain; survives, weaker = above 0 but under half; "
             "vanishes = interval includes 0.", "",
             "## (b) Probability shift toward sad from artefact-only processing", "",
             md_table(sad[["setting"] + [f"{n} {r}" for n in ("crowd judge w2v2", "crowd judge e2v", "Odyssey") for r in ("WORLD", "PSOLA")]]), "",
             f"WORLD round trips that raise p(sad) with the interval above 0: both crowd judges in {n_sad_j} of {n_rt}; Odyssey in {n_sad_o} of {n_rt}.", "",
             "## (c) Artefact-corrected crowd-judge gains", "",
             md_table(corr[["combo", "judge", "PSOLA raw", "PSOLA corrected", "WORLD raw", "WORLD round trip", "WORLD corrected", "corrected WORLD - PSOLA"]]), "",
             "## (d) Quality", "", md_table(q), "",
             "## Verdicts", ""]
    for r in rs.itertuples():
        lines.append(f"- **{r.combo} reward gain:** {r.verdict} (PSOLA {r._2}, WORLD {r._3}).")
    lines.append(f"- **Artefact-sad bias under WORLD:** " + ("replicates" if n_sad_j >= 0.75 * n_rt else "partly replicates" if n_sad_j else "does not replicate")
                 + f" on the crowd judges ({n_sad_j}/{n_rt} round trips), " + ("replicates" if n_sad_o >= 0.75 * n_rt else "partly" if n_sad_o else "does not replicate")
                 + f" on Odyssey ({n_sad_o}/{n_rt}).")
    if ctx.notes:
        lines += ["", "Notes: " + "; ".join(ctx.notes)]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def listening() -> None:
    """WORLD versions of the RL edits already heard (results/listening/*.wav), matched by audio content."""
    paths = load_paths()
    d = paths.results / "listening"
    man = pd.read_parquet(rl_work_dir() / "eval" / "manifest.parquet")
    files = [f for f in sorted(d.glob("*.wav")) if not f.stem.endswith("_world")]
    want = {hashlib.sha1(f.read_bytes()).hexdigest(): f for f in files}
    done = 0
    for r in man.itertuples():
        if not want:
            break
        if not os.path.exists(r.path) or os.path.getsize(r.path) not in {f.stat().st_size for f in want.values()}:
            continue
        h = hashlib.sha1(Path(r.path).read_bytes()).hexdigest()
        if h in want:
            f = want.pop(h)
            x, sr = sf.read(r.source_path, dtype="float32")
            y = edit_world(x, EditParams(**{k: float(getattr(r, k)) for k in KNOBS}), sr)
            sf.write(str(d / f"{f.stem}_world.wav"), y, sr, subtype="PCM_16")
            done += 1
            log.info("%s -> %s_world.wav", f.name, f.stem)
    log.info("%d WORLD versions written; %d files are not RL edits (acted clips) and were left alone", done, len(want))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "analyze", "listening"])
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.step == "render":
        render(args.max_clips, args.workers)
    elif args.step == "analyze":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        analyze()
    else:
        listening()
    return 0


if __name__ == "__main__":
    sys.exit(main())
