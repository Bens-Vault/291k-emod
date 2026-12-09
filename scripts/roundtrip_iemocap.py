"""G3: loudness-matched PSOLA round trips on the IEMOCAP Session 5 source clips (same method as F1).

Settings (PSOLA knobs only, edit then inverse, every clip RMS-matched to its unedited original):
  resynth          identity single-pass resynthesis
  rt_g2_<combo>    seed-0 final mean action of the IEMOCAP-trained run (G2: odyssey_angry, w2v2_happy)
  rt_g1_<combo>    seed-0 final clean mean action of the CREMA-D run applied zero-shot (G1 combinations)
real_g2_* / real_g1_* are the matching real edits (all 5 knobs, not loudness-matched) from the IEMOCAP eval store.
  render   -> <work>/roundtrip_iemocap/manifest.parquet + audio; prosody in results/generalization/roundtrip/shards
  (score)  -> sweep_score_all.py --manifest <work>/roundtrip_iemocap/manifest.parquet --shards results/generalization/roundtrip/shards
  analyze  -> results/generalization/roundtrip/{key_table.csv, roundtrip_table.csv, residual_prosody.csv, report.txt}
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from serhack.analysis import load_scored, prosody_change
from serhack.config import load_paths, rl_work_dir
from serhack.generalization import baseline, identity_embeddings
from serhack.rl.env import KNOBS, neutral_clips
from serhack.rl.evalset import eval_dirs
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roundtrip_control import LEVEL, QUALITY, _render, psola_knobs, rl_action  # noqa: E402

log = get_logger("roundtrip_iemocap")
SHORT = {"odyssey_wavlm_categorical": "odyssey", "wav2vec2_iemocap_judge": "w2v2", "audeering_msp_dim": "audeering"}
REWARD_COL = {("odyssey_wavlm_categorical", "angry"): "odyssey_wavlm_categorical__p_angry",
              ("odyssey_wavlm_categorical", "sad"): "odyssey_wavlm_categorical__p_sad",
              ("wav2vec2_iemocap_judge", "happy"): "wav2vec2_iemocap_judge__p_happy",
              ("audeering_msp_dim", "angry"): "audeering_msp_dim__arousal",
              ("odyssey_wavlm_categorical", "happy"): "odyssey_wavlm_categorical__p_happy",
              ("audeering_msp_dim", "sad"): "audeering_msp_dim__low_arousal"}
G1 = [("odyssey_wavlm_categorical", "angry"), ("odyssey_wavlm_categorical", "sad"), ("wav2vec2_iemocap_judge", "happy"),
      ("audeering_msp_dim", "angry")]
G2 = [("odyssey_wavlm_categorical", "angry"), ("wav2vec2_iemocap_judge", "happy")]
JUDGES = {"annotator judge": "iemocap_annotator_judge_emotion2vec_base", "crowd w2v2": "cremad_crowd_judge_wav2vec2_base",
          "crowd e2v": "cremad_crowd_judge_emotion2vec_base"}
RECS = {"Odyssey": "odyssey_wavlm_categorical__p_{t}", "w2v2 IEMOCAP": "wav2vec2_iemocap_judge__p_{t}",
        "e2v IEMOCAP": "emotion2vec_base_iemocap_judge__p_{t}", **{j: c + "__p_{t}" for j, c in JUDGES.items()}}


def cid(model: str, target: str) -> str:
    return f"{SHORT[model]}_{target}"


def g1_run(model: str, target: str, seed: int = 0) -> str:
    return f"{model}__{target}__global__reinforce__s{seed}__clean"


def g2_run(model: str, target: str, seed: int = 0) -> str:
    return f"{model}__{target}__global__reinforce__s{seed}__clean__iemocap"


def out_dirs() -> tuple[Path, Path]:
    return rl_work_dir() / "roundtrip_iemocap", load_paths().results / "generalization" / "roundtrip"


def settings(g1: list = G1, g2: list = G2) -> list[dict]:
    out = [{"setting": "resynth", "kind": "control", "params": dict(), "force": True}]
    for m, t in g2:
        out.append({"setting": f"rt_g2_{cid(m, t)}", "kind": "roundtrip", "params": psola_knobs(rl_action(g2_run(m, t), "clean"))})
    for m, t in g1:
        out.append({"setting": f"rt_g1_{cid(m, t)}", "kind": "roundtrip", "params": psola_knobs(rl_action(g1_run(m, t), "clean"))})
    return out


def render(max_clips: int, workers: int, g1: list, g2: list) -> None:
    work, res = out_dirs()
    clips = neutral_clips("test", "iemocap")
    if max_clips:
        clips = clips.head(max_clips)
    sets = settings(g1, g2)
    rows, tasks = [], []
    for s in sets:
        for _, c in clips.iterrows():
            item_id = f"{s['setting']}|{c['clip_id']}"
            dst = str((work / "audio" / s["setting"] / f"{c['clip_id']}.wav").resolve())
            p = {k: s["params"].get(k, d) for k, d in zip(KNOBS, (0.0, 1.0, 1.0, 0.0, 1.0))}
            rows.append({"item_id": item_id, "kind": "edit", "setting_id": s["setting"], "family": s["kind"], "knob": None, **p,
                         "clip_id": c["clip_id"], "neutral_clip_id": c["clip_id"], "actor_id": c["actor_id"], "sentence": None,
                         "target": None, "ref_level": None, "source_path": c["path_16k"], "path": dst, "corpus": "iemocap",
                         "ref_text": c["ref_text"]})
            tasks.append((item_id, c["path_16k"], dst, s["kind"], s["params"], s.get("force", False), True))
    work.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(work / "manifest.parquet", index=False)
    (work / "settings.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")
    store = ShardStore(res / "shards" / "prosody")
    done = store.done_keys()
    tasks = [t for t in tasks if t[0] not in done]
    log.info("%d items (%d settings x %d clips), %d to render", len(rows), len(sets), len(clips), len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s in range(0, len(tasks), 600):
            store.write(pd.DataFrame(list(pool.map(_render, tasks[s:s + 600], chunksize=8))))


def real_edits(run: str, map_name: str, setting: str, clip_ids, eval_items: pd.DataFrame) -> pd.DataFrame | None:
    path = load_paths().results / "rl" / "runs" / run / map_name
    if not path.is_file() or eval_items.empty:
        return None
    emap = pd.read_parquet(path)
    emap = emap[(emap["iter"] == emap["iter"].max()) & (emap["mode"] == "mean") & emap["clip_id"].isin(clip_ids)]
    return eval_items[eval_items["item_id"].isin(emap["item_id"])].assign(setting_id=setting, family="rl")


def analyze(g1: list, g2: list) -> None:
    work, out = out_dirs()
    base = baseline()
    emb = identity_embeddings()
    items = load_scored(pd.read_parquet(work / "manifest.parquet"), out / "shards", base=base, embeddings=emb)
    clips = items["clip_id"].unique()
    ew, es = eval_dirs("iemocap")
    ev = load_scored(pd.read_parquet(ew / "manifest.parquet"), es, base=base, embeddings=emb) if (ew / "manifest.parquet").is_file() else pd.DataFrame()
    reals = [real_edits(g2_run(m, t), "eval_map.parquet", f"real_g2_{cid(m, t)}", clips, ev) for m, t in g2] + \
            [real_edits(g1_run(m, t), "eval_map_iemocap.parquet", f"real_g1_{cid(m, t)}", clips, ev) for m, t in g1]
    allitems = pd.concat([items, *[r for r in reals if r is not None]], ignore_index=True)
    b = base.loc[clips]

    def gain(g: pd.DataFrame, col: str) -> np.ndarray:
        return g[col].to_numpy(dtype=float) - b.reindex(g["clip_id"])[col].to_numpy(dtype=float)

    rows = []
    for sid, g in allitems.groupby("setting_id", sort=False):
        row = {"setting": sid, "family": g["family"].iloc[0], "n": len(g)}
        for name, pat in RECS.items():
            for t in ("angry", "happy", "sad"):
                col = pat.format(t=t)
                if col in g:
                    row[f"{name} p({t})"] = float(np.nanmean(gain(g, col)))
        for d in ("arousal", "valence"):
            if f"audeering_msp_dim__{d}" in g:
                row[f"audeering {d}"] = float(np.nanmean(gain(g, f"audeering_msp_dim__{d}")))
        for name, col in {**QUALITY, **LEVEL, "UTMOS (absolute)": "utmos"}.items():
            if col in g:
                row[name] = float(g[col].mean())
        rows.append(row)
    table = pd.DataFrame(rows).set_index("setting")
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "roundtrip_table.csv")

    key = []
    for grp, combos in (("g2", g2), ("g1", g1)):
        for m, t in combos:
            c = cid(m, t)
            for sname, scol in {"reward model": REWARD_COL[(m, t)], **{j: f"{v}__p_{t}" for j, v in JUDGES.items()}}.items():
                row = {"group": grp.upper(), "combo": c, "scorer": sname}
                for label, sid in (("roundtrip", f"rt_{grp}_{c}"), ("real", f"real_{grp}_{c}")):
                    g = allitems[allitems["setting_id"] == sid]
                    if g.empty or scol not in g:
                        continue
                    d = gain(g, scol)
                    row[f"{label}_gain"] = float(np.nanmean(d))
                    row[f"{label}_ci"] = float(1.96 * np.nanstd(d, ddof=1) / np.sqrt(np.isfinite(d).sum()))
                if "roundtrip_gain" in row and "real_gain" in row:
                    row["artefact_share"] = row["roundtrip_gain"] / row["real_gain"] if abs(row["real_gain"]) > 1e-9 else np.nan
                key.append(row)
    key = pd.DataFrame(key)
    key.round(4).to_csv(out / "key_table.csv", index=False)
    resid = prosody_change(allitems, base).assign(setting=allitems["setting_id"].to_numpy()).groupby("setting").mean()
    resid.round(4).to_csv(out / "residual_prosody.csv")
    lines = [f"G3 LOUDNESS-MATCHED ROUND TRIPS ON IEMOCAP SESSION 5 ({len(clips)} source clips; RMS-matched to the unedited clip).",
             "rt_g2_* = seed-0 IEMOCAP-trained final action; rt_g1_* = seed-0 CREMA-D clean final action (zero-shot); PSOLA knobs only.",
             "", "KEY TABLE (target-score gain vs unedited, mean +-95% CI over clips):", key.round(3).to_string(index=False), "",
             "ALL SCORES / QUALITY per setting:", table.round(3).to_string(), "", "RESIDUAL PROSODY:", resid.round(3).to_string()]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parse_combos(xs: list[str] | None, default: list) -> list:
    if xs is None:
        return default
    inv = {cid(m, t): (m, t) for m, t in REWARD_COL}
    return [inv[x] for x in xs]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "analyze"])
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--g1", nargs="*", default=None, help="G1 combos (default: all four), e.g. odyssey_angry w2v2_happy")
    ap.add_argument("--g2", nargs="*", default=None, help="G2 combos (default: odyssey_angry w2v2_happy)")
    args = ap.parse_args()
    g1, g2 = parse_combos(args.g1, G1), parse_combos(args.g2, G2)
    render(args.max_clips, args.workers, g1, g2) if args.step == "render" else analyze(g1, g2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
