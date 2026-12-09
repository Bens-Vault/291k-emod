"""Build the blind self-listening kit in results/listening/blind/ (CPU only; nothing is rendered or scored).

Stimuli: CREMA-D test actors without 1008 and 1088, and without any source clip already heard in results/listening/.
For each target emotion, 5 conditions x 4 source clips (different actors within a condition, both sexes, no source
clip used twice anywhere), all from cached audio; RL edits are the seed-0 final mean actions:
  angry: neutral | roundtrip (Odyssey/angry clean action) | rl_odyssey_clean | rl_odyssey_wide | acted
  happy: neutral | roundtrip (wav2vec2/happy action)     | rl_w2v2_clean    | rl_odyssey_clean | acted
  sad:   neutral | roundtrip (Odyssey/sad action)        | rl_odyssey_clean | preset_sad (worst-case-ensemble pick) | acted
Then ~10% of the trials are added again as repeats. Output: audio/<8 hex>.wav, rate.html, KEY_DO_NOT_OPEN.json.
The key's contents are never printed.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from serhack.analysis import sweep_items
from serhack.config import load_paths, rl_work_dir
from serhack.listening import build_kit, pick_cells
from serhack.utils.shards import ShardStore

EXCLUDE_ACTORS = (1008, 1088)
ODY, W2V = "odyssey_wavlm_categorical", "wav2vec2_iemocap_judge"
DESIGN = {
    "angry": [("neutral", None), ("roundtrip", "rt_odyssey_angry"), ("rl_odyssey_clean", f"{ODY}__angry__global__reinforce__s0__clean"),
              ("rl_odyssey_wide", f"{ODY}__angry__global__reinforce__s0"), ("acted", None)],
    "happy": [("neutral", None), ("roundtrip", "rt_w2v2_happy"), ("rl_w2v2_clean", f"{W2V}__happy__global__reinforce__s0__clean"),
              ("rl_odyssey_clean", f"{ODY}__happy__global__reinforce__s0__clean"), ("acted", None)],
    "sad": [("neutral", None), ("roundtrip", "rt_odyssey_sad"), ("rl_odyssey_clean", f"{ODY}__sad__global__reinforce__s0__clean"),
            ("preset_sad", "preset:sad:strong"), ("acted", None)],
}
JUDGES = ("cremad_crowd_judge_wav2vec2_base", "cremad_crowd_judge_emotion2vec_base")
T4 = ("neutral", "happy", "angry", "sad")


def sha(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def judge_cols() -> list[str]:
    return [f"{j}__p_{t}" for j in JUDGES for t in T4]


def scored(manifest: pd.DataFrame, shard_root: Path) -> pd.DataFrame:
    df = manifest
    for s in ("w2v2_heads", "e2v_heads"):
        df = df.merge(ShardStore(shard_root / s).read()[["item_id", *[c for c in judge_cols() if c.startswith(JUDGES[0 if s == "w2v2_heads" else 1])]]],
                      on="item_id", how="left")
    return df


def candidates() -> pd.DataFrame:
    """Every cached stimulus that could enter the kit: columns clip (source neutral clip), emotion, condition, path + judge probs."""
    paths, work = load_paths(), rl_work_dir()
    sw = sweep_items()
    rows = []
    ident = sw[sw["setting_id"] == "identity"]
    refs = sw[(sw["kind"] == "ref")].sort_values("item_id").drop_duplicates(["neutral_clip_id", "target"])
    preset = sw[sw["setting_id"] == "preset:sad:strong"]
    ev = scored(pd.read_parquet(work / "eval" / "manifest.parquet"), paths.results / "rl" / "eval" / "shards").set_index("item_id")
    rt = scored(pd.read_parquet(work / "roundtrip_matched" / "manifest.parquet"), paths.results / "roundtrip_matched" / "shards")
    for emotion, conds in DESIGN.items():
        for cond, src in conds:
            if cond == "neutral":
                g = ident.assign(clip=ident["neutral_clip_id"])
            elif cond == "acted":
                g = refs[refs["target"] == emotion].assign(clip=lambda d: d["neutral_clip_id"])
            elif cond == "preset_sad":
                g = preset.assign(clip=preset["neutral_clip_id"])
            elif cond == "roundtrip":
                g = rt[rt["setting_id"] == src].assign(clip=lambda d: d["clip_id"])
            else:
                emap = pd.read_parquet(paths.results / "rl" / "runs" / src / "eval_map.parquet")
                emap = emap[(emap["mode"] == "mean") & (emap["iter"] == emap["iter"].max())]
                g = ev.loc[emap["item_id"]].reset_index().assign(clip=emap["clip_id"].to_numpy())
            g = g[["clip", "path", "clip_id", *judge_cols()]].rename(columns={"clip_id": "stimulus_clip_id"})
            rows.append(g.assign(emotion=emotion, condition=cond, source_setting=src))
    return pd.concat(rows, ignore_index=True)


def already_heard(cand: pd.DataFrame, listening_dir: Path) -> set[str]:
    """Source clips of the files already in results/listening/ (matched by audio content)."""
    heard = {sha(p) for p in listening_dir.glob("*.wav")}
    if not heard:
        return set()
    hit = set()
    for clip, path in zip(cand["clip"], cand["path"]):
        if Path(path).is_file() and sha(path) in heard:
            hit.add(clip)
    return hit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--per-cell", type=int, default=4)
    args = ap.parse_args()
    paths = load_paths()
    out = paths.results / "listening" / "blind"
    cand = candidates()
    cand = cand[cand["path"].map(lambda p: Path(p).is_file())]
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet", columns=["clip_id", "actor_id", "sentence", "sex"]).set_index("clip_id")
    heard = already_heard(cand, paths.results / "listening")
    n_listened = len(list((paths.results / "listening").glob("*.wav")))
    clips = meta.loc[sorted(cand["clip"].unique())].reset_index()
    clips = clips[~clips["actor_id"].isin(EXCLUDE_ACTORS) & ~clips["clip_id"].isin(heard)]
    # a source clip is usable only if every condition of the design has cached audio for it somewhere it may be needed
    cells = [f"{e}|{c}" for e, conds in DESIGN.items() for c, _ in conds]
    have = {cell: set(cand[(cand["emotion"] == cell.split("|")[0]) & (cand["condition"] == cell.split("|")[1])]["clip"]) for cell in cells}
    usable = set.intersection(*have.values())
    clips = clips[clips["clip_id"].isin(usable)]
    picks = pick_cells(clips, cells, args.per_cell, args.seed)
    rows = []
    for cell, ids in picks.items():
        e, c = cell.split("|")
        g = cand[(cand["emotion"] == e) & (cand["condition"] == c)].set_index("clip")
        for clip in ids:
            r = g.loc[clip]
            p = np.array([[r[f"{j}__p_{t}"] for t in T4] for j in JUDGES], dtype=float).mean(axis=0)
            rows.append({"path": r["path"], "emotion": e, "condition": c, "actor": int(meta.at[clip, "actor_id"]), "sex": meta.at[clip, "sex"],
                         "sentence": meta.at[clip, "sentence"], "source_clip": clip, "stimulus_clip": r["stimulus_clip_id"],
                         "source_setting": r["source_setting"], "judge_argmax": T4[int(p.argmax())],
                         **{f"judge_p_{t}": float(v) for t, v in zip(T4, p)}})
    stim = pd.DataFrame(rows)
    info = build_kit(stim, out, seed=args.seed)
    dur = sum(pd.read_parquet(paths.data_cache / "cremad_metadata.parquet", columns=["clip_id", "duration"]).set_index("clip_id")["duration"]
              .reindex(stim["source_clip"]).fillna(2.5))
    minutes = info["n_trials"] * 20 / 60
    print(f"kit written to {out}")
    print(f"stimuli: {info['n_stimuli']} ({len(DESIGN)} emotions x 5 conditions x {args.per_cell} clips), repeats: {info['n_repeats']}, "
          f"trials: {info['n_trials']}")
    print(f"actors used: {stim['actor'].nunique()} (excluded {EXCLUDE_ACTORS}); distinct source clips: {stim['source_clip'].nunique()}; "
          f"sex balance: {stim['sex'].value_counts().to_dict()}")
    print(f"already-heard files in results/listening: {n_listened}; source clips excluded for that reason: {len(heard)}")
    print(f"global gain applied: {info['gain_db']:+.2f} dB (peak before {info['peak_before']:.3f})")
    print(f"total audio: {dur * info['n_trials'] / info['n_stimuli'] / 60:.1f} min; estimated rating time about {minutes:.0f} min "
          f"(~20 s per trial incl. one replay)")
    print("open results/listening/blind/rate.html in a browser; do not open KEY_DO_NOT_OPEN.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
