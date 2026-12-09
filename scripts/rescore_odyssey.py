"""Re-score every stored Odyssey output with exact (fp32, TF32-off) inference. Evaluation only, no retraining.

The fp16-autocast Odyssey scores depended on batch composition by up to ~0.036 (see serhack.recognizers.msp).
For each store, the old shards are moved to ``<shards>/../odyssey_fp16_backup/<store>`` (kept for the
comparison), then the store is re-scored with sweep_score.py (resumable: re-running continues). Stores: sweep,
RL eval (all checkpoints, samples and best-of-n), J1 and F1 round trips; plus the sanity scores
(results/sanity/scores/odyssey_wavlm_categorical_{cremad,iemocap_s5}.parquet; the fp16 files are kept as
*_fp16.parquet). Writes results/odyssey_rescore/diff.csv (old vs new per store). Training rewards (the RL reward
cache) are left as they were: the trained policies are unchanged.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from serhack.config import load_paths, rl_work_dir
from serhack.utils.shards import ShardStore

ROOT = Path(__file__).resolve().parents[1]
COLS = ["p_neutral", "p_happy", "p_angry", "p_sad"]


def stores(paths) -> dict[str, tuple[Path | None, Path]]:
    work = rl_work_dir(paths)
    return {"sweep": (None, paths.results / "sweep" / "shards"),
            "rl_eval": (work / "eval" / "manifest.parquet", paths.results / "rl" / "eval" / "shards"),
            "roundtrip": (work / "roundtrip" / "manifest.parquet", paths.results / "roundtrip" / "shards"),
            "roundtrip_matched": (work / "roundtrip_matched" / "manifest.parquet", paths.results / "roundtrip_matched" / "shards")}


def main() -> int:
    paths = load_paths()
    out = paths.results / "odyssey_rescore"
    out.mkdir(parents=True, exist_ok=True)
    diffs = []
    for name, (man, shards) in stores(paths).items():
        cur, backup = shards / "odyssey", shards.parent / "odyssey_fp16_backup" / name
        if man is not None and not man.is_file():
            continue
        if not backup.exists():
            shutil.move(str(cur), str(backup))
        cmd = [sys.executable, str(ROOT / "scripts" / "sweep_score.py"), "--scorer", "odyssey", "--shards", str(shards)]
        cmd += ["--manifest", str(man)] if man is not None else []
        print(f"{time.strftime('%H:%M:%S')} re-scoring {name}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"{name}: scorer failed (re-run to resume)")
            return 1
        old, new = ShardStore(backup).read(), ShardStore(cur).read()
        m = old.merge(new, on="item_id", suffixes=("_old", "_new"))
        for c in COLS:
            col = f"odyssey_wavlm_categorical__{c}"
            d = (m[f"{col}_new"] - m[f"{col}_old"]).to_numpy(dtype=float)
            diffs.append({"store": name, "column": c, "n": len(d), "mean_diff": float(np.mean(d)), "mean_abs": float(np.mean(np.abs(d))),
                          "max_abs": float(np.max(np.abs(d)))})
        time.sleep(20)
    sanity = paths.results / "sanity" / "scores"
    for f in ("odyssey_wavlm_categorical_cremad.parquet", "odyssey_wavlm_categorical_iemocap_s5.parquet"):
        if (sanity / f).is_file() and not (sanity / f.replace(".parquet", "_fp16.parquet")).is_file():
            shutil.copy(sanity / f, sanity / f.replace(".parquet", "_fp16.parquet"))
    marker = out / "sanity_rescored.txt"  # score_cremad.py is not resumable: run it once
    if not marker.is_file():
        print(f"{time.strftime('%H:%M:%S')} re-scoring sanity (CREMA-D + IEMOCAP S5)", flush=True)
        if subprocess.run([sys.executable, str(ROOT / "scripts" / "score_cremad.py"), "--recognizer", "odyssey_wavlm_categorical",
                           "--iemocap-test"], cwd=ROOT).returncode != 0:
            return 1
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    for f in ("odyssey_wavlm_categorical_cremad.parquet", "odyssey_wavlm_categorical_iemocap_s5.parquet"):
        old = pd.read_parquet(sanity / f.replace(".parquet", "_fp16.parquet"))
        new = pd.read_parquet(sanity / f)
        m = old.merge(new, on="clip_id" if "clip_id" in old else "utt_id", suffixes=("_old", "_new"))
        for c in COLS:
            d = (m[f"{c}_new"] - m[f"{c}_old"]).to_numpy(dtype=float)
            diffs.append({"store": "sanity_iemocap_s5" if "iemocap" in f else "sanity_cremad",
                          "column": c, "n": len(d), "mean_diff": float(d.mean()), "mean_abs": float(np.abs(d).mean()),
                          "max_abs": float(np.abs(d).max())})
    t = pd.DataFrame(diffs)
    t.round(6).to_csv(out / "diff.csv", index=False)
    print(t.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
