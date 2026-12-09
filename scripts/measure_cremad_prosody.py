"""Measure prosody for every CREMA-D NEU/ANG/HAP/SAD clip (all splits), for prosody plausibility.

Output: data_cache/prosody/cremad_prosody.parquet (clip_id, actor_id, sentence, emotion, level, split + measure()).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import soundfile as sf

from serhack.config import load_paths
from serhack.prosody import measure
from serhack.utils.log import get_logger

log = get_logger("measure_cremad_prosody")


def _one(path: str) -> dict:
    y, sr = sf.read(path, dtype="float32")
    return measure(y, sr)


def main() -> None:
    paths = load_paths()
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    meta = meta[meta["is_valid"] & meta["emotion"].isin(["NEU", "ANG", "HAP", "SAD"])].reset_index(drop=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(_one, meta["path_16k"], chunksize=16))
    out = pd.concat([meta[["clip_id", "actor_id", "sentence", "emotion", "level", "split"]], pd.DataFrame(rows)], axis=1)
    dst = paths.data_cache / "prosody"
    dst.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst / "cremad_prosody.parquet", index=False)
    log.info("measured %d clips -> %s", len(out), dst / "cremad_prosody.parquet")


if __name__ == "__main__":
    main()
