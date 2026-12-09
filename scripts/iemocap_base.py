"""Write the IEMOCAP base manifest (unedited Session 5 sources + speaker-matched references) and measure prosody.

Score afterwards with sweep_score_all.py --manifest <work>/iemocap_base/manifest.parquet
--shards results/generalization/base/shards (every scorer). Resumable.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import soundfile as sf

from serhack.generalization import base_dirs, base_manifest
from serhack.prosody import measure
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

log = get_logger("iemocap_base")


def _measure(task: tuple[str, str]) -> dict:
    item_id, path = task
    try:
        y, sr = sf.read(path, dtype="float32")
        return {"item_id": item_id, **measure(y, sr)}
    except Exception as e:  # noqa: BLE001
        return {"item_id": item_id, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-clips", type=int, default=0, help="smoke tests: first n sources and n refs")
    args = ap.parse_args()
    work, shards = base_dirs()
    man = base_manifest()
    if args.max_clips:
        man = pd.concat([g.head(args.max_clips) for _, g in man.groupby("kind")], ignore_index=True)
    work.mkdir(parents=True, exist_ok=True)
    man.to_parquet(work / "manifest.parquet.tmp", index=False)
    os.replace(work / "manifest.parquet.tmp", work / "manifest.parquet")
    store = ShardStore(shards / "prosody")
    todo = [(i, p) for i, p in zip(man["item_id"], man["path"]) if i not in store.done_keys()]
    log.info("%d base items (%d sources, %d refs); measuring %d", len(man), int((man["kind"] == "identity").sum()),
             int((man["kind"] == "ref").sum()), len(todo))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s in range(0, len(todo), 400):
            store.write(pd.DataFrame(list(pool.map(_measure, todo[s:s + 400], chunksize=8))))


if __name__ == "__main__":
    main()
