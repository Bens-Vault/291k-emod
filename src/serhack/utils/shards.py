"""Resumable, incremental result storage: append-only parquet shards keyed by item id.

Long jobs write a shard every few hundred items. On restart, ``done_keys()`` says which items are
finished and the job skips them. Each shard is written to a temporary file and renamed into place,
so a crash or power loss mid-write never leaves a half-written shard that looks complete.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd


class ShardStore:
    def __init__(self, directory: str | Path, key: str = "item_id") -> None:
        self.dir = Path(directory)
        self.key = key
        self.dir.mkdir(parents=True, exist_ok=True)

    def shards(self) -> list[Path]:
        return sorted(self.dir.glob("shard_*.parquet"))

    def done_keys(self) -> set:
        keys: set = set()
        for p in self.shards():
            keys.update(pd.read_parquet(p, columns=[self.key])[self.key].tolist())
        return keys

    def write(self, df: pd.DataFrame) -> Path | None:
        if df.empty:
            return None
        if self.key not in df:
            raise KeyError(f"shard is missing key column {self.key!r}")
        name = f"shard_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}_{len(self.shards()):05d}.parquet"
        tmp = self.dir / (name + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, self.dir / name)
        return self.dir / name

    def read(self) -> pd.DataFrame:
        parts = [pd.read_parquet(p) for p in self.shards()]
        if not parts:
            return pd.DataFrame(columns=[self.key])
        return pd.concat(parts, ignore_index=True).drop_duplicates(self.key, keep="last").reset_index(drop=True)
