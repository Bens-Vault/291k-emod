"""Shared, deduplicated evaluation items for RL checkpoints and best-of-n selections.

Items are keyed by (clip, rounded knobs); identical edits from different runs, checkpoints or
best-of-n draws are rendered and scored once.

  <work>/eval/manifest.parquet       every item (light protocol: reward candidates, crowd judges,
                                     ECAPA speaker similarity, prosody/plausibility)
  <work>/eval/manifest_full.parquet  items that also get quality metrics (UTMOS, DNSMOS, WER)
  <work>/eval/audio/<clip>/<hash>.wav
  <results>/rl/eval/shards/<scorer>/ scores (prosody is measured here at render time)
IEMOCAP items (corpus="iemocap") live in their own store: <work>/eval_iemocap/, <results>/rl/eval_iemocap/shards/.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from serhack.config import load_paths, rl_work_dir
from serhack.prosody import EditParams, edit_with_info, measure
from serhack.rl.env import KNOBS, action_key
from serhack.utils.shards import ShardStore

LIGHT_SCORERS = ("w2v2_heads", "e2v_heads", "audeering", "odyssey", "ecapa")
FULL_SCORERS = ("utmos", "dnsmos", "whisper")


def eval_dirs(corpus: str = "cremad") -> tuple[Path, Path]:
    name = "eval" if corpus == "cremad" else f"eval_{corpus}"
    return rl_work_dir() / name, load_paths().results / "rl" / name / "shards"


def make_item(clip: pd.Series | dict, knobs: np.ndarray, corpus: str = "cremad") -> dict:
    key = action_key(clip["clip_id"], knobs)
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    work, _ = eval_dirs(corpus)
    item = {"item_id": key, "kind": "edit", "setting_id": f"rl:{h}", "family": "rl", "knob": None,
            **{k: float(v) for k, v in zip(KNOBS, knobs)}, "clip_id": clip["clip_id"], "neutral_clip_id": clip["clip_id"],
            "actor_id": int(clip["actor_id"]) if corpus == "cremad" else str(clip["actor_id"]), "sentence": clip["sentence"],
            "target": None, "ref_level": None, "source_path": clip["path_16k"],
            "path": str((work / "audio" / clip["clip_id"] / f"{h}.wav").resolve())}
    if corpus != "cremad":
        item.update(corpus=corpus, ref_text=clip["ref_text"])
    return item


def add_items(items: pd.DataFrame, full_ids: set[str], corpus: str = "cremad") -> tuple[int, int]:
    """Append new items to the shared manifests; returns (new items, new full items)."""
    work, _ = eval_dirs(corpus)
    work.mkdir(parents=True, exist_ok=True)
    items = items.drop_duplicates("item_id")
    out = []
    for name, sel in (("manifest.parquet", items), ("manifest_full.parquet", items[items["item_id"].isin(full_ids)])):
        path = work / name
        cur = pd.read_parquet(path) if path.is_file() else sel.iloc[0:0]
        new = sel[~sel["item_id"].isin(set(cur["item_id"]))]
        if len(new) or not path.is_file():
            pd.concat([cur, new], ignore_index=True).to_parquet(path.with_suffix(".tmp"), index=False)
            os.replace(path.with_suffix(".tmp"), path)
        out.append(len(new))
    return out[0], out[1]


def _render(task: tuple[str, str, str, tuple]) -> dict:
    item_id, src, dst, knobs = task
    info = {"item_id": item_id}
    try:
        if not (os.path.exists(dst) and os.path.getsize(dst) > 44):
            x, sr = sf.read(src, dtype="float32")
            y, flags = edit_with_info(x, EditParams(**dict(zip(KNOBS, map(float, knobs)))), sr)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst + ".tmp.wav", y, sr, subtype="PCM_16")
            os.replace(dst + ".tmp.wav", dst)
            info.update({k: (v if isinstance(v, (bool, int, float)) else str(v)) for k, v in flags.items()})
        y, sr = sf.read(dst, dtype="float32")
        info.update(measure(y, sr))
    except Exception as e:  # noqa: BLE001 - record and continue
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def render_pending(workers: int = 4, chunk: int = 600, corpus: str = "cremad") -> int:
    """Render + measure every manifest item without a prosody shard row. Returns the number processed."""
    work, shards = eval_dirs(corpus)
    path = work / "manifest.parquet"
    if not path.is_file():
        return 0
    manifest = pd.read_parquet(path)
    store = ShardStore(shards / "prosody")
    todo = manifest[~manifest["item_id"].isin(store.done_keys())]
    tasks = [(r.item_id, r.source_path, r.path, tuple(getattr(r, k) for k in KNOBS)) for r in todo.itertuples()]
    if not tasks:
        return 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s in range(0, len(tasks), chunk):
            store.write(pd.DataFrame(list(pool.map(_render, tasks[s:s + chunk], chunksize=8))))
    return len(tasks)
