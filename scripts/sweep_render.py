"""Render the prosody sweep for CREMA-D test-split neutral clips and measure prosody (CPU, resumable).

Writes:
  data_cache/sweep/manifest.parquet                one row per scored item (edits, unedited, acted refs)
  data_cache/sweep/audio/<setting>/<clip>.wav      edited audio (identity items point at the original)
  results/sweep/shards/prosody/shard_*.parquet     prosody measurements + edit flags (psola, f0_failed,
                                                   clip_scaled, ...) per item, keyed by item_id

Items: every setting x every test-split NEU clip that has complete ANG/HAP/SAD references, plus every
acted reference of those clips (kind=ref). Re-running skips WAVs already on disk and items already measured.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from serhack.config import load_paths
from serhack.data.cremad import reference_coverage
from serhack.prosody import edit_with_info, measure
from serhack.prosody.sweep import KNOBS, params_for, settings
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

log = get_logger("sweep_render")
EMO_TARGET = {"ANG": "angry", "HAP": "happy", "SAD": "sad"}


def build_manifest(paths) -> pd.DataFrame:
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    meta = meta[meta["is_valid"]]
    cov = reference_coverage(meta)
    cov = cov.merge(meta[["clip_id", "split"]], left_on="neutral_clip_id", right_on="clip_id")
    neutral = cov[(cov["split"] == "test") & cov["complete"]]["neutral_clip_id"].tolist()
    m = meta.set_index("clip_id")
    audio_root = paths.data_cache / "sweep" / "audio"
    rows = []
    for s in settings():
        for cid in neutral:
            src = m.loc[cid]
            out = src["path_16k"] if s["setting_id"] == "identity" else str((audio_root / s["setting_id"].replace(":", "_") / f"{cid}.wav").resolve())
            rows.append({"item_id": f"{s['setting_id']}|{cid}", "kind": "edit", "setting_id": s["setting_id"], "family": s["family"],
                         "knob": s["knob"], **{k: s[k] for k in KNOBS}, "clip_id": cid, "neutral_clip_id": cid,
                         "actor_id": int(src["actor_id"]), "sentence": src["sentence"], "target": None, "ref_level": None,
                         "source_path": src["path_16k"], "path": out})
    refs = meta[meta["actor_id"].isin(m.loc[neutral, "actor_id"]) & meta["emotion"].isin(EMO_TARGET)]
    neu_by_key = {(int(m.loc[c, "actor_id"]), m.loc[c, "sentence"]): c for c in neutral}
    for _, r in refs.iterrows():
        key = (int(r["actor_id"]), r["sentence"])
        if key not in neu_by_key:
            continue
        rows.append({"item_id": f"ref|{r['clip_id']}", "kind": "ref", "setting_id": "ref", "family": "ref", "knob": None,
                     **{k: np.nan for k in KNOBS}, "clip_id": r["clip_id"], "neutral_clip_id": neu_by_key[key],
                     "actor_id": int(r["actor_id"]), "sentence": r["sentence"], "target": EMO_TARGET[r["emotion"]],
                     "ref_level": r["level"], "source_path": r["path_16k"], "path": r["path_16k"]})
    return pd.DataFrame(rows)


def _render_one(task: tuple[str, str, str, dict]) -> dict:
    item_id, src, dst, setting = task
    info = {"item_id": item_id}
    try:
        if not (os.path.exists(dst) and os.path.getsize(dst) > 44):
            x, sr = sf.read(src, dtype="float32")
            y, flags = edit_with_info(x, params_for(setting), sr)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            tmp = dst + ".tmp.wav"
            sf.write(tmp, y, sr, subtype="PCM_16")
            os.replace(tmp, dst)
            info.update({k: (v if isinstance(v, (bool, int, float)) else str(v)) for k, v in flags.items()})
        y, sr = sf.read(dst, dtype="float32")
        info.update(measure(y, sr))
    except Exception as e:  # noqa: BLE001 - record the failure, keep the sweep going
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=600, help="items per shard")
    args = ap.parse_args()
    paths = load_paths()
    sweep_dir = paths.data_cache / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(paths)
    manifest.to_parquet(sweep_dir / "manifest.parquet", index=False)
    s_by_id = {s["setting_id"]: s for s in settings()}
    n_edit, n_ref = int((manifest["kind"] == "edit").sum()), int((manifest["kind"] == "ref").sum())
    log.info("manifest: %d items (%d edits over %d settings x %d neutral clips, %d acted refs)", len(manifest), n_edit,
             manifest["setting_id"].nunique() - 1, manifest.loc[manifest["kind"] == "edit", "clip_id"].nunique(), n_ref)

    store = ShardStore(paths.results / "sweep" / "shards" / "prosody")
    done = store.done_keys()
    todo = manifest[~manifest["item_id"].isin(done)]
    log.info("%d items already measured, %d to go", len(done), len(todo))
    tasks = [(r.item_id, r.source_path, r.path, s_by_id.get(r.setting_id, s_by_id["identity"]) if r.kind == "edit" else s_by_id["identity"])
             for r in todo.itertuples()]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(tasks), args.chunk):
            chunk = tasks[start:start + args.chunk]
            rows = list(pool.map(_render_one, chunk, chunksize=8))
            store.write(pd.DataFrame(rows))
            log.info("rendered+measured %d/%d (%.0f s)", start + len(chunk), len(tasks), time.time() - t0)
    res = store.read()
    errors = res["error"].notna().sum() if "error" in res else 0
    log.info("done: %d items measured, %d errors", len(res), errors)


if __name__ == "__main__":
    main()
