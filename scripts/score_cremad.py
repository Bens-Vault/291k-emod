"""Score CREMA-D ANG/HAP/NEU/SAD clips (all splits) with one recognizer.

Output: results/sanity/scores/<recognizer>_cremad.parquet  (clip_id + p_* columns + native outputs)
With --iemocap-test, also scores IEMOCAP Session 5 (4-class) -> <recognizer>_iemocap_s5.parquet,
which gives an in-domain reference for recognizers without a local IEMOCAP number.
Run one recognizer per process.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from serhack.config import load_paths
from serhack.data import iemocap
from serhack.recognizers import registry
from serhack.recognizers.base import TARGETS
from serhack.utils.audio import load_audio
from serhack.utils.log import get_logger

log = get_logger("score_cremad")
CREMAD_TO_TARGET = {"NEU": "neutral", "HAP": "happy", "ANG": "angry", "SAD": "sad"}


def score(rec, ids: pd.Series, audio_paths: pd.Series, actor_ids: pd.Series | None = None) -> pd.DataFrame:
    wavs = [load_audio(p)[0] for p in tqdm(audio_paths, desc="load audio", unit="clip")]
    t0 = time.time()
    if rec.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = rec.predict(wavs, actor_ids=None if actor_ids is None else actor_ids.tolist())
    peak = torch.cuda.max_memory_allocated() / 2**30 if rec.device.type == "cuda" else 0.0
    log.info("%s: %d clips in %.0f s, peak GPU %.2f GiB", rec.name, len(wavs), time.time() - t0, peak)
    df = pd.DataFrame({"clip_id": ids.to_numpy()})
    if out["probs4"] is not None:
        for i, t in enumerate(TARGETS):
            df[f"p_{t}"] = out["probs4"][:, i]
    if "probs4_unnorm" in out:
        for i, t in enumerate(TARGETS):
            df[f"pu_{t}"] = out["probs4_unnorm"][:, i]
        df["p_other"] = out["other"]
    for dim in ("arousal", "dominance", "valence"):
        if dim in out:
            df[dim] = out[dim]
    raw = out["raw"]
    raw_names = rec.info.native_labels if raw.shape[1] == len(rec.info.native_labels) else range(raw.shape[1])
    for j, lab in enumerate(raw_names):
        df[f"raw_{lab}"] = raw[:, j]
    if out["probs4"] is not None:
        df["pred"] = [TARGETS[i] for i in out["probs4"].argmax(1)]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recognizer", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--iemocap-test", action="store_true")
    ap.add_argument("--iemocap-only", action="store_true", help="skip CREMA-D (implies --iemocap-test)")
    ap.add_argument("--allow-excluded", action="store_true", help="load a recognizer marked excluded_contaminated")
    # This laptop has hit CLOCK_WATCHDOG_TIMEOUT (0x101) bugchecks under sustained GPU+CPU load;
    # fewer threads and smaller batches keep load gentler.
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-batch-seconds", type=float, default=60.0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.iemocap_test = args.iemocap_test or args.iemocap_only

    paths = load_paths()
    out_dir = paths.results / "sanity" / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = registry.build(args.recognizer, batch_size=args.batch_size, max_batch_seconds=args.max_batch_seconds,
                         allow_excluded=args.allow_excluded)
    info = rec.info
    (out_dir / f"{info.name}_info.json").write_text(json.dumps({
        "name": info.name, "backbone": info.backbone, "training_corpora": list(info.training_corpora),
        "native_labels": list(info.native_labels), "seen_cremad": info.seen_cremad, "seen_iemocap": info.seen_iemocap,
        "role": info.role, "license": info.license, "actor_restricted": rec.requires_actor_ids,
    }, indent=2), encoding="utf-8")

    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    meta = meta[meta["is_valid"] & meta["emotion"].isin(CREMAD_TO_TARGET)]
    if rec.allowed_actors is not None:
        # Actor-restricted judge: score only the actors it is allowed to see (CREMA-D test split).
        meta = meta[meta["actor_id"].isin(rec.allowed_actors)]
        log.info("%s is actor-restricted: scoring %d clips from %d allowed actors", info.name, len(meta), meta["actor_id"].nunique())
    if not args.iemocap_only:
        score(rec, meta["clip_id"], meta["path_16k"], meta["actor_id"] if rec.requires_actor_ids else None).to_parquet(
            out_dir / f"{info.name}_cremad.parquet", index=False)

    if args.iemocap_test:  # Session 5 only (the held-out session of the IEMOCAP-trained heads)
        im = iemocap.to_four_class(pd.read_parquet(paths.data_cache / "iemocap_metadata.parquet"))
        im = im[im["session"] == 5]
        score(rec, im["utt_id"], im["path"], im["speaker"] if rec.requires_actor_ids else None).rename(
            columns={"clip_id": "utt_id"}).to_parquet(out_dir / f"{info.name}_iemocap_s5.parquet", index=False)


if __name__ == "__main__":
    main()
