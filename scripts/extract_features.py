"""Extract frozen layer-wise mean-pooled features for a 4-class dataset.

--dataset iemocap4: IEMOCAP utterances labelled neutral/happy(+excited)/angry/sad
--dataset cremad4:  CREMA-D clips with intended ANG/HAP/NEU/SAD (all splits, 16 kHz cache)

Output: data_cache/features/<backbone>_<dataset>.npy      (N, L, D) float16
        data_cache/features/<backbone>_<dataset>.parquet  row index
Run one backbone per process (keeps GPU load modest on a 6 GB laptop GPU).
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch: avoids a pyarrow/torch import-order crash on this machine)

import argparse
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from serhack.config import load_paths
from serhack.data import iemocap
from serhack.recognizers.base import SAMPLE_RATE, length_batches
from serhack.recognizers.judge import make_backbone
from serhack.recognizers.registry import backbone_spec
from serhack.utils.audio import load_audio
from serhack.utils.log import get_logger

log = get_logger("extract_features")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, help="name under 'backbones' in configs/models.yaml")
    ap.add_argument("--dataset", choices=["iemocap4", "cremad4"], default="iemocap4")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-batch-seconds", type=float, default=60.0,
                    help="cap on padded audio per batch; IEMOCAP has utterances up to 34 s")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    paths = load_paths()
    if args.dataset == "iemocap4":
        meta = iemocap.to_four_class(pd.read_parquet(paths.data_cache / "iemocap_metadata.parquet"))
        audio_col = "path"
        index_cols = ["utt_id", "session", "speaker", "gender", "mode", "label4", "duration"]
    else:
        meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
        meta = meta[meta["is_valid"] & meta["emotion"].isin(["ANG", "HAP", "NEU", "SAD"])].reset_index(drop=True)
        audio_col = "path_16k"
        index_cols = ["clip_id", "actor_id", "sentence", "emotion", "level", "split", "duration"]
    out_dir = paths.data_cache / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{args.backbone}_{args.dataset}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = make_backbone(backbone_spec(args.backbone), device)
    log.info("%s: %d layers x %d dims, %d utterances", args.backbone, bb.num_layers, bb.dim, len(meta))

    wavs = []
    for p in tqdm(meta[audio_col], desc="load audio", unit="utt"):
        x, sr = load_audio(p)
        assert sr == SAMPLE_RATE
        wavs.append(x)
    feats = np.zeros((len(meta), bb.num_layers, bb.dim), dtype=np.float16)
    batches = length_batches([len(w) for w in wavs], args.batch_size, int(args.max_batch_seconds * SAMPLE_RATE))
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step = max(1, len(batches) // 20)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for b, idx in enumerate(batches, 1):
            feats[idx] = bb.layer_means([wavs[i] for i in idx]).cpu().numpy().astype(np.float16)
            if b % step == 0 or b == len(batches):
                mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                log.info("batch %d/%d (%.0f s elapsed, peak GPU %.2f GiB)", b, len(batches), time.time() - t0, mem)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    log.info("done in %.0f s, peak GPU memory %.2f GiB", time.time() - t0, peak)
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite features (fp16 overflow?)")

    np.save(f"{stem}.npy", feats)
    index = meta[index_cols].copy()
    if "label4" in index:
        index["label4"] = index["label4"].astype(str)
    index.to_parquet(f"{stem}.parquet", index=False)
    log.info("saved %s.npy %s", stem, feats.shape)


if __name__ == "__main__":
    main()
