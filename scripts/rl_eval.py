"""Checkpoint evaluation items for RL runs (light protocol), then render + measure.

Light protocol, per checkpoint, on the 155 test-split neutral clips:
  * every checkpoint: the policy's mean action, scored by the reward candidates, both crowd judges,
    ECAPA speaker similarity and prosody plausibility;
  * checkpoints nearest 0%, 50% and 100% of training: also ``--samples`` sampled actions per clip, and
    quality metrics (UTMOS, DNSMOS, WER) for the mean action and the samples.
Actions are squashed with the run's own bounds. Writes results/rl/runs/<run>/eval_map.parquet and appends
to the shared eval manifests (serhack.rl.evalset).
``--corpus iemocap`` evaluates on the IEMOCAP Session 5 source clips (separate eval store); its map is
eval_map_iemocap.parquet for CREMA-D-trained runs (zero-shot transfer) and eval_map.parquet for IEMOCAP runs.
``--final-only`` evaluates only the final checkpoint's mean action, with quality metrics (zero-shot transfer). Score afterwards with sweep_score_all.py (light scorers on
manifest.parquet, quality scorers on manifest_full.parquet).
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json

import numpy as np
import pandas as pd
import torch

from serhack.config import load_paths
from serhack.rl.env import BOUNDS, edit_magnitude, neutral_clips, round_knobs
from serhack.rl.evalset import add_items, make_item, render_pending
from serhack.rl.features import FEAT_DIM, clip_features
from serhack.rl.policy import make_policy
from serhack.utils.log import get_logger

log = get_logger("rl_eval")


def full_iters(iters: list[int], total: int) -> set[int]:
    """Checkpoint iterations nearest to 0%, 50% and 100% of ``total``."""
    return {min(iters, key=lambda i: abs(i - f * total)) for f in (0.0, 0.5, 1.0)}


def run_items(run_dir, clips: pd.DataFrame, feats: torch.Tensor, samples: int, corpus: str = "cremad",
              final_only: bool = False):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    bounds = BOUNDS[cfg.get("bounds", "wide")]
    cks = sorted((run_dir / "checkpoints").glob("ck_*.pt"))
    iters = [int(torch.load(c, weights_only=False)["iter"]) for c in cks]
    full = full_iters(iters, int(cfg["iters"]))
    if final_only:
        cks, iters, full = cks[-1:], iters[-1:], {iters[-1]}
    rows, maps, full_ids = [], [], set()
    for ck, it in zip(cks, iters):
        state = torch.load(ck, weights_only=False)
        policy = make_policy(cfg["policy"], cfg["sigma0"], cfg.get("feat_dim", FEAT_DIM), mu0=bounds.identity_u)
        policy.load_state_dict(state["policy"])
        with torch.no_grad():
            mu, log_std = policy.params(feats, len(clips))
            us = {"mean": mu.numpy()}
            if it in full and not final_only:
                eps = torch.randn((samples, *mu.shape), generator=torch.Generator().manual_seed(10_000 + it))
                us.update({f"s{k + 1}": (mu + torch.exp(log_std) * eps[k]).numpy() for k in range(samples)})
        for mode, u in us.items():
            knobs = round_knobs(bounds.squash(u), bounds)
            mag = edit_magnitude(u, bounds, cfg["sigma0"])
            for i, c in clips.iterrows():
                item = make_item(c, knobs[i], corpus)
                rows.append(item)
                if it in full:
                    full_ids.add(item["item_id"])
                maps.append({"run": run_dir.name, "iter": it, "mode": mode, "full": it in full, "clip_id": c["clip_id"],
                             "item_id": item["item_id"], "edit_magnitude": float(mag[i])})
    return pd.DataFrame(rows), pd.DataFrame(maps), full_ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directory names under results/rl/runs")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-clips", type=int, default=0, help="limit test clips (smoke tests)")
    ap.add_argument("--corpus", default="cremad", choices=["cremad", "iemocap"])
    ap.add_argument("--final-only", action="store_true", help="final checkpoint's mean action only (+ quality)")
    args = ap.parse_args()
    paths = load_paths()
    clips = neutral_clips("test", args.corpus)
    if args.max_clips:
        clips = clips.head(args.max_clips)
    feats = torch.from_numpy(clip_features(clips["clip_id"].tolist()))
    for run in args.runs:
        run_dir = paths.results / "rl" / "runs" / run
        items, mapping, full_ids = run_items(run_dir, clips, feats, args.samples, args.corpus, args.final_only)
        run_corpus = json.loads((run_dir / "config.json").read_text(encoding="utf-8")).get("corpus", "cremad")
        map_name = "eval_map.parquet" if args.corpus == run_corpus else f"eval_map_{args.corpus}.parquet"
        mapping.to_parquet(run_dir / map_name, index=False)
        n_new, n_full = add_items(items, full_ids, args.corpus)
        log.info("%s: %d checkpoints (%d with samples + quality) -> %d unique items (%d new, %d new full)", run,
                 mapping["iter"].nunique(), mapping.loc[mapping["full"], "iter"].nunique(), items["item_id"].nunique(), n_new, n_full)
    log.info("rendered + measured %d new items", render_pending(args.workers, corpus=args.corpus))


if __name__ == "__main__":
    main()
