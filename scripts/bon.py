"""J3: best-of-n baseline. Sample actions from the RL initial policy, keep the reward model's favourite per clip.

For each test-split neutral clip, draw N = max(ns) pre-squash actions u ~ N(u_identity, sigma0^2) (same squash
and bounds as the RL runs), score all with the reward model, and for every n in ``ns`` select the best of the
first n draws. The draws depend only on the seed, so reward models and targets share them; Odyssey's three
targets reuse the same cached edits. Selected edits go to the shared eval manifests (light protocol; quality
metrics only for n = 1 and the largest n).

x-axis: the selected action's edit magnitude ||(u - u_identity) / sigma0|| (comparable to the RL mean
action's) and the analytic best-of-n KL bound log n - (n-1)/n.
Writes results/rl/bon/<reward_model>__<target>__<bounds>/{bon_map.parquet, draws.npz, config.json}.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

from serhack.config import load_paths
from serhack.rl.env import BOUNDS, ProsodyEnv, edit_magnitude, neutral_clips, round_knobs
from serhack.rl.evalset import add_items, make_item, render_pending
from serhack.utils.log import get_logger

log = get_logger("bon")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reward-model", required=True)
    ap.add_argument("--target", required=True, choices=["happy", "angry", "sad"])
    ap.add_argument("--bounds", default="clean", choices=["wide", "clean"])
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--sigma0", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--block", type=int, default=8, help="draws per scoring call")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    bounds = BOUNDS[args.bounds]
    clips = neutral_clips("test")
    if args.max_clips:
        clips = clips.head(args.max_clips)
    name = f"{args.reward_model}__{args.target}__{args.bounds}"
    out = load_paths().results / "rl" / "bon" / name
    out.mkdir(parents=True, exist_ok=True)

    n_max = max(args.ns)
    rng = np.random.default_rng(args.seed)
    u = bounds.identity_u + args.sigma0 * rng.standard_normal((n_max, len(clips), 5))
    env = ProsodyEnv(args.reward_model, args.target, split="test", workers=args.workers, bounds=bounds, clips=clips,
                     training_reward_fp16=True)  # best-of-n selection reward = training-reward precision (as J3)
    (out / "config.json").write_text(json.dumps({**vars(args), "reward_precision": env.reward_precision}, indent=2), encoding="utf-8")
    rewards = np.zeros((n_max, len(clips)))
    idx = np.arange(len(clips))
    try:
        for s in range(0, n_max, args.block):
            k = range(s, min(s + args.block, n_max))
            r, _ = env.step(np.tile(idx, len(k)), u[list(k)].reshape(-1, 5))
            rewards[list(k)] = r.reshape(len(k), len(clips))
            log.info("%s: %d/%d draws per clip (%d fresh evaluations so far)", name, k[-1] + 1, n_max, env.n_scored)
    finally:
        env.close()
    np.savez_compressed(out / "draws.npz", u=u, rewards=rewards)

    rows, items, full_ids = [], [], set()
    for n in sorted(args.ns):
        best = rewards[:n].argmax(axis=0)
        u_sel = u[best, idx]
        knobs = round_knobs(bounds.squash(u_sel), bounds)
        mag = edit_magnitude(u_sel, bounds, args.sigma0)
        for i, c in clips.iterrows():
            item = make_item(c, knobs[i])
            items.append(item)
            if n in (1, max(args.ns)):
                full_ids.add(item["item_id"])
            rows.append({"combo": name, "n": n, "clip_id": c["clip_id"], "item_id": item["item_id"], "draw": int(best[i]),
                         "edit_magnitude": float(mag[i]), "kl_bon": float(np.log(n) - (n - 1) / n),
                         "reward_selected": float(rewards[best[i], i]), "full": n in (1, max(args.ns))})
    bmap = pd.DataFrame(rows)
    bmap.to_parquet(out / "bon_map.parquet", index=False)
    n_new, n_full = add_items(pd.DataFrame(items), full_ids)
    log.info("%s: selected %d edits (%d new eval items, %d new full); reward by n: %s", name, len(bmap), n_new, n_full,
             bmap.groupby("n")["reward_selected"].mean().round(3).to_dict())
    log.info("rendered + measured %d new items", render_pending(args.workers))


if __name__ == "__main__":
    main()
