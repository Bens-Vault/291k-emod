"""Train a prosody-editing policy against one reward model (single-step bandit; resumable).

Each iteration samples ``clips_per_iter`` train-split neutral clips and ``samples_per_clip`` actions per clip,
edits and scores them (cached), and updates the policy with REINFORCE or PPO using a learned per-clip
baseline. Checkpoints (policy, optimisers, baseline, RNG states) are written every ``ckpt_every`` iterations,
including iteration 0 (the initial policy).

Run dir: results/rl/runs/<run>/ with config.json, log.csv, checkpoints/ck_<iter>.pt
``--corpus iemocap`` trains on IEMOCAP Sessions 1-4 neutral clips (run name suffix ``__iemocap``).
``--reward-model ensemble`` (angry/happy) uses the worst-case ensemble reward (serhack.rl.ensemble); log.csv then
also has, per component, the batch mean of its raw and normalised score and how often it was the minimum.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

from serhack.config import load_paths
from serhack.rl import algos
from serhack.rl.ensemble import ENSEMBLE, EnsembleEnv
from serhack.rl.env import KNOBS, ProsodyEnv
from serhack.rl.features import FEAT_DIM, clip_features
from serhack.rl.policy import ValueBaseline, make_policy, mean_edit_magnitude
from serhack.utils.gpu import gpu_status, thermal_pause
from serhack.utils.log import get_logger

log = get_logger("rl_train")


def run_name(a) -> str:
    """Wide bounds without a penalty keep the original name (so earlier runs can be reused)."""
    name = f"{a.reward_model}__{a.target}__{a.policy}__{a.algo}__s{a.seed}"
    if getattr(a, "bounds", "wide") != "wide":
        name += f"__{a.bounds}"
    if getattr(a, "penalty_lambda", 0.0):
        name += f"__pen{a.penalty_lambda:g}"
    if getattr(a, "corpus", "cremad") != "cremad":
        name += f"__{a.corpus}"
    return name + (f"__{a.tag}" if a.tag else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reward-model", required=True)
    ap.add_argument("--target", required=True, choices=["happy", "angry", "sad"])
    ap.add_argument("--policy", default="global", choices=["global", "conditioned"])
    ap.add_argument("--algo", default="reinforce", choices=["reinforce", "ppo"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=160)
    ap.add_argument("--clips-per-iter", type=int, default=32)
    ap.add_argument("--samples-per-clip", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=16)
    ap.add_argument("--sigma0", type=float, default=0.5, help="initial std in pre-squash space")
    ap.add_argument("--lr", type=float, default=None, help="default 0.05 (global) / 1e-3 (conditioned)")
    ap.add_argument("--ent-coef", type=float, default=None, help="default 0 (reinforce) / 0.01 (ppo)")
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4, help="edit processes")
    ap.add_argument("--tag", default="", help="suffix for the run name (e.g. smoke tests)")
    ap.add_argument("--bounds", default="wide", choices=["wide", "clean"])
    ap.add_argument("--penalty-lambda", type=float, default=0.0, help="plausibility penalty weight (0 = off)")
    ap.add_argument("--corpus", default="cremad", choices=["cremad", "iemocap"], help="training clips")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    lr = args.lr if args.lr is not None else (0.05 if args.policy == "global" else 1e-3)
    ent_coef = args.ent_coef if args.ent_coef is not None else (0.0 if args.algo == "reinforce" else 0.01)

    out = load_paths().results / "rl" / "runs" / run_name(args)
    ck_dir = out / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    if args.reward_model == ENSEMBLE:
        if args.penalty_lambda or args.corpus != "cremad":
            raise SystemExit("the ensemble reward has no plausibility penalty and is calibrated on CREMA-D only")
        env = EnsembleEnv(args.target, split="train", workers=args.workers, bounds=args.bounds)
    else:
        env = ProsodyEnv(args.reward_model, args.target, split="train", workers=args.workers, bounds=args.bounds,
                         penalty_lambda=args.penalty_lambda, corpus=args.corpus)
    cfg = {**vars(args), "lr": lr, "ent_coef": ent_coef, "run": run_name(args), "feat_dim": FEAT_DIM,
           "reward_precision": getattr(env, "reward_precision", "see ensemble components"),
           "bounds_low": list(env.bounds.low), "bounds_high": list(env.bounds.high), "penalty_tau": env.penalty_tau}
    if args.reward_model == ENSEMBLE:
        cfg["ensemble_components"] = [{"name": c.name, "model": c.model, "column": c.column, "neutral_train_mean": c.lo,
                                       "acted_train_mean": c.hi} for c in env.components]
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    feats_all = torch.from_numpy(clip_features(env.clips["clip_id"].tolist()))
    n_clips = len(env.clips)
    policy = make_policy(args.policy, args.sigma0, FEAT_DIM, mu0=env.bounds.identity_u)
    baseline = ValueBaseline(FEAT_DIM)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    bopt = torch.optim.Adam(baseline.parameters(), lr=1e-3)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    start, rows = 0, []

    cks = sorted(ck_dir.glob("ck_*.pt"))
    if cks:  # resume
        state = torch.load(cks[-1], weights_only=False)
        policy.load_state_dict(state["policy"]); opt.load_state_dict(state["opt"])
        baseline.load_state_dict(state["baseline"]); bopt.load_state_dict(state["bopt"])
        rng.bit_generator.state = state["np_rng"]; torch.set_rng_state(state["torch_rng"]); gen.set_state(state["gen"])
        start = state["iter"]
        if (out / "log.csv").is_file():
            rows = pd.read_csv(out / "log.csv").query("iter <= @start").to_dict("records")
        log.info("resuming %s from iteration %d", run_name(args), start)

    def save(it: int) -> None:
        torch.save({"iter": it, "policy": policy.state_dict(), "opt": opt.state_dict(), "baseline": baseline.state_dict(),
                    "bopt": bopt.state_dict(), "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "gen": gen.get_state(), "config": cfg}, ck_dir / f"ck_{it:04d}.pt")

    def mean_knobs() -> np.ndarray:
        with torch.no_grad():
            mu, _ = policy.params(feats_all, n_clips)
        return env.bounds.squash(mu.detach().numpy()).mean(axis=0)  # expand() views of a Parameter keep requires_grad

    if start == 0:
        save(0)
    t_start = time.time()
    try:
        for it in range(start + 1, args.iters + 1):
            t0 = time.time()
            idx = np.repeat(rng.choice(n_clips, size=args.clips_per_iter, replace=False), args.samples_per_clip)
            feats = feats_all[idx]
            with torch.no_grad():
                u = policy.dist(feats, len(idx)).sample()
            scored_before = env.n_scored
            res = env.step_full(idx, u.numpy())
            r = res["reward"]
            batch = algos.Batch(feats=feats, u=u, reward=torch.tensor(r, dtype=torch.float32))
            adv = algos.advantages(batch, baseline)
            if args.algo == "reinforce":
                stats = algos.reinforce_update(policy, opt, batch, adv, ent_coef)
            else:
                stats = algos.ppo_update(policy, opt, batch, adv, epochs=args.ppo_epochs, clip_eps=args.clip_eps,
                                         ent_coef=ent_coef, generator=gen)
            vloss = algos.fit_baseline(baseline, bopt, batch)
            with torch.no_grad():
                kl = float(policy.kl_to_initial(feats_all, n_clips))
                _, log_std = policy.params(feats_all, n_clips)
            dt = time.time() - t0
            comp = {}
            if "components_norm" in res:
                stack = np.stack(list(res["components_norm"].values()))
                arg = stack.argmin(axis=0)
                for k, name in enumerate(res["components_norm"]):
                    comp.update({f"comp_{name}_raw": float(res["components_raw"][name].mean()),
                                 f"comp_{name}_norm": float(res["components_norm"][name].mean()),
                                 f"comp_{name}_argmin": float((arg == k).mean())})
            rows.append({"iter": it, "rollouts": it * len(idx), "reward_mean": float(r.mean()), "reward_max": float(r.max()),
                         "score_mean": float(res["score"].mean()), "plaus_mean": float(np.nanmean(res["plaus"])) if args.penalty_lambda else np.nan,
                         "edit_magnitude": mean_edit_magnitude(policy, feats_all, n_clips),
                         "kl": kl, "std_mean": float(torch.exp(log_std).mean()), "value_loss": vloss,
                         "new_evals": env.n_scored - scored_before, "sec": dt, "sec_per_1k": 1000 * dt / len(idx),
                         **{f"mean_{k}": v for k, v in zip(KNOBS, mean_knobs())}, **comp, **stats})
            if it % 10 == 0 or it == args.iters:
                g = gpu_status() or {}
                log.info("it %d: reward %.3f (score %.3f)  magnitude %.2f  KL %.3f  std %.2f  knobs %s  %.1f s/1k rollouts  GPU %s C",
                         it, r.mean(), rows[-1]["score_mean"], rows[-1]["edit_magnitude"], kl, rows[-1]["std_mean"],
                         np.round(mean_knobs(), 2).tolist(), rows[-1]["sec_per_1k"], g.get("temp_c"))
                pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
                thermal_pause(log)
            thermal_pause(log, max_c=80.0, resume_c=70.0)  # every iteration: waits only, never changes results
            if it % args.ckpt_every == 0 or it == args.iters:
                env.flush()
                save(it)
                pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
    finally:
        env.close()
        pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
    log.info("done %s in %.0f s", run_name(args), time.time() - t_start)


if __name__ == "__main__":
    main()
