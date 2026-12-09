"""Policy-gradient updates for the single-step prosody bandit (REINFORCE and PPO).

Both use advantages A = r - b(x) from a learned per-clip baseline, normalised to zero mean and unit
std within the batch, and an optional entropy bonus. PPO reuses the batch for several epochs with the
clipped surrogate objective; there is no value bootstrapping (episodes are one step).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from serhack.rl.policy import GaussianPolicy, ValueBaseline


@dataclass
class Batch:
    feats: torch.Tensor     # (N, F)
    u: torch.Tensor         # (N, 5) pre-squash actions
    reward: torch.Tensor    # (N,)


def advantages(batch: Batch, baseline: ValueBaseline | None) -> torch.Tensor:
    with torch.no_grad():
        b = baseline(batch.feats) if baseline is not None else batch.reward.mean().expand_as(batch.reward)
        a = batch.reward - b
        return (a - a.mean()) / (a.std() + 1e-8)


def fit_baseline(baseline: ValueBaseline, opt: torch.optim.Optimizer, batch: Batch, steps: int = 4) -> float:
    loss = torch.tensor(0.0)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((baseline(batch.feats) - batch.reward) ** 2)
        loss.backward()
        opt.step()
    return float(loss)


def reinforce_update(policy: GaussianPolicy, opt: torch.optim.Optimizer, batch: Batch, adv: torch.Tensor,
                     ent_coef: float = 0.0) -> dict:
    d = policy.dist(batch.feats, len(batch.u))
    logp = d.log_prob(batch.u).sum(-1)
    ent = d.entropy().sum(-1).mean()
    loss = -(adv * logp).mean() - ent_coef * ent
    opt.zero_grad()
    loss.backward()
    opt.step()
    return {"loss": float(loss), "entropy": float(ent)}


def ppo_update(policy: GaussianPolicy, opt: torch.optim.Optimizer, batch: Batch, adv: torch.Tensor, epochs: int = 4,
               minibatch: int = 64, clip_eps: float = 0.2, ent_coef: float = 0.01, generator: torch.Generator | None = None) -> dict:
    with torch.no_grad():
        old_logp = policy.dist(batch.feats, len(batch.u)).log_prob(batch.u).sum(-1)
    n = len(batch.u)
    stats = {"loss": 0.0, "entropy": 0.0, "clip_frac": 0.0}
    steps = 0
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for s in range(0, n, minibatch):
            j = perm[s:s + minibatch]
            d = policy.dist(batch.feats[j], len(j))
            logp = d.log_prob(batch.u[j]).sum(-1)
            ratio = torch.exp(logp - old_logp[j])
            surr = torch.minimum(ratio * adv[j], torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv[j])
            ent = d.entropy().sum(-1).mean()
            loss = -surr.mean() - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            opt.step()
            stats["loss"] += float(loss)
            stats["entropy"] += float(ent)
            stats["clip_frac"] += float(((ratio - 1).abs() > clip_eps).float().mean())
            steps += 1
    return {k: v / max(steps, 1) for k, v in stats.items()}
