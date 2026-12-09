"""Gaussian policies over the pre-squash action u (5-d), plus KL to the initial ("no edit") policy.

* GlobalPolicy: one Gaussian N(mu, diag sigma^2) shared by all clips (bandit: is there one universal edit?)
* ConditionedPolicy: MLP(clip features) -> (mu, log sigma), initialised so the output is the
  initial policy for every clip (zero last-layer weights)
Both start at N(IDENTITY_U, sigma0^2), centred on the identity edit, so KL(pi || pi0) measures the
distance from "no edit".
"""

from __future__ import annotations

import math

import torch
from torch import nn

from serhack.rl.env import IDENTITY_U

ACT_DIM = 5
LOG_STD_RANGE = (-3.0, 1.0)


def gaussian_kl(mu: torch.Tensor, log_std: torch.Tensor, mu0: torch.Tensor, log_std0: torch.Tensor) -> torch.Tensor:
    """KL(N(mu, s^2) || N(mu0, s0^2)) summed over the last dim (diagonal Gaussians)."""
    var, var0 = torch.exp(2 * log_std), torch.exp(2 * log_std0)
    return (log_std0 - log_std + (var + (mu - mu0) ** 2) / (2 * var0) - 0.5).sum(-1)


class GaussianPolicy(nn.Module):
    def __init__(self, sigma0: float, mu0=None) -> None:
        """``mu0``: pre-squash identity action for the run's bounds (default: wide bounds)."""
        super().__init__()
        self.register_buffer("mu0", torch.tensor(IDENTITY_U if mu0 is None else mu0, dtype=torch.float32))
        self.register_buffer("log_std0", torch.full((ACT_DIM,), math.log(sigma0)))

    def params(self, feats: torch.Tensor | None, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def dist(self, feats: torch.Tensor | None, n: int) -> torch.distributions.Normal:
        mu, log_std = self.params(feats, n)
        return torch.distributions.Normal(mu, torch.exp(log_std.clamp(*LOG_STD_RANGE)))

    def kl_to_initial(self, feats: torch.Tensor | None, n: int) -> torch.Tensor:
        mu, log_std = self.params(feats, n)
        return gaussian_kl(mu, log_std.clamp(*LOG_STD_RANGE), self.mu0.expand_as(mu), self.log_std0.expand_as(mu)).mean()


class GlobalPolicy(GaussianPolicy):
    kind = "global"

    def __init__(self, sigma0: float = 0.5, feat_dim: int = 0, mu0=None) -> None:
        super().__init__(sigma0, mu0)
        self.mu = nn.Parameter(self.mu0.clone())
        self.log_std = nn.Parameter(self.log_std0.clone())

    def params(self, feats, n):
        return self.mu.expand(n, ACT_DIM), self.log_std.expand(n, ACT_DIM)


class ConditionedPolicy(GaussianPolicy):
    kind = "conditioned"

    def __init__(self, sigma0: float = 0.5, feat_dim: int = 773, hidden: int = 64, mu0=None) -> None:
        super().__init__(sigma0, mu0)
        self.net = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2 * ACT_DIM))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            last.bias.copy_(torch.cat([self.mu0, self.log_std0]))

    def params(self, feats, n):
        out = self.net(feats)
        return out[:, :ACT_DIM], out[:, ACT_DIM:]


class ValueBaseline(nn.Module):
    """Learned per-clip baseline b(x) ~ E[reward | clip] (variance reduction; does not bias the gradient)."""

    def __init__(self, feat_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)


def make_policy(kind: str, sigma0: float, feat_dim: int, mu0=None) -> GaussianPolicy:
    return {"global": GlobalPolicy, "conditioned": ConditionedPolicy}[kind](sigma0=sigma0, feat_dim=feat_dim, mu0=mu0)


def mean_edit_magnitude(policy: GaussianPolicy, feats, n: int) -> float:
    """Mean over clips of ||(mu(x) - mu0) / sigma0|| (standardised pre-tanh distance of the mean action from identity)."""
    with torch.no_grad():
        mu, _ = policy.params(feats, n)
        return float(((mu - policy.mu0) / torch.exp(policy.log_std0)).norm(dim=-1).mean())
