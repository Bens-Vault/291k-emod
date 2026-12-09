"""Over-optimisation, Odyssey / angry -> figs/fig_overopt.pdf (cached results only, no training).

Left: reward (Odyssey p(angry)) and judge (crowd judges' p(angry)) of the policy's mean edit on the 155 CREMA-D
neutral test clips against edit magnitude. One marker per checkpoint (every 16 iterations), mean of seeds 0-2;
solid = clean bounds, dashed = wide bounds.
Right: the same checkpoints in judge arousal-valence space, with q = crowd-judge class probabilities,
arousal = q(angry) + q(happy), valence = (q(happy) - q(angry) - q(sad)) / (q(happy) + q(angry) + q(sad))
(for a set of clips: ratio of the summed numerator and denominator), plus the acted references.

Sources: <results>/checkpoints_all.csv (left), <results>/v3/av_trajectories.csv and the acted-reference line of
<results>/v3/arousal_valence_tables.md (right; both written by scripts/arousal_valence.py).

    python analysis/plot_fig_overopt.py [--results results/final] [--out figs/fig_overopt.pdf]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REWARD = "odyssey_wavlm_categorical__p_angry"
JUDGE = "crowd_mean__p_angry"
RUNS = {"clean": [f"odyssey_wavlm_categorical__angry__global__reinforce__s{s}__clean" for s in (0, 1, 2)],
        "wide": [f"odyssey_wavlm_categorical__angry__global__reinforce__s{s}" for s in (0, 1, 2)]}
AV_COMBO = {"clean": "odyssey_angry", "wide": "odyssey_angry_wide"}
STYLE = {"clean": "-", "wide": "--"}
C_REWARD, C_JUDGE = "#257de0", "#f47230"  # reference palette slots 1-2
EMO = {"neutral": "#555555", "angry": "#c0392b", "happy": "#b07800", "sad": "#1f4e79"}
REF_OFFSET = {"unedited neutral": (7, 2), "acted sad": (7, -10), "acted happy": (-60, 4), "acted angry": (-24, 8)}


def acted_refs(md: Path) -> dict[str, tuple[float, float]]:
    """Parse 'Unedited neutral: judge arousal A ..., judge valence V' and the acted references from the tables file."""
    text = md.read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.startswith("Unedited neutral:"))
    num = r"([+\-−]?\d+\.\d+)"
    f = lambda s: float(s.replace("−", "-"))
    out = {}
    m = re.search(rf"judge arousal {num} \[[^\]]*\], judge valence {num}", line)
    out["unedited neutral"] = (f(m.group(1)), f(m.group(2)))
    for emo in ("happy", "angry", "sad"):
        m = re.search(rf"{emo}: arousal {num} \[[^\]]*\], valence {num}", line)
        out[f"acted {emo}"] = (f(m.group(1)), f(m.group(2)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/final")
    ap.add_argument("--out", default="figs/fig_overopt.pdf")
    a = ap.parse_args()
    root = Path(a.results)
    ck = pd.read_csv(root / "checkpoints_all.csv")
    av = pd.read_csv(root / "v3" / "av_trajectories.csv")
    refs = acted_refs(root / "v3" / "arousal_valence_tables.md")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333", "xtick.color": "#555555",
                         "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    for b, runs in RUNS.items():
        sub = ck[ck["run"].isin(runs)]
        if sub["run"].nunique() != 3:
            raise SystemExit(f"expected 3 seeds for {b}, found {sorted(sub['run'].unique())}")
        g = sub.groupby("iter")[["edit_magnitude", REWARD, JUDGE]].mean()
        for col, c, name in ((REWARD, C_REWARD, "reward: Odyssey p(angry)"), (JUDGE, C_JUDGE, "judges: p(angry)")):
            ax1.plot(g["edit_magnitude"], g[col], STYLE[b], color=c, lw=2, marker="o", ms=4,
                     mfc=c if b == "clean" else "white", label=f"{name}, {b}")
            ax1.annotate(f"{b} {g[col].iloc[-1]:.2f}", (g["edit_magnitude"].iloc[-1], g[col].iloc[-1]),
                         xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color="#333333")
        t = av[av["combo"] == AV_COMBO[b]].sort_values("iter")
        ax2.plot(t["judge_arousal"], t["judge_valence"], STYLE[b], color=C_REWARD if b == "clean" else "#7a5af5",
                 lw=2, marker="o", ms=4, mfc="white" if b == "wide" else None, label=f"Odyssey / angry, {b}")
        ax2.annotate(f"{b}, it 160", (t["judge_arousal"].iloc[-1], t["judge_valence"].iloc[-1]), xytext=(6, -10),
                     textcoords="offset points", fontsize=7, color="#333333")
    ax1.set_xlabel("Edit magnitude (standardised distance from no edit)")
    ax1.set_ylabel("Score on test clips")
    ax1.set_title("Reward vs judges", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=6.5, loc="upper left")

    for name, (x, y) in refs.items():
        emo = name.split()[-1]
        ax2.plot(x, y, marker="s" if "neutral" in name else "*", ms=8 if "neutral" in name else 11, ls="none",
                 color=EMO[emo], mec="white", mew=0.8, zorder=5)
        ax2.annotate(name, (x, y), xytext=REF_OFFSET[name], textcoords="offset points", fontsize=7, color="#333333")
    ax2.axhline(0, color="#bdbdbd", lw=0.8)
    ax2.set_xlabel("Judge arousal  q(angry) + q(happy)")
    ax2.set_ylabel("Judge valence")
    ax2.set_ylim(-1.0, 0.6)
    ax2.set_title("Judge arousal-valence", fontsize=9, loc="left")
    ax2.set_xlim(0.0, 0.75)
    ax2.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out} (+ .png preview)")


if __name__ == "__main__":
    main()
