"""Training curves for the five clean-bound settings -> figs/fig_training.pdf (cached results only, no training).

Left: reward-model score of the policy's mean edit on the 155 CREMA-D neutral test clips, per checkpoint (every 16
iterations). Right: the crowd judges' p(target) for the same edits (mean of the two CREMA-D crowd judges).
Lines: mean over seeds 0-2; shaded band: min-max over seeds.

Source: <results>/checkpoints_all.csv (one row per run and checkpoint; written by scripts/aggregate.py).

    python analysis/plot_fig_training.py [--results results/final] [--out figs/fig_training.pdf]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# label, run prefix, reward column, judge column (crowd-judge mean of the target emotion)
SETTINGS = [
    ("Odyssey / angry", "odyssey_wavlm_categorical__angry", "odyssey_wavlm_categorical__p_angry", "crowd_mean__p_angry"),
    ("Odyssey / sad", "odyssey_wavlm_categorical__sad", "odyssey_wavlm_categorical__p_sad", "crowd_mean__p_sad"),
    ("Odyssey / happy", "odyssey_wavlm_categorical__happy", "odyssey_wavlm_categorical__p_happy", "crowd_mean__p_happy"),
    ("audeering / arousal up", "audeering_msp_dim__angry", "audeering_msp_dim__arousal", "crowd_mean__p_angry"),
    ("wav2vec2-IEMOCAP / happy", "wav2vec2_iemocap_judge__happy", "wav2vec2_iemocap_judge__p_happy", "crowd_mean__p_happy"),
]
# Categorical slots 1-5 of the reference palette (validated: CVD and normal-vision separation pass; contrast is
# below 3:1 for slots 2-5, so every line also gets a marker shape and a direct end label).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
SEEDS = (0, 1, 2)


def seed_table(ck: pd.DataFrame, prefix: str, col: str) -> pd.DataFrame:
    """iter x seed table of one column for the clean-bound runs of one setting (no penalty)."""
    runs = {s: f"{prefix}__global__reinforce__s{s}__clean" for s in SEEDS}
    missing = [r for r in runs.values() if r not in set(ck["run"])]
    if missing:
        raise SystemExit(f"missing runs in checkpoints_all.csv: {missing}")
    sub = ck[ck["run"].isin(runs.values())]
    return sub.pivot_table(index="iter", columns="run", values=col)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/final", help="folder holding checkpoints_all.csv")
    ap.add_argument("--out", default="figs/fig_training.pdf")
    a = ap.parse_args()
    ck = pd.read_csv(Path(a.results) / "checkpoints_all.csv")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333", "xtick.color": "#555555",
                         "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    panels = [(axes[0], 2, "Reward-model score (mean edit, test clips)"), (axes[1], 3, "Crowd judges' p(target)")]
    for ax, k, ylabel in panels:
        for (label, prefix, *cols), c, m in zip(SETTINGS, COLORS, MARKERS):
            t = seed_table(ck, prefix, cols[k - 2])
            x, mean = t.index.to_numpy(), t.mean(axis=1).to_numpy()
            ax.fill_between(x, t.min(axis=1), t.max(axis=1), color=c, alpha=0.18, linewidth=0)
            ax.plot(x, mean, color=c, lw=2, marker=m, ms=4, label=label)
            if k == 2:  # end labels on the reward panel only; the judge curves end too close together to label
                ax.annotate(f"{mean[-1]:.2f}", (x[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7, color="#333333")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(0, 161, 32))
        ax.set_xlim(0, 172)
    axes[0].set_title("Reward", fontsize=9, loc="left")
    axes[1].set_title("Judges", fontsize=9, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out} (+ .png preview)")


if __name__ == "__main__":
    main()
