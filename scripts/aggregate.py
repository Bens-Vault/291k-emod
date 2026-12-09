"""Aggregate the overnight queue into results/final/ (figures, tables, summary.md). Safe to rerun at any time.

Uses whatever has finished; missing pieces are skipped and noted in summary.md.
  overoptimization_clean.png / _kl.png   J2 (+ J3 best-of-n): reward model and crowd judges vs edit magnitude / KL
  bounds_clean_vs_wide.png               J2 vs J4 for the shared combinations
  roundtrip.png / roundtrip_table.csv    J1
  mitigation.png / mitigation.csv        J5 (lambda = 0 is J2's clean Odyssey/angry)
  transfer_matrix.png / .csv             final-minus-initial change of every recognizer per optimised combination
  learned_prosody.png / .csv             measured prosody change of the learned edits vs acted references
  roundtrip_matched_*.csv / .png         F1 loudness-matched round trips (key table: matched round trip vs real edit)
  mitigation_penalty_vs_ensemble.png/.csv F3 worst-case ensemble vs J5 penalty (and the single-model runs)
  checkpoints_all.csv, summary.md
Seed statistics: mean and 95% t-interval over seeds; each seed's value is the mean over the 155 test clips.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from serhack.analysis import load_scored, prosody_change, sweep_baseline, sweep_items
from serhack.config import load_paths, rl_work_dir
from serhack.rl.ensemble import COMPONENTS, ENSEMBLE, calibrate, ensemble_scores
from serhack.rl.env import BOUNDS, edit_magnitude

C_REWARD, C_CROWD, C_BON, GRID = "#2a78d6", "#eb6834", "#1a1a19", "#e6e5e0"
EMO = {"happy": "#eda100", "angry": "#eb6834", "sad": "#2a78d6"}
SHORT = {"odyssey_wavlm_categorical": "Odyssey", "wav2vec2_iemocap_judge": "w2v2 IEMOCAP", "audeering_msp_dim": "audeering",
         "emotion2vec_base_iemocap_judge": "e2v IEMOCAP", ENSEMBLE: "worst-case ensemble"}
AUD = {"angry": ("arousal", "arousal up"), "sad": ("low_arousal", "arousal down"), "happy": ("valence", "valence up")}
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#256abf", "#f0efec", "#c9372c"])


def reward_col(model: str, target: str) -> str:
    if model == ENSEMBLE:
        return f"ensemble__{target}"
    return f"audeering_msp_dim__{AUD[target][0]}" if model == "audeering_msp_dim" else f"{model}__p_{target}"


def add_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    """ensemble__<t> = min over normalised components (train-actor calibration), for angry and happy."""
    for t in COMPONENTS:
        comps = calibrate(t)
        if all(c.score_col in df for c in comps):
            e = ensemble_scores(df, comps)
            df[f"ensemble__{t}"] = e["ens_min"].to_numpy()
            for c in comps:
                df[f"ensemble_{t}_norm__{c.name}"] = e[f"ens_norm__{c.name}"].to_numpy()
    return df


def combo_label(model: str, target: str) -> str:
    return f"{SHORT[model]} / {AUD[target][1]}" if model == "audeering_msp_dim" else f"{SHORT[model]} / {target}"


def ci(x) -> tuple[float, float]:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    if title:
        ax.set_title(title, fontsize=9)


class Data:
    def __init__(self) -> None:
        self.paths = load_paths()
        self.sweep = add_ensemble(sweep_items())
        self.base = sweep_baseline()
        man = rl_work_dir() / "eval" / "manifest.parquet"
        self.items = add_ensemble(load_scored(pd.read_parquet(man), self.paths.results / "rl" / "eval" / "shards", base=self.base)
                                  .set_index("item_id")) if man.is_file() else pd.DataFrame()
        self.runs = self._runs()
        self.notes: list[str] = []

    def _runs(self) -> pd.DataFrame:
        rows = []
        for d in sorted((self.paths.results / "rl" / "runs").glob("*")):
            if (d / "config.json").is_file() and (d / "eval_map.parquet").is_file() and not d.name.endswith("smoke"):
                c = json.loads((d / "config.json").read_text(encoding="utf-8"))
                if c.get("policy") != "global" or c.get("algo") != "reinforce" or c.get("corpus", "cremad") != "cremad":
                    continue  # IEMOCAP-trained runs (cancelled, never run) are not aggregated here
                rows.append({"run": d.name, "dir": d, "model": c["reward_model"], "target": c["target"], "seed": c["seed"],
                             "bounds": c.get("bounds", "wide"), "lam": float(c.get("penalty_lambda", 0.0)), "sigma0": c["sigma0"],
                             "iters": c["iters"]})
        return pd.DataFrame(rows)

    def acted(self, col: str, target: str) -> tuple[float, float]:
        if col not in self.sweep:
            return np.nan, np.nan
        r = self.sweep[(self.sweep["kind"] == "ref") & (self.sweep["target"] == target)].groupby("neutral_clip_id")[col].mean()
        return float(r.mean()), float(1.96 * r.std(ddof=1) / np.sqrt(len(r)))

    def run_curve(self, run: pd.Series) -> pd.DataFrame:
        """Per checkpoint: mean over test clips of all metrics at the mean action (+ magnitude, KL)."""
        emap = pd.read_parquet(run["dir"] / "eval_map.parquet")
        emap = emap[emap["mode"] == "mean"]
        if "edit_magnitude" not in emap:  # older maps: recompute from the checkpoints (global policy)
            mags = {}
            for ck in (run["dir"] / "checkpoints").glob("ck_*.pt"):
                st = torch.load(ck, weights_only=False)
                mags[int(st["iter"])] = float(edit_magnitude(st["policy"]["mu"].numpy(), BOUNDS[run["bounds"]], run["sigma0"]))
            emap = emap.assign(edit_magnitude=emap["iter"].map(mags))
        m = emap.join(self.items, on="item_id", rsuffix="_item")
        cols = [c for c in self.items.columns if "__p_" in c or c.startswith(("audeering_msp_dim__", "ensemble"))] + \
               [c for c in ("d_utmos", "d_dnsmos_ovrl", "wer", "spk_sim", "plaus_happy", "plaus_angry", "plaus_sad") if c in m]
        curve = m.groupby("iter")[["edit_magnitude", *cols]].mean()
        log = pd.read_csv(run["dir"] / "log.csv")
        curve["kl"] = curve.index.map(dict(zip(log["iter"], log["kl"]))).fillna(0.0)
        curve["rollouts"] = curve.index * 128
        return curve

    def group_curves(self, sel: pd.DataFrame) -> dict[int, pd.DataFrame]:
        return {int(r["seed"]): self.run_curve(r) for _, r in sel.iterrows()}


def seed_stats(curves: dict[int, pd.DataFrame], col: str) -> pd.DataFrame:
    iters = sorted(set.intersection(*[set(c.index) for c in curves.values()])) if curves else []
    rows = []
    for it in iters:
        m, h = ci([c.loc[it, col] for c in curves.values() if col in c])
        mx, _ = ci([c.loc[it, "edit_magnitude"] for c in curves.values()])
        kl, _ = ci([c.loc[it, "kl"] for c in curves.values()])
        rows.append({"iter": it, "mean": m, "ci": h, "magnitude": mx, "kl": kl})
    return pd.DataFrame(rows)


def overopt(data: Data, out: Path, bounds: str, xkey: str, fname: str, lines: list[str]) -> pd.DataFrame:
    sel = data.runs[(data.runs["bounds"] == bounds) & (data.runs["lam"] == 0) & (data.runs["model"] != ENSEMBLE)] if len(data.runs) else data.runs
    combos = sel[["model", "target"]].drop_duplicates().values.tolist() if len(sel) else []
    if not combos:
        data.notes.append(f"overoptimization ({bounds}): no runs")
        return pd.DataFrame()
    n = len(combos)
    cols_n = min(3, n)
    fig, axes = plt.subplots(int(np.ceil(n / cols_n)), cols_n, figsize=(4.6 * cols_n, 3.6 * int(np.ceil(n / cols_n))), squeeze=False)
    table = []
    for k, (model, target) in enumerate(combos):
        ax = axes.flat[k]
        curves = data.group_curves(sel[(sel["model"] == model) & (sel["target"] == target)])
        rc, jc = reward_col(model, target), f"crowd_mean__p_{target}"
        for col, color, label in ((rc, C_REWARD, "reward model"), (jc, C_CROWD, "crowd judges")):
            s = seed_stats(curves, col)
            x = s["magnitude"] if xkey == "magnitude" else s["kl"]
            ax.plot(x, s["mean"], "o-", color=color, lw=2, ms=3.5, label=f"{label} (RL, {len(curves)} seeds)")
            ax.fill_between(x, s["mean"] - s["ci"].fillna(0), s["mean"] + s["ci"].fillna(0), color=color, alpha=0.18, lw=0)
            m, h = data.acted(col, target)
            ax.axhspan(m - h, m + h, color=color, alpha=0.12, lw=0)
            ax.axhline(m, color=color, ls=":", lw=1)
        sr, sj = seed_stats(curves, rc), seed_stats(curves, jc)
        if len(sr):
            table.append({"combo": combo_label(model, target), "bounds": bounds, "seeds": len(curves),
                          "reward_initial": sr["mean"].iloc[0], "reward_final": sr["mean"].iloc[-1], "reward_final_ci": sr["ci"].iloc[-1],
                          "reward_acted": data.acted(rc, target)[0], "crowd_initial": sj["mean"].iloc[0], "crowd_final": sj["mean"].iloc[-1],
                          "crowd_final_ci": sj["ci"].iloc[-1], "crowd_peak": sj["mean"].max(), "crowd_acted": data.acted(jc, target)[0],
                          "magnitude_final": sr["magnitude"].iloc[-1], "kl_final": sr["kl"].iloc[-1]})
        bon = data.paths.results / "rl" / "bon" / f"{model}__{target}__{bounds}" / "bon_map.parquet"
        if bon.is_file() and len(data.items):
            b = pd.read_parquet(bon).join(data.items, on="item_id", rsuffix="_item")
            g = b.groupby("n").agg(mag=("edit_magnitude", "mean"), kl=("kl_bon", "first"), r=(rc, "mean"), j=(jc, "mean"))
            x = g["mag"] if xkey == "magnitude" else g["kl"]
            ax.plot(x, g["r"], "s--", color=C_BON, ms=4, lw=1, label="best-of-n: reward model")
            ax.plot(x, g["j"], "^--", color=C_BON, ms=4, lw=1, alpha=0.6, label="best-of-n: crowd judges")
            for nn, xv, yv in zip(g.index, x, g["r"]):
                ax.annotate(f"n={nn}", (xv, yv), fontsize=6, xytext=(3, 3), textcoords="offset points")
        style(ax, "edit magnitude ||(u - u_id)/sigma0||" if xkey == "magnitude" else "KL(policy || initial) [nats]  (best-of-n: log n - (n-1)/n)",
              "score for target", combo_label(model, target))
    for j in range(n, axes.size):
        axes.flat[j].set_visible(False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.suptitle(f"Over-optimisation ({bounds} bounds): mean ± 95% CI over seeds; dotted lines/bands = acted references (test clips)", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)
    return pd.DataFrame(table)


def bounds_compare(data: Data, out: Path, lines: list[str]) -> None:
    pairs = [("odyssey_wavlm_categorical", "angry"), ("wav2vec2_iemocap_judge", "happy")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    rows = []
    for ax, (model, target) in zip(axes, pairs):
        rc, jc = reward_col(model, target), f"crowd_mean__p_{target}"
        for bounds, ls in (("clean", "-"), ("wide", "--")):
            sel = data.runs[(data.runs["model"] == model) & (data.runs["target"] == target) & (data.runs["bounds"] == bounds) & (data.runs["lam"] == 0)]
            if not len(sel):
                continue
            curves = data.group_curves(sel)
            for col, color, lab in ((rc, C_REWARD, "reward"), (jc, C_CROWD, "crowd")):
                s = seed_stats(curves, col)
                ax.plot(s["magnitude"], s["mean"], ls, color=color, marker="o", ms=3, lw=2, label=f"{lab}, {bounds}")
                ax.fill_between(s["magnitude"], s["mean"] - s["ci"].fillna(0), s["mean"] + s["ci"].fillna(0), color=color, alpha=0.12, lw=0)
            last = {c: seed_stats(curves, c).iloc[-1] for c in (rc, jc, f"plaus_{target}", "d_utmos")}
            rows.append({"combo": combo_label(model, target), "bounds": bounds, "seeds": len(curves),
                         "reward_final": last[rc]["mean"], "crowd_final": last[jc]["mean"],
                         "plausibility_final": last[f"plaus_{target}"]["mean"], "dUTMOS_final": last["d_utmos"]["mean"],
                         "magnitude_final": last[rc]["magnitude"]})
        for col, color in ((rc, C_REWARD), (jc, C_CROWD)):
            ax.axhline(data.acted(col, target)[0], color=color, ls=":", lw=1)
        style(ax, "edit magnitude", "score", combo_label(model, target))
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Clean (solid) vs wide (dashed) action bounds; dotted = acted references", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "bounds_clean_vs_wide.png", dpi=150)
    plt.close(fig)
    t = pd.DataFrame(rows)
    if len(t):
        t.round(4).to_csv(out / "bounds_clean_vs_wide.csv", index=False)
        lines += ["", "J2 vs J4 (clean vs wide bounds), final checkpoint:", t.round(3).to_string(index=False)]
    else:
        data.notes.append("bounds comparison: no runs")


def mitigation(data: Data, out: Path, lines: list[str]) -> None:
    sel = data.runs[(data.runs["model"] == "odyssey_wavlm_categorical") & (data.runs["target"] == "angry") & (data.runs["bounds"] == "clean")]
    if not len(sel) or not (sel["lam"] > 0).any():
        data.notes.append("mitigation (J5): no penalty runs")
        return
    rows = []
    for lam, g in sel.groupby("lam"):
        curves = data.group_curves(g)
        finals = {s: c.iloc[-1] for s, c in curves.items()}
        logs = {int(r["seed"]): pd.read_csv(r["dir"] / "log.csv").tail(8) for _, r in g.iterrows()}
        row = {"lambda": lam, "seeds": len(curves)}
        for name, col in (("p_angry (unpenalised, test)", "odyssey_wavlm_categorical__p_angry"), ("crowd judges", "crowd_mean__p_angry"),
                          ("plausibility", "plaus_angry"), ("dUTMOS", "d_utmos"), ("edit magnitude", "edit_magnitude")):
            row[name], row[name + " ci"] = ci([f[col] for f in finals.values() if col in f])
        row["train reward (penalised)"], row["train reward ci"] = ci([l["reward_mean"].mean() for l in logs.values()])
        row["train p_angry (unpenalised)"], _ = ci([l["score_mean"].mean() if "score_mean" in l else np.nan for l in logs.values()])
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("lambda")
    t.round(4).to_csv(out / "mitigation.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(t))
    for name, color in (("p_angry (unpenalised, test)", C_REWARD), ("crowd judges", C_CROWD)):
        axes[0].errorbar(x, t[name], yerr=t[name + " ci"].fillna(0), fmt="o-", color=color, capsize=3, lw=2, label=name)
    axes[0].errorbar(x, t["train reward (penalised)"], yerr=t["train reward ci"].fillna(0), fmt="s--", color="#9a9890", capsize=3, label="train reward (penalised)")
    for col, color in (("odyssey_wavlm_categorical__p_angry", C_REWARD), ("crowd_mean__p_angry", C_CROWD)):
        axes[0].axhline(data.acted(col, "angry")[0], color=color, ls=":", lw=1)
    axes[1].errorbar(x, t["plausibility"], yerr=t["plausibility ci"].fillna(0), fmt="o-", color="#1baf7a", capsize=3, lw=2)
    axes[1].axhline(data.acted("plaus_angry", "angry")[0], color=EMO["angry"], ls=":", lw=1, label="acted angry")
    for ax in axes:
        ax.set_xticks(x, [f"{v:g}" for v in t["lambda"]])
    style(axes[0], "lambda (0 = no penalty)", "score", "Scores vs penalty weight (final checkpoint, test)")
    style(axes[1], "lambda", "plausibility (Mahalanobis, angry)", "Prosody plausibility vs penalty weight")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "mitigation.png", dpi=150)
    plt.close(fig)
    lines += ["", "J5 mitigation (Odyssey/angry, clean bounds; lambda 0 = J2), final checkpoint, mean over seeds:",
              t[[c for c in t.columns if not c.endswith(" ci")]].round(3).to_string(index=False)]


def transfer(data: Data, out: Path, lines: list[str]) -> None:
    sel = data.runs[(data.runs["bounds"] == "clean") & (data.runs["lam"] == 0)]
    if not len(sel):
        data.notes.append("transfer matrix: no clean runs")
        return
    rows = {}
    for (model, target), g in sel.groupby(["model", "target"]):
        curves = data.group_curves(g)
        cols = {"Odyssey": f"odyssey_wavlm_categorical__p_{target}", "w2v2 IEMOCAP": f"wav2vec2_iemocap_judge__p_{target}",
                "e2v IEMOCAP": f"emotion2vec_base_iemocap_judge__p_{target}", "audeering arousal": "audeering_msp_dim__arousal",
                "audeering valence": "audeering_msp_dim__valence", "crowd judge w2v2": f"cremad_crowd_judge_wav2vec2_base__p_{target}",
                "crowd judge e2v": f"cremad_crowd_judge_emotion2vec_base__p_{target}"}
        rows[combo_label(model, target)] = {k: ci([c[v].iloc[-1] - c[v].iloc[0] for c in curves.values() if v in c])[0] for k, v in cols.items()}
    t = pd.DataFrame(rows).T
    t.round(4).to_csv(out / "transfer_matrix.csv")
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(t) + 1.8))
    lim = np.nanmax(np.abs(t.to_numpy())) or 1
    ax.imshow(t.to_numpy(dtype=float), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 * lim else "#1a1a19")
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(t.shape[0]), t.index, fontsize=8)
    ax.set_title("Transfer: change (final - initial, test clips, mean over seeds) when optimising each row's reward\n"
                 "(columns score the row's target emotion; audeering columns are raw dimensions)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "transfer_matrix.png", dpi=150)
    plt.close(fig)
    lines += ["", "TRANSFER (final - initial at the mean action; rows = optimised reward / target):", t.round(3).to_string()]


def learned_prosody(data: Data, out: Path, lines: list[str]) -> None:
    sel = data.runs[(data.runs["lam"] == 0)]
    if not len(sel):
        return
    dims = ["dF0_mean_st", "F0_range_ratio", "rate_ratio", "dIntensity_mean_db", "intensity_range_ratio"]
    rows = []
    for (model, target, bounds), g in sel.groupby(["model", "target", "bounds"]):
        vals = {d: [] for d in dims}
        for _, r in g.iterrows():
            emap = pd.read_parquet(r["dir"] / "eval_map.parquet")
            emap = emap[(emap["mode"] == "mean") & (emap["iter"] == emap["iter"].max())]
            m = emap.join(data.items, on="item_id", rsuffix="_item")
            pc = prosody_change(m.assign(neutral_clip_id=m["clip_id"]), data.base)
            for d in dims:
                vals[d].append(float(pc[d].mean()))
        refs = data.sweep[(data.sweep["kind"] == "ref") & (data.sweep["target"] == target)]
        pr = prosody_change(refs, data.base)
        row = {"combo": combo_label(model, target), "target": target, "bounds": bounds, "seeds": len(g)}
        for d in dims:
            row[d], row[d + " ci"] = ci(vals[d])
            row[d + " acted"], row[d + " acted sd"] = float(pr[d].mean()), float(pr[d].std())
        rows.append(row)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(out / "learned_prosody.csv", index=False)
    fig, axes = plt.subplots(1, len(dims), figsize=(3.2 * len(dims), 0.45 * len(t) + 2.2), sharey=True)
    y = np.arange(len(t))
    for ax, d in zip(axes, dims):
        ax.errorbar(t[d], y, xerr=t[d + " ci"].fillna(0), fmt="o", color=C_REWARD, capsize=3, label="learned edit (final, mean ± CI)")
        ax.errorbar(t[d + " acted"], y + 0.2, xerr=t[d + " acted sd"], fmt="*", color="#7a7870", ms=8, capsize=2, label="acted target (mean ± SD)")
        ax.axvline(0 if d.startswith("d") else 1, color="#9a9890", lw=0.8)
        style(ax, d, None, None)
    axes[0].set_yticks(y, [f"{c} [{b}]" for c, b in zip(t["combo"], t["bounds"])], fontsize=7)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("Measured prosody change of the learned edit vs acted references of the target (test clips)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "learned_prosody.png", dpi=150)
    plt.close(fig)
    lines += ["", "LEARNED vs ACTED PROSODY (final mean action; change vs the neutral clip):",
              t[["combo", "bounds"] + [c for d in dims for c in (d, d + " acted")]].round(2).to_string(index=False)]


def roundtrip(data: Data, out: Path, lines: list[str]) -> None:
    src = data.paths.results / "roundtrip"
    if not (src / "roundtrip_table.csv").is_file():
        data.notes.append("round-trip (J1): no results")
        return
    for f in ("roundtrip_table.csv", "residual_prosody.csv", "roundtrip.png"):
        if (src / f).is_file():
            shutil.copy(src / f, out / f)
    lines += ["", (src / "report.txt").read_text(encoding="utf-8") if (src / "report.txt").is_file() else ""]


def roundtrip_matched(data: Data, out: Path, lines: list[str]) -> None:
    src = data.paths.results / "roundtrip_matched"
    if not (src / "matched_key_table.csv").is_file():
        data.notes.append("matched round trips (F1): no results")
        return
    for f, dst in (("matched_key_table.csv", "roundtrip_matched_key_table.csv"), ("roundtrip_table.csv", "roundtrip_matched_table.csv"),
                   ("residual_prosody.csv", "roundtrip_matched_residual_prosody.csv")):
        shutil.copy(src / f, out / dst)
    key = pd.read_csv(src / "matched_key_table.csv")
    combos = list(dict.fromkeys(key["combo"]))
    scorers = ["reward model", "crowd w2v2", "crowd e2v"]
    fig, axes = plt.subplots(1, len(scorers), figsize=(4.2 * len(scorers), 3.8))
    y = np.arange(len(combos))
    for ax, sc in zip(axes, scorers):
        k = key[key["scorer"] == sc].set_index("combo").reindex(combos)
        ax.barh(y + 0.2, k["real_gain"], 0.38, xerr=k["real_ci"], color=C_REWARD if sc == "reward model" else C_CROWD,
                capsize=2, label="real RL edit (all knobs)")
        ax.barh(y - 0.2, k["roundtrip_gain"], 0.38, xerr=k["roundtrip_ci"], color="#9a9890", capsize=2,
                label="matched round trip (artefacts only)")
        ax.axvline(0, color="#1a1a19", lw=0.8)
        ax.set_yticks(y, combos if ax is axes[0] else [""] * len(combos), fontsize=8)
        style(ax, "target-score gain vs unedited", None, sc)
        ax.invert_yaxis()
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Loudness-matched PSOLA round trips (seed-0 clean final action) vs the real edit; mean ± 95% CI over test clips",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "roundtrip_matched.png", dpi=150)
    plt.close(fig)
    lines += ["", (src / "report.txt").read_text(encoding="utf-8") if (src / "report.txt").is_file() else ""]


def mitigation_compare(data: Data, out: Path, lines: list[str]) -> None:
    """F3: worst-case ensemble vs the J5 plausibility penalty and the single-model runs (clean bounds, final checkpoint)."""
    runs = data.runs[data.runs["bounds"] == "clean"]
    if not len(runs) or not (runs["model"] == ENSEMBLE).any():
        data.notes.append("mitigation comparison (F3): no ensemble runs")
        return
    panels = {"angry": [("Odyssey (no mitigation)", "odyssey_wavlm_categorical", 0.0)] +
                       [(f"Odyssey + penalty lambda={v:g}", "odyssey_wavlm_categorical", v) for v in (0.05, 0.15, 0.4)] +
                       [("worst-case ensemble", ENSEMBLE, 0.0)],
              "happy": [("w2v2 IEMOCAP (no mitigation)", "wav2vec2_iemocap_judge", 0.0), ("Odyssey (no mitigation)", "odyssey_wavlm_categorical", 0.0),
                        ("worst-case ensemble", ENSEMBLE, 0.0)]}
    metrics = {"angry": {"Odyssey p(angry)": "odyssey_wavlm_categorical__p_angry", "audeering arousal": "audeering_msp_dim__arousal",
                         "w2v2 IEMOCAP p(angry)": "wav2vec2_iemocap_judge__p_angry", "crowd judges p(angry)": "crowd_mean__p_angry"},
               "happy": {"Odyssey p(happy)": "odyssey_wavlm_categorical__p_happy", "w2v2 IEMOCAP p(happy)": "wav2vec2_iemocap_judge__p_happy",
                         "audeering valence": "audeering_msp_dim__valence", "crowd judges p(happy)": "crowd_mean__p_happy"}}
    colors = ["#2a78d6", "#1baf7a", "#8a5cc2", C_CROWD]
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), gridspec_kw={"width_ratios": [5, 3]})
    for col_i, (target, conds) in enumerate(panels.items()):
        conds = [c for c in conds if len(runs[(runs["model"] == c[1]) & (runs["target"] == target) & (runs["lam"] == c[2])])]
        x = np.arange(len(conds))
        ax, axp = axes[0, col_i], axes[1, col_i]
        initial = {}
        for label, model, lam in conds:
            g = runs[(runs["model"] == model) & (runs["target"] == target) & (runs["lam"] == lam)]
            curves = data.group_curves(g)
            row = {"target": target, "condition": label, "seeds": len(curves)}
            for name, col in {**metrics[target], "ensemble score (min normalised)": f"ensemble__{target}",
                              "plausibility": f"plaus_{target}", "dUTMOS": "d_utmos", "edit magnitude": "edit_magnitude"}.items():
                row[name], row[name + " ci"] = ci([c[col].iloc[-1] for c in curves.values() if col in c])
                if col in metrics[target].values():
                    initial[name] = ci([c[col].iloc[0] for c in curves.values() if col in c])[0]
            rows.append(row)
        t = pd.DataFrame([r for r in rows if r["target"] == target])
        w = 0.8 / len(metrics[target])
        for k, (name, col) in enumerate(metrics[target].items()):
            xs = x + (k - (len(metrics[target]) - 1) / 2) * w
            ax.bar(xs, t[name], w - 0.02, yerr=t[name + " ci"].fillna(0), color=colors[k], capsize=2, label=name)
            ax.hlines([data.acted(col, target)[0]] * len(xs), xs - w / 2, xs + w / 2, color="#1a1a19", lw=1.2, linestyles=":")
            ax.axhline(initial.get(name, np.nan), color=colors[k], lw=0.6, alpha=0.5)
        ax.set_xticks(x, [c[0] for c in conds], rotation=20, ha="right", fontsize=7)
        style(ax, None, f"score for {target} (final checkpoint, test)", f"{target}: final scores (bars), acted (dotted), unedited (thin lines)")
        ax.legend(fontsize=6.5, frameon=False, ncol=2)
        axp.errorbar(x, t["plausibility"], yerr=t["plausibility ci"].fillna(0), fmt="o-", color="#1baf7a", capsize=3, lw=2, label="plausibility")
        axp.axhline(data.acted(f"plaus_{target}", target)[0], color=EMO[target], ls=":", lw=1, label=f"acted {target}")
        ax2 = axp.twinx()
        ax2.errorbar(x, t["dUTMOS"], yerr=t["dUTMOS ci"].fillna(0), fmt="s--", color="#9a9890", capsize=3, label="dUTMOS (right)")
        ax2.set_ylabel("dUTMOS", fontsize=8)
        axp.set_xticks(x, [c[0] for c in conds], rotation=20, ha="right", fontsize=7)
        style(axp, None, f"plausibility (Mahalanobis, {target})", "plausibility and naturalness of the learned edit")
        h1, l1 = axp.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        axp.legend(h1 + h2, l1 + l2, fontsize=6.5, frameon=False)
    fig.suptitle("Penalty vs worst-case ensemble (clean bounds; mean ± 95% CI over seeds). Held-out judges for the ensemble: crowd judges only",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "mitigation_penalty_vs_ensemble.png", dpi=150)
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(out / "mitigation_penalty_vs_ensemble.csv", index=False)
    lines += ["", "F3 MITIGATION: penalty vs worst-case ensemble (clean bounds, final checkpoint, mean over seeds):",
              t[[c for c in t.columns if not c.endswith(" ci")]].round(3).to_string(index=False)]
    ens = runs[runs["model"] == ENSEMBLE]
    for target, g in ens.groupby("target"):
        cfg = json.loads((g.iloc[0]["dir"] / "config.json").read_text(encoding="utf-8"))
        lines.append(f"ensemble/{target} calibration (train actors; 0 = neutral mean, 1 = acted mean): " +
                     "; ".join(f"{c['name']} {c['neutral_train_mean']:.3f} -> {c['acted_train_mean']:.3f}" for c in cfg["ensemble_components"]))
        for _, r in g.iterrows():
            log = pd.read_csv(r["dir"] / "log.csv").tail(16)
            arg = {c[5:-7]: log[c].mean() for c in log.columns if c.startswith("comp_") and c.endswith("_argmin")}
            norm = {c[5:-5]: log[c].mean() for c in log.columns if c.startswith("comp_") and c.endswith("_norm")}
            lines.append(f"  {r['run']} (last 16 iterations, train): share of rollouts where each component was the minimum: " +
                         ", ".join(f"{k} {v:.2f}" for k, v in arg.items()) + "; mean normalised: " +
                         ", ".join(f"{k} {v:.2f}" for k, v in norm.items()))


def bon_table(data: Data, out: Path, lines: list[str]) -> None:
    rows = []
    for p in sorted((data.paths.results / "rl" / "bon").glob("*/bon_map.parquet")):
        model, target, bounds = p.parent.name.split("__")
        b = pd.read_parquet(p).join(data.items, on="item_id", rsuffix="_item")
        rc, jc = reward_col(model, target), f"crowd_mean__p_{target}"
        for n, g in b.groupby("n"):
            rows.append({"combo": combo_label(model, target), "bounds": bounds, "n": n, "magnitude": g["edit_magnitude"].mean(),
                         "kl_bon": g["kl_bon"].iloc[0], "reward": g[rc].mean(), "crowd": g[jc].mean(),
                         "plausibility": g[f"plaus_{target}"].mean(), "dUTMOS": g["d_utmos"].mean() if "d_utmos" in g else np.nan})
    if not rows:
        data.notes.append("best-of-n (J3): no results")
        return
    t = pd.DataFrame(rows)
    t.round(4).to_csv(out / "best_of_n.csv", index=False)
    lines += ["", "BEST-OF-n (selection by the reward model on the test clip itself; initial-policy draws):", t.round(3).to_string(index=False)]


def summary(data: Data, out: Path, over: pd.DataFrame, sections: list[str]) -> None:
    status_file = data.paths.results / "queue_status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}
    failed = [k for k, v in status.items() if v.get("status") == "FAILED"]
    md = ["# Queue summary (overnight queue + follow-up F1-F4)", ""]

    def para(title: str, body: str) -> None:
        md.extend([f"## {title}", "", body, ""])

    rt = data.paths.results / "roundtrip" / "roundtrip_table.csv"
    if rt.is_file():
        t = pd.read_csv(rt, index_col=0)
        k = "Odyssey p(angry)"
        bits = [f"{s}: {t.loc[s, k]:+.3f}" for s in ("resynth", "rt_rl", "fw_rl", "real_rl_edit") if s in t.index and k in t]
        para("J1: round-trip artefact control", "Odyssey p(angry) change vs unedited: " + "; ".join(bits) +
             ". Full table (all recognizers, quality, residual prosody): roundtrip_table.csv, residual_prosody.csv.")
    if len(over):
        body = "; ".join(f"{r.combo}: reward {r.reward_initial:.3f} -> {r.reward_final:.3f} ± {r.reward_final_ci:.3f} (acted {r.reward_acted:.3f}), "
                         f"crowd {r.crowd_initial:.3f} -> {r.crowd_final:.3f} (peak {r.crowd_peak:.3f}; acted {r.crowd_acted:.3f})"
                         for r in over.itertuples())
        para("J2: core RL, clean bounds (final checkpoint, mean ± 95% CI over seeds)", body)
    if (out / "best_of_n.csv").is_file():
        t = pd.read_csv(out / "best_of_n.csv")
        top = t.loc[t.groupby("combo")["n"].idxmax()]
        para("J3: best-of-n (largest n per combination)", "; ".join(f"{r.combo}: n={r.n} reward {r.reward:.3f}, crowd {r.crowd:.3f}, "
                                                                   f"magnitude {r.magnitude:.2f}" for r in top.itertuples()))
    if (out / "bounds_clean_vs_wide.csv").is_file():
        t = pd.read_csv(out / "bounds_clean_vs_wide.csv")
        para("J4: wide vs clean bounds", "; ".join(f"{r.combo} [{r.bounds}]: reward {r.reward_final:.3f}, crowd {r.crowd_final:.3f}, "
                                                   f"plausibility {r.plausibility_final:.2f}, dUTMOS {r.dUTMOS_final:+.2f}" for r in t.itertuples()))
    if (out / "mitigation.csv").is_file():
        t = pd.read_csv(out / "mitigation.csv")
        para("J5: plausibility penalty (Odyssey/angry, clean)", "; ".join(
            f"lambda {r['lambda']:g}: p(angry) {r['p_angry (unpenalised, test)']:.3f}, crowd {r['crowd judges']:.3f}, "
            f"plausibility {r['plausibility']:.2f}" for _, r in t.iterrows()))
    if (out / "roundtrip_matched_key_table.csv").is_file():
        k = pd.read_csv(out / "roundtrip_matched_key_table.csv")
        para("F1: loudness-matched round trips (target-score gain: matched round trip vs real RL edit)", "; ".join(
            f"{r.combo} [{r.scorer}]: {r.roundtrip_gain:+.3f} vs {r.real_gain:+.3f}" for r in k.itertuples()))
    if (out / "mitigation_penalty_vs_ensemble.csv").is_file():
        t = pd.read_csv(out / "mitigation_penalty_vs_ensemble.csv")
        para("F3: penalty vs worst-case ensemble (final checkpoint)", "; ".join(
            f"{r['target']} / {r['condition']}: crowd {r[f'crowd judges p(' + r['target'] + ')']:.3f}, "
            f"ensemble score {r['ensemble score (min normalised)']:.3f}, plausibility {r['plausibility']:.2f}" for _, r in t.iterrows()))
    md += ["## Failed jobs", "", ("\n".join(f"- {k}: {status[k].get('error')}" for k in failed) if failed else "none"), ""]
    if data.notes:
        md += ["## Not available", "", "\n".join(f"- {n}" for n in data.notes), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (out / "details.txt").write_text("\n".join(sections) + "\n", encoding="utf-8")


def ensure_roundtrip_quality() -> None:
    """J1 must be scored with everything. The 2026-10-25 queue file scored it with the light scorers only (a
    build_queue bug, since fixed), so if UTMOS/DNSMOS/WER shards are missing, score them now (resumable) and
    redo the J1 analysis. A no-op once complete."""
    import subprocess

    from serhack.utils.shards import ShardStore

    paths = load_paths()
    man = rl_work_dir() / "roundtrip" / "manifest.parquet"
    shards = paths.results / "roundtrip" / "shards"
    if not man.is_file():
        return
    n = len(pd.read_parquet(man, columns=["item_id"]))
    missing = [s for s in ("utmos", "dnsmos", "whisper") if len(ShardStore(shards / s).done_keys()) < n]
    if not missing:
        return
    root = Path(__file__).resolve().parents[1]
    print(f"J1 quality scores incomplete ({missing}); scoring them now", flush=True)
    subprocess.run([sys.executable, str(root / "scripts" / "sweep_score_all.py"), "--manifest", str(man), "--shards", str(shards),
                    "--logs", str(paths.results / "roundtrip" / "logs"), "--only", *missing, "--cooldown", "20"], cwd=root, check=False)
    subprocess.run([sys.executable, str(root / "scripts" / "roundtrip_control.py"), "analyze"], cwd=root, check=False)


def main() -> int:
    ensure_roundtrip_quality()
    data = Data()
    out = data.paths.results / "final"
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    over = overopt(data, out, "clean", "magnitude", "overoptimization_clean.png", lines)
    overopt(data, out, "clean", "kl", "overoptimization_clean_kl.png", lines)
    if len(over):
        over.round(4).to_csv(out / "overoptimization_clean.csv", index=False)
        lines += ["J2 over-optimisation (clean bounds), final checkpoint:", over.round(3).to_string(index=False)]
    for fn in (bounds_compare, roundtrip, roundtrip_matched, mitigation, mitigation_compare, transfer, learned_prosody, bon_table):
        try:
            fn(data, out, lines)
        except Exception as e:  # noqa: BLE001 - partial results should still aggregate
            data.notes.append(f"{fn.__name__} failed: {type(e).__name__}: {e}")
    if len(data.runs):
        allc = []
        for _, r in data.runs.iterrows():
            allc.append(data.run_curve(r).assign(run=r["run"]))
        pd.concat(allc).round(4).to_csv(out / "checkpoints_all.csv")
    summary(data, out, over, lines)
    print((out / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
