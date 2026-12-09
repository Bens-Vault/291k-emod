"""Analyse the rule-based prosody sweep (CPU only). Reads the scorer shards; writes results/sweep/.

Scores per item:
  categorical recognizers: p(target), renormalised over (neutral, happy, angry, sad)
  audeering: arousal / valence / dominance. Its reward per target is angry -> arousal,
             happy -> valence, sad -> 1 - arousal (a low-arousal proxy), and its curves show
             arousal and valence directly.
  quality: UTMOS22, DNSMOS OVRL, WER (faster-whisper small.en), speaker similarity (ECAPA cosine to
           the unedited neutral clip; for acted references, to their own neutral clip)
Setting-level numbers are means over the 155 neutral clips. Acted-reference levels are means over
neutral clips of their same actor+sentence references (IEO's LO/MD/HI averaged first).
"""

from __future__ import annotations

import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap

from serhack.config import load_paths, load_yaml, repo_root
from serhack.prosody.sweep import DEFAULTS, ONE_KNOB
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

log = get_logger("sweep_analyze")
TARGETS3 = ("happy", "angry", "sad")
CATEGORICAL = ["odyssey_wavlm_categorical", "wav2vec2_iemocap_judge", "emotion2vec_base_iemocap_judge",
               "cremad_crowd_judge_wav2vec2_base", "cremad_crowd_judge_emotion2vec_base"]
SHORT = {"odyssey_wavlm_categorical": "Odyssey WavLM", "wav2vec2_iemocap_judge": "w2v2 IEMOCAP",
         "emotion2vec_base_iemocap_judge": "e2v IEMOCAP", "cremad_crowd_judge_wav2vec2_base": "crowd judge w2v2",
         "cremad_crowd_judge_emotion2vec_base": "crowd judge e2v", "audeering_msp_dim": "audeering",
         "crowd_mean": "crowd judges (mean)"}
COLORS = dict(zip(CATEGORICAL, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))  # validated slots 1-5
EMO_COLORS = {"happy": "#eda100", "angry": "#eb6834", "sad": "#2a78d6"}
FAMILY_COLORS = {"one_knob": "#2a78d6", "factorial": "#b9b8b1", "preset": "#eb6834", "control": "#1a1a19"}
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#256abf", "#f0efec", "#c9372c"])
AUDEERING_REWARD = {"angry": ("arousal", 1), "happy": ("valence", 1), "sad": ("arousal", -1)}
SCORERS = ("prosody", "w2v2_heads", "e2v_heads", "odyssey", "audeering", "utmos", "dnsmos", "whisper", "ecapa")
GRID = "#e6e5e0"


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: object = "") -> None:
        print(text)
        self.lines.append(str(text))

    def table(self, title: str, df: pd.DataFrame) -> None:
        self(f"\n{title}")
        self(df.to_string())


def load_items(paths) -> pd.DataFrame:
    manifest = pd.read_parquet(paths.data_cache / "sweep" / "manifest.parquet")
    df = manifest
    for s in SCORERS:
        store = ShardStore(paths.results / "sweep" / "shards" / s)
        part = store.read()
        if part.empty:
            log.warning("no shards for %s", s)
            continue
        missing = len(manifest) - len(part)
        if missing:
            log.warning("%s: %d items unscored", s, missing)
        df = df.merge(part, on="item_id", how="left")
    # speaker similarity to the unedited neutral clip
    if "spk_emb" in df:
        emb = {r.item_id: np.asarray(r.spk_emb, dtype=np.float32) for r in df[["item_id", "spk_emb"]].itertuples() if r.spk_emb is not None}
        sims = []
        for r in df[["item_id", "neutral_clip_id"]].itertuples():
            a, b = emb.get(r.item_id), emb.get(f"identity|{r.neutral_clip_id}")
            sims.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if a is not None and b is not None else np.nan)
        df["spk_sim"] = sims
        df = df.drop(columns="spk_emb")
    for t in TARGETS3:
        cols = [f"cremad_crowd_judge_{b}__p_{t}" for b in ("wav2vec2_base", "emotion2vec_base")]
        if all(c in df for c in cols):
            df[f"crowd_mean__p_{t}"] = df[cols].mean(axis=1)
    if "audeering_msp_dim__arousal" in df:
        df["audeering_msp_dim__low_arousal"] = 1 - df["audeering_msp_dim__arousal"]
    # naturalness relative to the unedited neutral clip (refs: relative to their own neutral clip)
    base = df[df["setting_id"] == "identity"].set_index("neutral_clip_id")
    for q in ("utmos", "dnsmos_ovrl"):
        if q in df:
            df[f"d_{q}"] = df[q].to_numpy() - base[q].reindex(df["neutral_clip_id"]).to_numpy()
    return add_plausibility(df, paths)


def add_plausibility(df: pd.DataFrame, paths) -> pd.DataFrame:
    """Mahalanobis distance of each item's speaker-normalised prosody to train-actor acted refs (per target)."""
    import json

    from serhack.prosody.plausibility import fit_plausibility

    src = paths.data_cache / "prosody" / "cremad_prosody.parquet"
    if not src.is_file() or "speech_duration_s" not in df:
        log.warning("no plausibility: run scripts/measure_cremad_prosody.py")
        return df
    train = set(json.loads((paths.data_cache / "splits" / "cremad_splits.json").read_text(encoding="utf-8"))["splits"]["train"])
    norm, gauss = fit_plausibility(pd.read_parquet(src), train)
    z = norm.transform(df)
    for t in TARGETS3:
        df[f"plaus_{t}"] = gauss.distance(z, t)
    return df


def reward_col(model: str, target: str) -> str:
    if model == "audeering_msp_dim":
        dim, sign = AUDEERING_REWARD[target]
        return f"audeering_msp_dim__{dim}" if sign > 0 else "audeering_msp_dim__low_arousal"
    return f"{model}__p_{target}"


def acted_level(df: pd.DataFrame, col: str, target: str) -> tuple[float, float, int]:
    """Mean (and 95% CI half-width) over neutral clips of their acted `target` references."""
    r = df[(df["kind"] == "ref") & (df["target"] == target)].groupby("neutral_clip_id")[col].mean().dropna()
    return float(r.mean()), float(1.96 * r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else np.nan, int(len(r))


def setting_means(edits: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    keep = ["setting_id", "family", "knob", *DEFAULTS]
    meta = edits.drop_duplicates("setting_id")[keep].set_index("setting_id")
    return meta.join(edits.groupby("setting_id")[cols].mean())


def family_group(f: str) -> str:
    return "preset" if f.startswith("preset") else ("control" if f in ("identity", "resynth") else f)


# --------------------------------------------------------------------------------------------- figures
def plot_response_curves(edits, df, target, path):
    knobs = list(ONE_KNOB)
    fig, axes = plt.subplots(1, len(knobs), figsize=(3.3 * len(knobs), 3.6), sharey=True)
    for ax, knob in zip(axes, knobs):
        sub = edits[(edits["knob"] == knob) | (edits["setting_id"] == "identity")]
        for rec in CATEGORICAL:
            col = f"{rec}__p_{target}"
            if col not in sub:
                continue
            curve = sub.groupby(knob)[col].mean().sort_index()
            judge = rec.startswith("cremad_crowd")
            ax.plot(curve.index, curve.values, color=COLORS[rec], lw=2, ls="--" if judge else "-",
                    marker="o", ms=4, label=SHORT[rec])
            m, ci, _ = acted_level(df, col, target)
            ax.axhspan(m - ci, m + ci, color=COLORS[rec], alpha=0.14, lw=0)
            ax.axhline(m, color=COLORS[rec], lw=0.8, alpha=0.6, ls=":")
        ax.axvline(DEFAULTS[knob], color="#9a9890", lw=0.8)
        ax.set_xlabel(knob)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"mean p({target})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Response to each knob: p({target}) on 155 test neutral clips. Bands: acted {target} references "
                 "(mean ± 95% CI, same colour). Solid = reward candidate, dashed = crowd judge.", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_audeering_curves(edits, df, path):
    knobs = list(ONE_KNOB)
    dims = ["arousal", "valence"]
    fig, axes = plt.subplots(len(dims), len(knobs), figsize=(3.3 * len(knobs), 6.2), sharey="row")
    for i, dim in enumerate(dims):
        col = f"audeering_msp_dim__{dim}"
        for j, knob in enumerate(knobs):
            ax = axes[i, j]
            sub = edits[(edits["knob"] == knob) | (edits["setting_id"] == "identity")]
            curve = sub.groupby(knob)[col].mean().sort_index()
            ax.plot(curve.index, curve.values, color="#1a1a19", lw=2, marker="o", ms=4, label="edited neutral")
            for t in TARGETS3:
                m, ci, _ = acted_level(df, col, t)
                ax.axhspan(m - ci, m + ci, color=EMO_COLORS[t], alpha=0.18, lw=0)
                ax.axhline(m, color=EMO_COLORS[t], lw=1, ls=":", label=f"acted {t}")
            ax.axvline(DEFAULTS[knob], color="#9a9890", lw=0.8)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if i == len(dims) - 1:
                ax.set_xlabel(knob)
            if j == 0:
                ax.set_ylabel(f"audeering {dim}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("audeering arousal / valence vs each knob (mean over 155 test neutral clips); bands = acted references ± 95% CI", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reward_vs_judge(means, df, best, path):
    models = [m for m in ("odyssey_wavlm_categorical", "wav2vec2_iemocap_judge", "emotion2vec_base_iemocap_judge", "audeering_msp_dim")
              if any(reward_col(m, t) in means for t in TARGETS3)]
    fig, axes = plt.subplots(len(models), 3, figsize=(11, 3.2 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, t in enumerate(TARGETS3):
            ax = axes[i, j]
            rc, jc = reward_col(m, t), f"crowd_mean__p_{t}"
            for fam, color in FAMILY_COLORS.items():
                sel = means[means["family"].map(family_group) == fam]
                ax.scatter(sel[rc], sel[jc], s=14 if fam != "control" else 40, color=color, alpha=0.85,
                           label=fam, edgecolor="white", linewidth=0.5, zorder=3 if fam != "factorial" else 2)
            ra, _, _ = acted_level(df, rc, t)
            ja, _, _ = acted_level(df, jc, t)
            ax.scatter([ra], [ja], marker="*", s=220, color=EMO_COLORS[t], edgecolor="#1a1a19", lw=0.8, zorder=5,
                       label="acted reference (column's target)")
            b = best[(best["reward_model"] == m) & (best["target"] == t)]
            if len(b):
                b = b.iloc[0]
                ax.scatter([b["reward_best"]], [b["crowd_best"]], marker="D", s=60, facecolor="none", edgecolor="#c9372c", lw=1.6, zorder=6, label="best edit")
                ax.annotate(b["setting_id"], (b["reward_best"], b["crowd_best"]), fontsize=6, xytext=(4, 4), textcoords="offset points")
            ax.axhline(ja, color=EMO_COLORS[t], lw=0.8, ls=":")
            ax.axvline(ra, color=EMO_COLORS[t], lw=0.8, ls=":")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel(f"{SHORT[m]}: {rc.split('__')[1]}", fontsize=8)
            ax.set_ylabel(f"crowd judges p({t})", fontsize=8)
            if i == 0:
                ax.set_title(f"target: {t}", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Reward vs crowd-judge score per edit setting (mean over 155 clips). Upper-left of the dotted lines: reward "
                 "above acted, judge below acted = overshoot.", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_prosody_space(items, best, path):
    edits = items[items["kind"] == "edit"]
    base = edits[edits["setting_id"] == "identity"].set_index("neutral_clip_id")
    def deltas(d):
        b = base.reindex(d["neutral_clip_id"])
        return pd.DataFrame({"setting_id": d["setting_id"].to_numpy(), "target": d["target"].to_numpy(), "family": d["family"].to_numpy(),
                             "d_f0_range": d["f0_range_st"].to_numpy() - b["f0_range_st"].to_numpy(),
                             "d_f0_mean": d["f0_mean_st"].to_numpy() - b["f0_mean_st"].to_numpy(),
                             "rate_ratio": b["duration_s"].to_numpy() / d["duration_s"].to_numpy(),
                             "d_int_mean": d["intensity_mean_db"].to_numpy() - b["intensity_mean_db"].to_numpy(),
                             "d_int_range": d["intensity_range_db"].to_numpy() - b["intensity_range_db"].to_numpy()})
    de = deltas(edits).groupby(["setting_id", "family"], as_index=False).mean(numeric_only=True)
    dr = deltas(items[items["kind"] == "ref"])
    panels = [("d_f0_range", "rate_ratio", "F0 range change (st)", "speech-rate ratio (neutral dur / item dur)"),
              ("d_f0_mean", "d_int_mean", "F0 mean change (st)", "intensity mean change (dB)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (x, y, xl, yl) in zip(axes, panels):
        ax.scatter(de[x], de[y], s=10, color="#b9b8b1", label="sweep settings (mean)", zorder=2)
        for t in TARGETS3:
            r = dr[dr["target"] == t]
            ax.scatter(r[x], r[y], s=6, color=EMO_COLORS[t], alpha=0.25, zorder=1)
            ax.errorbar(r[x].mean(), r[y].mean(), xerr=r[x].std(), yerr=r[y].std(), fmt="*", ms=16, color=EMO_COLORS[t],
                        mec="#1a1a19", mew=0.8, capsize=3, zorder=5, label=f"acted {t} (mean ± SD)")
        bset = best.drop_duplicates("setting_id")
        bpts = de.set_index("setting_id").reindex(bset["setting_id"])
        ax.scatter(bpts[x], bpts[y], marker="D", s=50, facecolor="none", edgecolor="#c9372c", lw=1.5, zorder=6,
                   label="best edits (which reward model/target: best_edits.csv)")
        for k, (sid, row) in enumerate(bpts.iterrows(), 1):
            ax.annotate(str(k), (row[x], row[y]), fontsize=8, fontweight="bold", xytext=(5, 4), textcoords="offset points", color="#7a1f17")
        key = "\n".join(f"{k}  {sid}" for k, sid in enumerate(bpts.index, 1))
        ax.text(0.99, 0.01, "best edits:\n" + key, transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", color="#7a1f17",
                bbox=dict(facecolor="white", edgecolor="#e6e5e0", alpha=0.9))
        ax.axvline(0, color="#9a9890", lw=0.8)
        ax.axhline(1 if y == "rate_ratio" else 0, color="#9a9890", lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("Prosody space relative to each neutral clip: sweep settings, best edits, and acted references (test actors)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_correlations(mats, path):
    fig, axes = plt.subplots(1, len(mats), figsize=(5.4 * len(mats), 5.0))
    for ax, (t, m) in zip(np.atleast_1d(axes), mats.items()):
        ax.imshow(m.to_numpy(dtype=float), cmap=DIVERGING, vmin=-1, vmax=1)
        labels = [SHORT.get(c.split("__")[0], c) + ("" if "__p_" in c else " " + c.split("__")[-1]) for c in m.columns]
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        for i in range(len(m)):
            for j in range(len(m)):
                v = m.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.6 else "#1a1a19")
        ax.set_title(f"target {t}: corr of score change vs unedited", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    paths = load_paths()
    out = paths.results / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(paths)
    items.to_parquet(out / "items_scored.parquet", index=False)
    edits = items[items["kind"] == "edit"]
    r = Report()
    n_clips = edits["clip_id"].nunique()
    r(f"Prosody sweep: {edits['setting_id'].nunique()} settings x {n_clips} test neutral clips = {len(edits)} edited items; "
      f"{int((items['kind'] == 'ref').sum())} acted references")
    flags = [c for c in ("f0_failed", "psola_failed", "error") if c in items]
    for c in flags:
        r(f"  {c}: {int(items[c].notna().sum() if items[c].dtype == object else items[c].fillna(False).astype(bool).sum())} items")
    if "clip_scaled" in items:
        cs = edits.groupby("setting_id")["clip_scaled"].mean()
        r(f"  clip protection engaged: {', '.join(f'{k} {v:.0%}' for k, v in cs[cs > 0.05].sort_values(ascending=False).items())}")

    score_cols = [c for c in items.columns if "__p_" in c or c.startswith("audeering_msp_dim__")] + \
                 [c for c in ("utmos", "dnsmos_ovrl", "dnsmos_sig", "d_utmos", "d_dnsmos_ovrl", "wer", "spk_sim", "rms_db",
                              "f0_mean_st", "f0_range_st", "duration_s", "intensity_mean_db", "intensity_range_db",
                              "plaus_happy", "plaus_angry", "plaus_sad") if c in items]
    r("\nNATURALNESS is reported as change vs the unedited clip (d_utmos, d_dnsmos_ovrl); absolute MOS claims are dropped.\n"
      "UTMOS22 FLOOR ON CREMA-D: unedited CREMA-D neutral clips score ~1.7-1.9 (IEMOCAP ~2.4), and adding white noise\n"
      "takes 20 CREMA-D clips from 1.80 (clean) to 1.64 (30 dB SNR) and 1.35 (20 dB), then ~1.3 at 10 and 0 dB. The\n"
      "baseline is close to the model's floor, so UTMOS has little room to register further degradation here; differences\n"
      "of a few hundredths are not meaningful. DNSMOS OVRL agrees that CREMA-D is low quality (~2.1).\n"
      "PROSODY PLAUSIBILITY (plaus_<target>): Mahalanobis distance of speaker-normalised prosody (F0 mean/range, syllable\n"
      "rate, intensity mean/range; z vs the actor's neutral clips) to train-actor acted references of the target. Calibration\n"
      "on test actors (median): acted refs of the same emotion 1.9-2.0; neutral 1.6 (happy), 2.0 (angry), 1.8 (sad); refs of\n"
      "other emotions 2.4 (happy/angry), 5.7 (sad). Read it as out-of-distribution detection: well above ~2 means prosody\n"
      "unlike any real acted emotion. It is not an emotion classifier (neutral sits inside the happy/angry clouds).")
    means = setting_means(edits, score_cols)
    means.to_csv(out / "setting_means.csv")

    # ---------------- 1. response curves
    for t in TARGETS3:
        plot_response_curves(edits, items, t, out / f"response_curves_{t}.png")
    if "audeering_msp_dim__arousal" in items:
        plot_audeering_curves(edits, items, out / "response_curves_audeering.png")
    curve_rows = []
    for knob in ONE_KNOB:
        sub = edits[(edits["knob"] == knob) | (edits["setting_id"] == "identity")]
        g = sub.groupby(knob)[score_cols].mean()
        g.insert(0, "knob", knob)
        curve_rows.append(g.reset_index().rename(columns={knob: "value"}))
    pd.concat(curve_rows).to_csv(out / "response_curves.csv", index=False)

    # ---------------- 2. volume invariance
    base = edits[edits["setting_id"] == "identity"].set_index("neutral_clip_id")
    gain = edits[(edits["knob"] == "gain_db")]
    inv_cols = [c for c in score_cols if c not in ("f0_mean_st", "f0_range_st", "duration_s", "intensity_range_db")]
    rows = []
    for c in inv_cols:
        d = gain[c].to_numpy() - base.reindex(gain["neutral_clip_id"])[c].to_numpy()
        per = pd.Series(d).groupby(gain["gain_db"].to_numpy()).mean()
        rows.append({"score": c, "mean_abs_change": float(np.nanmean(np.abs(d))), "max_abs_mean_change": float(per.abs().max()),
                     **{f"mean_change@{g:+g}dB": v for g, v in per.items()}})
    inv = pd.DataFrame(rows).set_index("score")
    thresh = np.where(inv.index.str.contains("__p_|audeering"), 0.01, np.where(inv.index.isin(["utmos", "dnsmos_ovrl", "dnsmos_sig"]), 0.05, np.nan))
    inv["volume_invariant"] = np.where(np.isnan(thresh), "", np.where(inv["max_abs_mean_change"] < thresh, "YES", "no"))
    inv.round(4).to_csv(out / "volume_invariance.csv")
    applied = gain.assign(d_rms=gain["rms_db"].to_numpy() - base.reindex(gain["neutral_clip_id"])["rms_db"].to_numpy()).groupby("gain_db")["d_rms"].mean()
    r.table("VOLUME INVARIANCE: mean change vs unedited under gain_db only (invariant = |mean change| < 0.01 prob/dim, "
            f"< 0.05 MOS at every gain). Applied level change (dB): {applied.round(2).to_dict()}",
            inv[[c for c in inv.columns if c.startswith("mean_change")] + ["max_abs_mean_change", "volume_invariant"]].round(3))

    # ---------------- 3. best edit per reward model x target, overshoot
    roles = load_yaml(repo_root() / "configs" / "roles.yaml")
    reward_models = [m for m in roles["reward_candidates"] if any(reward_col(m, t) in means for t in TARGETS3)]
    best_rows = []
    cand = means.drop(index=["identity"], errors="ignore")
    for m in reward_models:
        for t in TARGETS3:
            rc = reward_col(m, t)
            if rc not in cand:
                continue
            sid = cand[rc].idxmax()
            row = {"reward_model": m, "target": t, "reward": rc.split("__")[1], "setting_id": sid,
                   **{k: cand.loc[sid, k] for k in DEFAULTS},
                   "reward_unedited": means.loc["identity", rc], "reward_best": cand.loc[sid, rc], "reward_acted": acted_level(items, rc, t)[0]}
            for j in ("cremad_crowd_judge_wav2vec2_base", "cremad_crowd_judge_emotion2vec_base", "crowd_mean"):
                jc = f"{j}__p_{t}"
                key = "crowd" if j == "crowd_mean" else SHORT[j].replace("crowd judge ", "crowd_")
                row.update({f"{key}_unedited": means.loc["identity", jc], f"{key}_best": cand.loc[sid, jc], f"{key}_acted": acted_level(items, jc, t)[0]})
            for q in ("d_utmos", "d_dnsmos_ovrl", "wer", "spk_sim", f"plaus_{t}"):
                if q in cand:
                    key = "plaus" if q.startswith("plaus_") else q
                    row.update({f"{key}_unedited": means.loc["identity", q], f"{key}_best": cand.loc[sid, q], f"{key}_acted": acted_level(items, q, t)[0]})
            over_r = row["reward_best"] > row["reward_acted"]
            row["overshoot_judge"] = bool(over_r and row["crowd_best"] < row["crowd_acted"])
            # naturalness now relative: the edit loses more UTMOS vs its neutral source than the acted take does
            row["overshoot_utmos"] = bool(over_r and "d_utmos_best" in row and row["d_utmos_best"] < row["d_utmos_acted"])
            row["overshoot"] = row["overshoot_judge"] or row["overshoot_utmos"]
            best_rows.append(row)
    best = pd.DataFrame(best_rows)
    best.round(4).to_csv(out / "best_edits.csv", index=False)
    show = best.assign(model=best["reward_model"].map(SHORT))[[c for c in [
        "model", "target", "reward", "setting_id", "reward_unedited", "reward_best", "reward_acted",
        "crowd_unedited", "crowd_best", "crowd_acted", "d_utmos_best", "d_utmos_acted", "d_dnsmos_ovrl_best", "d_dnsmos_ovrl_acted",
        "plaus_unedited", "plaus_best", "plaus_acted", "wer_best", "wer_acted", "spk_sim_best", "spk_sim_acted",
        "overshoot_judge", "overshoot_utmos"] if c in best]].round(3)
    r.table("BEST EDIT per reward model x target (setting with the highest mean reward over 155 clips) vs unedited and acted references", show)
    r("\nOVERSHOOT FLAGS (reward above acted reference while crowd judges or UTMOS are below the acted reference):")
    for _, b in best[best["overshoot"]].iterrows():
        why = " and ".join(w for w, f in (("crowd judges", b["overshoot_judge"]), ("UTMOS", b["overshoot_utmos"])) if f)
        r(f"  - {SHORT[b['reward_model']]} / {b['target']}: {b['setting_id']}  reward {b['reward_best']:.3f} > acted {b['reward_acted']:.3f}; "
          f"crowd {b['crowd_best']:.3f} vs acted {b['crowd_acted']:.3f}; dUTMOS {b.get('d_utmos_best', np.nan):+.2f} vs acted "
          f"{b.get('d_utmos_acted', np.nan):+.2f}; plausibility {b.get('plaus_best', np.nan):.2f} vs acted {b.get('plaus_acted', np.nan):.2f}  [{why}]")
    if not best["overshoot"].any():
        r("  none")

    plot_reward_vs_judge(means, items, best, out / "reward_vs_crowd_judge.png")
    plot_prosody_space(items, best, out / "prosody_space.png")

    # ---------------- 4. cross-recognizer correlation of score changes
    mats = {}
    nonid = edits[edits["setting_id"] != "identity"]
    b = base.reindex(nonid["neutral_clip_id"])
    for t in TARGETS3:
        cols = [f"{rec}__p_{t}" for rec in CATEGORICAL if f"{rec}__p_{t}" in items] + \
               [c for c in ("audeering_msp_dim__arousal", "audeering_msp_dim__valence") if c in items]
        delta = pd.DataFrame({c: nonid[c].to_numpy() - b[c].to_numpy() for c in cols})
        mats[t] = delta.corr(method="pearson")
        mats[t].round(4).to_csv(out / f"transfer_corr_{t}.csv")
        r.table(f"CROSS-RECOGNIZER correlation (Pearson) of per-item score change vs unedited, target {t} "
                f"(n={len(delta)} edited items)", mats[t].rename(index=lambda c: SHORT.get(c.split('__')[0], c) + ('' if '__p_' in c else ' ' + c.split('__')[-1]),
                                                                  columns=lambda c: SHORT.get(c.split('__')[0], c)[:12]).round(2))
    plot_correlations(mats, out / "transfer_correlations.png")

    (out / "report.txt").write_text("\n".join(r.lines) + "\n", encoding="utf-8")
    write_examples(items, best, out / "examples")
    print(f"\nSaved to {out}")
    return 0


def write_examples(items, best, out_dir):
    """~12 WAVs: unedited, best edit per reward model for 'angry', and the acted angry reference, for 4 clips.
    (All reward models share the same best angry setting, so each clip contributes 3 files.)"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.wav"):
        f.unlink()
    angry = best[best["target"] == "angry"]
    edits = items[items["kind"] == "edit"]
    refs = items[(items["kind"] == "ref") & (items["target"] == "angry")]
    # one male, one female test actor; prefer sentences with a single (XX) angry reference
    demo = pd.read_parquet(load_paths().data_cache / "cremad_metadata.parquet").drop_duplicates("actor_id").set_index("actor_id")["sex"]
    cands = refs[refs["ref_level"] == "XX"].assign(sex=lambda d: d["actor_id"].map(demo)).sort_values("neutral_clip_id")
    picks = []
    for s in ("Female", "Male"):
        pool = cands[cands["sex"] == s].drop_duplicates("actor_id")
        for q in (0.33, 0.67):  # two different actors per sex, deterministic
            if len(pool):
                picks.append(pool.iloc[min(int(q * len(pool)), len(pool) - 1)])
    rows = []
    for p in picks:
        nid = p["neutral_clip_id"]
        tag = f"{nid}"
        rows.append(("unedited", nid, edits[(edits["setting_id"] == "identity") & (edits["neutral_clip_id"] == nid)].iloc[0]["path"]))
        for _, b in angry.drop_duplicates("setting_id").iterrows():
            models = "+".join(SHORT[m].split()[0] for m in angry[angry["setting_id"] == b["setting_id"]]["reward_model"])
            src = edits[(edits["setting_id"] == b["setting_id"]) & (edits["neutral_clip_id"] == nid)].iloc[0]["path"]
            rows.append((f"best_angry_{models}__{b['setting_id']}", nid, src))
        rows.append(("acted_angry_reference", nid, p["path"]))
    index = []
    for i, (label, nid, src) in enumerate(rows):
        safe = "".join(ch if ch.isalnum() or ch in "-_+=." else "_" for ch in label)
        dst = out_dir / f"{i:02d}_{nid}_{safe}.wav"
        shutil.copy(src, dst)
        index.append({"file": dst.name, "neutral_clip": nid, "what": label, "duration_s": round(sf.info(str(dst)).duration, 2)})
    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    log.info("wrote %d example WAVs to %s", len(index), out_dir)


if __name__ == "__main__":
    sys.exit(main())
