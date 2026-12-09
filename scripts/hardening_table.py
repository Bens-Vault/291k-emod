"""B3 clean-accuracy table for the Part B heads -> results/final/v3/hardening_clean_accuracy.{md,csv} (+ _seeds.csv,
_validity.csv, _reproduction.csv).

Inputs: results/hardening/judges/<head>/{runs.csv, s5_predictions.parquet} (scripts/hardening.py train), the CREMA-D
test-actor scores results/hardening/cremad/shards/{hard_wavlm,hard_w2v2} (sweep_score.py on
data_cache/hardening/cremad_test_manifest.parquet) and, for the reference row, the existing wav2vec2_iemocap_judge
(results/judges/wav2vec2_iemocap_judge/test_predictions.parquet, results/sanity/scores/wav2vec2_iemocap_judge_cremad.parquet).

IEMOCAP Session 5: dialogue-clustered bootstrap (dialogue = utterance id without its last "_<turn>" part), 10,000 draws.
CREMA-D: the validity definitions and thresholds of scripts/reanalysis_v2.validity(): neutral->acted gap (each test
neutral clip vs the mean of its actor's acted clips of the same sentence and emotion; actor-clustered bootstrap over the
155 neutral clips, seed 0), AUROC acted vs neutral and recall/UA vs the intended labels (actor-clustered bootstrap over
the 698 clips, seed 2), status valid/weak/invalid. Hardened-minus-baseline differences use the same draws (paired).
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reanalysis_v2 import AUC_INVALID, AUC_VALID, GAP_MIN, GAP_VALID, class_metrics, fmt, md_table, status_of  # noqa: E402

from serhack.config import load_paths  # noqa: E402
from serhack.hardening import dialogue  # noqa: E402
from serhack.stats import ClusterBootstrap, Dist  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402

T4 = ("neutral", "happy", "angry", "sad")
CODE = {"NEU": "neutral", "HAP": "happy", "ANG": "angry", "SAD": "sad"}
REF = "wav2vec2_iemocap_judge"
PAIRS = [("wavlm", "WavLM (Odyssey encoder)", "wavlm_iemocap_baseline", "wavlm_iemocap_hardened"),
         ("w2v2", "wav2vec2-base", "w2v2_iemocap_baseline", "w2v2_iemocap_hardened")]
HEADS = [h for _, _, b, hd in PAIRS for h in (b, hd)]
BACKBONE = {"wavlm_iemocap_baseline": "WavLM", "wavlm_iemocap_hardened": "WavLM", "w2v2_iemocap_baseline": "wav2vec2-base",
            "w2v2_iemocap_hardened": "wav2vec2-base", REF: "wav2vec2-base"}


def mean_sd(v) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def s5_section(paths, n_boot: int):
    jd = paths.results / "hardening" / "judges"
    runs = pd.concat([pd.read_csv(jd / h / "runs.csv") for h in HEADS], ignore_index=True)
    preds = {h: pd.read_parquet(jd / h / "s5_predictions.parquet") for h in HEADS}
    ref = pd.read_parquet(paths.results / "judges" / REF / "test_predictions.parquet")
    utts = sorted(ref["utt_id"])
    bs = ClusterBootstrap([dialogue(u) for u in utts], n_boot, seed=0)
    truth = ref.set_index("utt_id").loc[utts, "true"].to_numpy()

    def metrics(pred):
        cm = class_metrics(bs, pred, truth)
        cm["WA"] = bs.ratio((pred == truth).astype(float), np.ones(len(truth)))
        return cm

    sel, rows, dists = {}, [], {}
    for h in HEADS:
        r = runs[runs["head"] == h]
        seed = int(r.loc[r["selected"].astype(bool), "seed"].iloc[0])
        p = preds[h][preds[h]["seed"] == seed].set_index("utt_id").loc[utts]
        assert (p["true"].to_numpy() == truth).all()
        sel[h] = seed
        dists[h] = metrics(p["pred"].to_numpy())
    dists[REF] = metrics(ref.set_index("utt_id").loc[utts, "pred"].to_numpy())
    for h in [*HEADS, REF]:
        d = dists[h]
        row = {"head": h, "backbone": BACKBONE[h], "selected_seed": sel.get(h, 0), "S5_UA": fmt(d["UA"]), "S5_WA": fmt(d["WA"]),
               **{f"recall_{t}": f"{d[t].point:.3f}" for t in T4}}
        if h in sel:
            r = runs[runs["head"] == h]
            row["S5_UA_3seeds"], row["S5_WA_3seeds"] = mean_sd(r["s5_ua"]), mean_sd(r["s5_wa"])
            row["dev_clean_UA"], row["dev_aug_UA"] = f"{r.loc[r['selected'].astype(bool), 'dev_clean_ua'].iloc[0]:.3f}", \
                f"{r.loc[r['selected'].astype(bool), 'dev_aug_ua'].iloc[0]:.3f}"
        else:
            row.update(S5_UA_3seeds="(seed 0 only; selected by clean dev UA)", S5_WA_3seeds="", dev_clean_UA="", dev_aug_UA="")
        rows.append(row)
    diffs = []
    for key, label, b, hd in PAIRS:
        d = dists[hd]["UA"] - dists[b]["UA"]
        rb, rh = runs[runs["head"] == b].sort_values("seed"), runs[runs["head"] == hd].sort_values("seed")
        diffs.append({"backbone": label, "UA_hardened_minus_baseline (selected seeds)": fmt(d, signed=True), "p": f"{d.p_value():.3f}",
                      "seed-mean UA difference": f"{rh['s5_ua'].mean() - rb['s5_ua'].mean():+.3f}",
                      "within 0.03 (prediction 1)": "yes" if abs(d.point) <= 0.03 else "no",
                      "diff": d.point, "diff_lo": d.ci()[0], "diff_hi": d.ci()[1]})
    return pd.DataFrame(rows), pd.DataFrame(diffs), runs, sel


def cremad_scores(paths) -> pd.DataFrame:
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    df = meta[(meta["split"] == "test") & meta["is_valid"] & meta["emotion"].isin(CODE)][["clip_id", "actor_id", "sentence", "emotion"]].copy()
    df["intended"] = df["emotion"].map(CODE)
    for s in ("hard_wavlm", "hard_w2v2"):
        part = ShardStore(paths.results / "hardening" / "cremad" / "shards" / s).read()
        df = df.merge(part.rename(columns={"item_id": "clip_id"}), on="clip_id", how="left")
    s = pd.read_parquet(paths.results / "sanity" / "scores" / f"{REF}_cremad.parquet")
    df = df.merge(s[["clip_id", *[f"p_{t}" for t in T4]]].rename(columns={f"p_{t}": f"{REF}__p_{t}" for t in T4}), on="clip_id", how="left")
    df = df.sort_values("clip_id").reset_index(drop=True)
    missing = [c for c in [f"{h}__p_{t}" for h in [*HEADS, REF] for t in T4] if c not in df or df[c].isna().any()]
    if missing:
        raise SystemExit(f"CREMA-D scores missing for {missing[:4]} ... (run sweep_score.py on the CREMA-D test manifest)")
    return df


def validity_section(paths, n_boot: int):
    df = cremad_scores(paths)
    neu = df[df["intended"] == "neutral"].reset_index(drop=True)
    bsA = ClusterBootstrap(neu["actor_id"].to_numpy(), n_boot, seed=0)  # as ctx.bsA in reanalysis_v2 (155 neutral clips)
    bs = ClusterBootstrap(df["actor_id"].to_numpy(), n_boot, seed=2)    # as validity() (all 698 clips)

    def acted(col, t):
        a = df[df["intended"] == t].groupby(["actor_id", "sentence"])[col].mean()
        return a.reindex(pd.MultiIndex.from_frame(neu[["actor_id", "sentence"]])).to_numpy(dtype=float)

    res, rows = {}, []
    for h in [*HEADS, REF]:
        pred = np.array(T4)[df[[f"{h}__p_{t}" for t in T4]].to_numpy().argmax(axis=1)]
        cm = class_metrics(bs, pred, df["intended"].to_numpy())
        for t in ("happy", "angry", "sad"):
            col = f"{h}__p_{t}"
            gap = bsA.mean(acted(col, t) - neu[col].to_numpy(dtype=float))
            auc = bs.auroc(df[col].to_numpy(), (df["intended"] == t).to_numpy(), (df["intended"] == "neutral").to_numpy())
            res[(h, t)] = {"gap": gap, "auc": auc, "recall": cm[t], "UA": cm["UA"], "status": status_of(gap, auc)}
            rows.append({"head": h, "backbone": BACKBONE[h], "emotion": t, "gap_neutral_to_acted": fmt(gap, signed=True),
                         "AUROC_acted_vs_neutral": fmt(auc), "recall_vs_intended": fmt(cm[t]), "UA_vs_intended": fmt(cm["UA"]),
                         "status": status_of(gap, auc), "gap": gap.point, "gap_lo": gap.ci()[0], "gap_hi": gap.ci()[1], "auroc": auc.point})
    comp = []
    for key, label, b, hd in PAIRS:
        for t in ("happy", "angry", "sad"):
            B, Hd = res[(b, t)], res[(hd, t)]
            comp.append({"backbone": label, "emotion": t, "status baseline": B["status"], "status hardened": Hd["status"],
                         "changed": "YES" if B["status"] != Hd["status"] else "no",
                         "gap baseline": fmt(B["gap"], signed=True), "gap hardened": fmt(Hd["gap"], signed=True),
                         "gap diff (H-B)": fmt(Hd["gap"] - B["gap"], signed=True),
                         "AUROC baseline": fmt(B["auc"]), "AUROC hardened": fmt(Hd["auc"]), "AUROC diff (H-B)": fmt(Hd["auc"] - B["auc"], signed=True),
                         "recall baseline": fmt(B["recall"]), "recall hardened": fmt(Hd["recall"]),
                         "recall diff (H-B)": fmt(Hd["recall"] - B["recall"], signed=True)})
    ua = []
    for key, label, b, hd in PAIRS:
        ua.append({"backbone": label, "CREMA-D UA baseline": fmt(res[(b, "happy")]["UA"]), "CREMA-D UA hardened": fmt(res[(hd, "happy")]["UA"]),
                   "diff (H-B)": fmt(res[(hd, "happy")]["UA"] - res[(b, "happy")]["UA"], signed=True)})
    ua.append({"backbone": "reference: wav2vec2_iemocap_judge", "CREMA-D UA baseline": fmt(res[(REF, "happy")]["UA"]),
               "CREMA-D UA hardened": "", "diff (H-B)": ""})
    return pd.DataFrame(rows), pd.DataFrame(comp), pd.DataFrame(ua), df


def reproduction(paths, cdf: pd.DataFrame) -> pd.DataFrame:
    """w2v2_iemocap_baseline (selected seed) vs the existing wav2vec2_iemocap_judge on S5 and on the CREMA-D test clips."""
    jd = paths.results / "hardening" / "judges" / "w2v2_iemocap_baseline"
    runs = pd.read_csv(jd / "runs.csv")
    preds = pd.read_parquet(jd / "s5_predictions.parquet")
    ref = pd.read_parquet(paths.results / "judges" / REF / "test_predictions.parquet").set_index("utt_id").sort_index()
    rows = []
    for seed in sorted(runs["seed"]):
        p = preds[preds["seed"] == seed].set_index("utt_id").loc[ref.index]
        pc, rc = p[[f"p_{t}" for t in T4]].to_numpy(), ref[[f"p_{t}" for t in T4]].to_numpy()
        row = {"w2v2_iemocap_baseline seed": int(seed), "selected": bool(runs.loc[runs["seed"] == seed, "selected"].iloc[0]),
               "S5 UA (new)": float(runs.loc[runs["seed"] == seed, "s5_ua"].iloc[0]),
               "S5 agreement": float((p["pred"].to_numpy() == ref["pred"].to_numpy()).mean()),
               "S5 mean abs dp": float(np.abs(pc - rc).mean()), "S5 max abs dp": float(np.abs(pc - rc).max())}
        rows.append(row)
    out = pd.DataFrame(rows)
    a = cdf[[f"w2v2_iemocap_baseline__p_{t}" for t in T4]].to_numpy()
    b = cdf[[f"{REF}__p_{t}" for t in T4]].to_numpy()
    out["CREMA-D agreement (selected seed)"] = np.where(out["selected"], float((a.argmax(1) == b.argmax(1)).mean()), np.nan)
    out["CREMA-D mean abs dp (selected seed)"] = np.where(out["selected"], float(np.abs(a - b).mean()), np.nan)
    return out


def main(n_boot: int = 10_000) -> int:
    paths = load_paths()
    out = paths.results / "final" / "v3"
    out.mkdir(parents=True, exist_ok=True)
    s5, s5diff, runs, sel = s5_section(paths, n_boot)
    vrows, vcomp, vua, cdf = validity_section(paths, n_boot)
    rep = reproduction(paths, cdf)
    ref_ua = pd.read_parquet(paths.results / "judges" / REF / "test_predictions.parquet")
    seeds = runs[["head", "seed", "selected", "best_epoch", "epochs_run", "steps_total", "aug_fraction", "dev_clean_ua", "dev_aug_ua",
                  "dev_criterion", "s5_ua", "s5_wa", *[f"s5_recall_{t}" for t in T4]]]
    s5.to_csv(out / "hardening_clean_accuracy.csv", index=False)
    seeds.to_csv(out / "hardening_clean_accuracy_seeds.csv", index=False)
    vrows.to_csv(out / "hardening_clean_accuracy_validity.csv", index=False)
    vcomp.to_csv(out / "hardening_clean_accuracy_validity_comparison.csv", index=False)
    rep.to_csv(out / "hardening_clean_accuracy_reproduction.csv", index=False)
    changed = vcomp[vcomp["changed"] == "YES"]
    w2v2_happy = vcomp[(vcomp["backbone"] == "wav2vec2-base") & (vcomp["emotion"] == "happy")].iloc[0]
    status_line = ("Hardening changed no validity status." if changed.empty else
                   "Hardening changed the validity status of: " + "; ".join(f"{r['backbone']} {r['emotion']} ({r['status baseline']} -> {r['status hardened']})"
                                                                         for _, r in changed.iterrows()) + ".")
    lines = [
        "# Hardening: clean accuracy of the Part B heads (B3)", "",
        "Generated by `scripts/hardening_table.py` from cached predictions and scores. No RL, no edits: unedited audio only.",
        "Heads: LINEAR LayerWeightedHead on frozen layer-mean features; IEMOCAP Sessions 1-4 for training (Ses04F held out for early",
        "stopping), Session 5 for test. *baseline* = clean audio only; *hardened* = every batch exactly 50% clean / 50% augmented",
        "(32 of 64 clips replaced by one of their K=2 label-preserving augmentations; floor(n/2) of a short last batch). Same",
        "architecture, hyperparameters (configs/judge.yaml), seeds 0-2, clip order and optimizer steps per epoch; early stopping",
        "for both on the mean of clean-dev UA and augmented-dev UA. The kept seed per head is the one with the best criterion.", "",
        "## IEMOCAP Session 5 (selected seed; 95% dialogue-clustered bootstrap CIs, 10,000 draws)", "",
        md_table(s5), "",
        f"Reference row: the existing `{REF}` (seed 0 of the LINEAR head, selected by clean dev UA only), from its stored test predictions.", "",
        "Hardened minus baseline, Session 5 UA (same dialogue draws, paired):", "", md_table(s5diff.drop(columns=["diff", "diff_lo", "diff_hi"])), "",
        "## All seeds", "", md_table(seeds.assign(selected=seeds["selected"].astype(bool).map({True: "kept", False: ""}))), "",
        "## CREMA-D validity (13 test actors, 698 NEU/HAP/ANG/SAD clips; definitions and thresholds of reanalysis_v2.validity)", "",
        f"status: invalid if gap < {GAP_MIN}, gap CI lower bound <= 0 or AUROC < {AUC_INVALID}; valid if gap >= {GAP_VALID} and AUROC >= {AUC_VALID};",
        "else weak. Gap = neutral clip -> mean of its actor's acted clips of the same sentence (actor-clustered, 155 neutral clips);",
        "AUROC acted vs neutral and recall/UA vs intended labels: actor-clustered over all 698 clips.", "",
        md_table(vrows.drop(columns=["gap", "gap_lo", "gap_hi", "auroc"])), "",
        "### Baseline vs hardened (differences H-B on the same actor draws)", "", md_table(vcomp), "",
        "CREMA-D 4-class UA vs intended labels:", "", md_table(vua), "",
        f"**{status_line}** wav2vec2-base happy: baseline {w2v2_happy['status baseline']}, hardened {w2v2_happy['status hardened']} "
        f"(gap {w2v2_happy['gap baseline']} vs {w2v2_happy['gap hardened']}; AUROC {w2v2_happy['AUROC baseline']} vs {w2v2_happy['AUROC hardened']}).", "",
        "## Reproduction check: w2v2_iemocap_baseline vs the existing wav2vec2_iemocap_judge", "",
        f"Existing judge S5 UA (stored predictions): {pd.Series(ref_ua['pred'] == ref_ua['true']).groupby(ref_ua['true']).mean().mean():.4f}. "
        "Agreement = share of identical argmax predictions; abs dp = absolute difference of the 4 class probabilities. The new heads",
        "are trained on re-extracted wav2vec2 features (same fp16 code path, batch 16) and selected by the mean of clean and augmented dev UA,",
        "so they are not expected to be bit-identical to the existing judge (clean dev UA only, seed 0, batch-32 features).", "",
        md_table(rep), ""]
    (out / "hardening_clean_accuracy.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
