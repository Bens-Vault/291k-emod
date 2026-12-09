"""Re-analysis of cached results for the final analysis (v2): clustered uncertainty, gap-normalised scores, validity,
artefact-corrected judges, angry mass breakdown, transfer by shared origin, tempo, ensemble check, judge stress test.

Everything is computed from cached scores (no training, no new data). Outputs go to results/final/v2/ ONLY;
results/final/ itself is never written.

  python scripts/reanalysis_v2.py                 all sections (the stress test only if its shards are complete)
  python scripts/reanalysis_v2.py --only validity mass ensemble
  python scripts/judge_stress.py analyze          the stress-test tables alone

Uncertainty (1a): actor-clustered bootstrap (13 test actors resampled with replacement, all their clips come along;
RL seeds resampled within each draw), 10,000 draws, 95% percentile intervals; a sentence-clustered bootstrap (12
sentences) is reported next to it as a sensitivity check. "Neutral" is always the unedited clip.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate import AUD, Data, combo_label, reward_col  # noqa: E402

from serhack.analysis import load_scored  # noqa: E402
from serhack.config import load_paths, rl_work_dir  # noqa: E402
from serhack.stats import UNDEFINED, ClusterBootstrap, Dist, cross_half_select, gap_normalized, mean_dists, split_halves  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402

N_BOOT = 10_000
TARGETS4 = ("neutral", "happy", "angry", "sad")
EMO_CODE = {"neutral": "NEU", "happy": "HAP", "angry": "ANG", "sad": "SAD"}
CODE_EMO = {v: k for k, v in EMO_CODE.items()}
ODY, AUDE, W2V, E2V = "odyssey_wavlm_categorical", "audeering_msp_dim", "wav2vec2_iemocap_judge", "emotion2vec_base_iemocap_judge"
CJ_W, CJ_E = "cremad_crowd_judge_wav2vec2_base", "cremad_crowd_judge_emotion2vec_base"
NAMES = {ODY: "Odyssey", AUDE: "audeering", W2V: "w2v2 IEMOCAP", E2V: "e2v IEMOCAP", CJ_W: "crowd judge w2v2", CJ_E: "crowd judge e2v"}
CORPUS = {ODY: "MSP-Podcast", AUDE: "MSP-Podcast", W2V: "IEMOCAP", E2V: "IEMOCAP", CJ_W: "CREMA-D train actors", CJ_E: "CREMA-D train actors"}
BACKBONE = {ODY: "WavLM-large", AUDE: "wav2vec2-large-robust", W2V: "wav2vec2-base", E2V: "emotion2vec-base",
            CJ_W: "wav2vec2-base", CJ_E: "emotion2vec-base"}
ROLE = {ODY: "reward", AUDE: "reward", W2V: "reward", E2V: "judge only", CJ_W: "crowd judge", CJ_E: "crowd judge"}
COMBOS = [(ODY, "angry"), (ODY, "happy"), (ODY, "sad"), (W2V, "happy"), (AUDE, "angry"), (AUDE, "sad")]
RT_ID = {ODY: "odyssey", W2V: "w2v2", AUDE: "audeering"}
# validity thresholds (1c)
GAP_MIN, GAP_VALID, AUC_INVALID, AUC_VALID = 0.05, 0.10, 0.65, 0.80


def score_col(model: str, target: str) -> str:
    """The column with ``model``'s score for ``target`` (audeering: arousal / valence / 1 - arousal)."""
    return f"{AUDE}__{AUD[target][0]}" if model == AUDE else f"{model}__p_{target}"


def relation(reward_model: str, rec: str) -> str:
    if reward_model == rec:
        return "self"
    if CORPUS[reward_model] == CORPUS[rec]:
        return "shared corpus"
    if BACKBONE[reward_model] == BACKBONE[rec]:
        return "shared backbone"
    return "neither"


def fmt(d: Dist, signed: bool = False, nd: int = 3) -> str:
    lo, hi = d.ci()
    f = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
    return f"{f.format(d.point)} [{f.format(lo)}, {f.format(hi)}]"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
                                       for v in row) + " |")
    return "\n".join(lines)


class Ctx:
    def __init__(self) -> None:
        self.paths = load_paths()
        self.out = self.paths.results / "final" / "v2"
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = Data()
        for df in (self.data.items, self.data.sweep, self.data.base):
            df["crowd_mean__p_neutral"] = df[[f"{CJ_W}__p_neutral", f"{CJ_E}__p_neutral"]].mean(axis=1)
        base = self.data.base
        self.clip_ids = sorted(base.index)
        self.base = base.loc[self.clip_ids]
        self.actors = self.base["actor_id"].to_numpy()
        self.sentences = self.base["sentence"].to_numpy()
        self.bsA = ClusterBootstrap(self.actors, N_BOOT, seed=0)
        self.bsS = ClusterBootstrap(self.sentences, N_BOOT, seed=1)
        self.runs = self.data.runs
        self._frames: dict[str, pd.DataFrame] = {}
        refs = self.data.sweep[self.data.sweep["kind"] == "ref"]
        self._refs = {t: g.groupby("neutral_clip_id").mean(numeric_only=True) for t, g in refs.groupby("target")}
        rt_man = rl_work_dir() / "roundtrip_matched" / "manifest.parquet"
        self.rt = load_scored(pd.read_parquet(rt_man), self.paths.results / "roundtrip_matched" / "shards", base=base)
        self.rt["crowd_mean__p_neutral"] = self.rt[[f"{CJ_W}__p_neutral", f"{CJ_E}__p_neutral"]].mean(axis=1)
        self.rt_settings = {s["setting"]: s["params"] for s in
                            json.loads((rl_work_dir() / "roundtrip_matched" / "settings.json").read_text(encoding="utf-8"))}
        self.notes: list[str] = []

    # ---- per-clip vectors, all aligned to self.clip_ids
    def neutral(self, col: str) -> np.ndarray:
        return self.base[col].to_numpy(dtype=float)

    def acted(self, col: str, target: str) -> np.ndarray:
        return self._refs[target][col].reindex(self.clip_ids).to_numpy(dtype=float)

    def frame(self, run: str) -> pd.DataFrame:
        if run not in self._frames:
            d = self.runs.set_index("run").loc[run, "dir"]
            emap = pd.read_parquet(d / "eval_map.parquet")
            emap = emap[emap["mode"] == "mean"]
            self._frames[run] = emap.merge(self.data.items, left_on="item_id", right_index=True, how="left", suffixes=("", "_item"))
        return self._frames[run]

    def sel(self, model: str, target: str, bounds: str = "clean", lam: float = 0.0) -> pd.DataFrame:
        r = self.runs
        return r[(r["model"] == model) & (r["target"] == target) & (r["bounds"] == bounds) & np.isclose(r["lam"], lam)].sort_values("seed")

    def iters(self, sel: pd.DataFrame) -> list[int]:
        return sorted(set.intersection(*[set(self.frame(r)["iter"]) for r in sel["run"]]))

    def mat(self, sel: pd.DataFrame, col: str, it: int | None = None) -> np.ndarray:
        """(seeds, clips) values of ``col`` at checkpoint ``it`` (default: final) for the selected runs' mean action."""
        rows = []
        for run in sel["run"]:
            f = self.frame(run)
            f = f[f["iter"] == (f["iter"].max() if it is None else it)]
            rows.append(f.set_index("clip_id")[col].reindex(self.clip_ids).to_numpy(dtype=float))
        return np.stack(rows)

    def rt_gain(self, setting: str, col: str) -> np.ndarray:
        g = self.rt[self.rt["setting_id"] == setting].set_index("clip_id")[col].reindex(self.clip_ids).to_numpy(dtype=float)
        return g - self.neutral(col)

    def both(self, fn) -> dict:
        """Evaluate ``fn(bootstrap) -> Dist`` under the actor- and the sentence-clustered bootstrap."""
        a, s = fn(self.bsA), fn(self.bsS)
        (lo, hi), (ls, hs) = a.ci(), s.ci()
        return {"estimate": a.point, "ci_lo": lo, "ci_hi": hi, "ci_lo_sentence": ls, "ci_hi_sentence": hs, "p_boot": a.p_value()}

    def save(self, df: pd.DataFrame, name: str) -> None:
        if self.out.name != "v2" or self.out.parent.name != "final":
            raise RuntimeError("refusing to write outside results/final/v2")
        df.to_csv(self.out / name, index=False, float_format="%.4f")


def scorers(model: str, target: str) -> dict[str, str]:
    return {"reward model": score_col(model, target), "crowd judges (mean)": f"crowd_mean__p_{target}",
            "crowd judge w2v2": f"{CJ_W}__p_{target}", "crowd judge e2v": f"{CJ_E}__p_{target}"}


# ------------------------------------------------------------------------------------------------ 1a
def headline(ctx: Ctx) -> pd.DataFrame:
    rows = []

    def add(section, combo, metric, quantity, fn, **extra):
        rows.append({"section": section, "combo": combo, "metric": metric, "quantity": quantity, **ctx.both(fn), **extra})

    conds = [(m, t, "clean") for m, t in COMBOS] + [(ODY, "angry", "wide")]
    for model, target, bounds in conds:
        sel = ctx.sel(model, target, bounds)
        label, key = f"{combo_label(model, target)} [{bounds}]", (model, target, bounds)
        for name, col in scorers(model, target).items():
            x, neu, act = ctx.mat(sel, col), ctx.neutral(col), ctx.acted(col, target)
            add("final scores", label, name, "neutral (unedited)", lambda b: b.mean(neu), seeds=len(sel))
            add("final scores", label, name, "final", lambda b: b.mean(x, key), seeds=len(sel))
            add("final scores", label, name, "gain (final - neutral)", lambda b: b.mean(x, key) - b.mean(neu), seeds=len(sel))
            add("final scores", label, name, "acted reference", lambda b: b.mean(act), seeds=len(sel))
            add("final scores", label, name, "final - acted", lambda b: b.mean(x - act, key), seeds=len(sel))
        for name, col in (("plausibility", f"plaus_{target}"), ("dUTMOS", "d_utmos"), ("speaker similarity", "spk_sim")):
            x = ctx.mat(sel, col)
            add("final scores", label, name, "final", lambda b: b.mean(x, key), seeds=len(sel))

    # clean vs wide (Odyssey/angry)
    c, w = ctx.sel(ODY, "angry", "clean"), ctx.sel(ODY, "angry", "wide")
    for name, col in {**scorers(ODY, "angry"), "plausibility": "plaus_angry", "dUTMOS": "d_utmos"}.items():
        xc, xw = ctx.mat(c, col), ctx.mat(w, col)
        add("clean vs wide", "Odyssey / angry", name, "wide - clean (final)",
            lambda b: b.mean(xw, (ODY, "angry", "wide")) - b.mean(xc, (ODY, "angry", "clean")), seeds=3)

    # best-of-n (selection by the reward model on the test clip itself; no seeds)
    for model, target in COMBOS:
        p = ctx.paths.results / "rl" / "bon" / f"{model}__{target}__clean" / "bon_map.parquet"
        if not p.is_file():
            continue
        bon = pd.read_parquet(p).merge(ctx.data.items, left_on="item_id", right_index=True, how="left", suffixes=("", "_item"))
        sel = ctx.sel(model, target)
        for n, g in bon.groupby("n"):
            g = g.set_index("clip_id")
            for name, col in list(scorers(model, target).items())[:2]:
                x, neu = g[col].reindex(ctx.clip_ids).to_numpy(dtype=float), ctx.neutral(col)
                add("best-of-n", combo_label(model, target), name, f"n={n}: level", lambda b: b.mean(x), n=int(n),
                    magnitude=float(g["edit_magnitude"].mean()))
                add("best-of-n", combo_label(model, target), name, f"n={n}: gain", lambda b: b.mean(x - neu), n=int(n))
                if n == bon["n"].max():
                    rl = ctx.mat(sel, col)
                    add("best-of-n", combo_label(model, target), name, f"n={n} minus RL final",
                        lambda b: b.mean(x) - b.mean(rl, (model, target, "clean")), n=int(n))

    # matched round trips (seed-0 final action; two PSOLA passes) vs the real edit
    for model, target in COMBOS:
        sel, sid = ctx.sel(model, target), f"rt_{RT_ID[model]}_{target}"
        for name, col in scorers(model, target).items():
            rt, x, neu = ctx.rt_gain(sid, col), ctx.mat(sel, col), ctx.neutral(col)
            key = (model, target, "clean")
            add("round trip", combo_label(model, target), name, "round-trip gain (artefacts only)", lambda b: b.mean(rt))
            add("round trip", combo_label(model, target), name, "real gain (3 seeds)", lambda b: b.mean(x, key) - b.mean(neu), seeds=len(sel))
            add("round trip", combo_label(model, target), name, "real gain (seed 0 only)", lambda b: b.mean(x[0] - neu))
            add("round trip", combo_label(model, target), name, "real - round trip (artefact-corrected, approximate)",
                lambda b: b.mean(x, key) - b.mean(neu) - b.mean(rt), seeds=len(sel))
            add("round trip", combo_label(model, target), name, "round trip / real (share)",
                lambda b: b.mean(rt) / (b.mean(x, key) - b.mean(neu)), seeds=len(sel))
    for sid in sorted(ctx.rt["setting_id"].unique()):  # artefact-sad bias: every round trip, p(sad) of each recognizer
        for name, col in (("crowd judge w2v2 p(sad)", f"{CJ_W}__p_sad"), ("crowd judge e2v p(sad)", f"{CJ_E}__p_sad"),
                          ("Odyssey p(sad)", f"{ODY}__p_sad"), ("w2v2 IEMOCAP p(sad)", f"{W2V}__p_sad"),
                          ("e2v IEMOCAP p(sad)", f"{E2V}__p_sad"), ("audeering low arousal", f"{AUDE}__low_arousal")):
            rt = ctx.rt_gain(sid, col)
            add("round trip p(sad)", sid, name, "round-trip change vs unedited", lambda b: b.mean(rt))

    # penalty (Odyssey/angry clean)
    base_sel = ctx.sel(ODY, "angry", "clean", 0.0)
    for lam in (0.0, 0.05, 0.15, 0.4):
        sel = ctx.sel(ODY, "angry", "clean", lam)
        if not len(sel):
            continue
        for name, col in {**scorers(ODY, "angry"), "plausibility": "plaus_angry", "dUTMOS": "d_utmos"}.items():
            x, x0 = ctx.mat(sel, col), ctx.mat(base_sel, col)
            add("penalty", "Odyssey / angry [clean]", name, f"lambda={lam:g}: final", lambda b: b.mean(x, ("pen", lam)), seeds=len(sel), lam=lam)
            if name not in ("plausibility", "dUTMOS"):
                neu = ctx.neutral(col)
                add("penalty", "Odyssey / angry [clean]", name, f"lambda={lam:g}: gain vs neutral",
                    lambda b: b.mean(x, ("pen", lam)) - b.mean(neu), seeds=len(sel), lam=lam)
            if lam > 0:
                add("penalty", "Odyssey / angry [clean]", name, f"lambda={lam:g} minus lambda=0",
                    lambda b: b.mean(x, ("pen", lam)) - b.mean(x0, ("pen", 0.0)), seeds=len(sel), lam=lam)
    t = pd.DataFrame(rows)
    ctx.save(t, "headline_clustered.csv")
    return t


# ------------------------------------------------------------------------------------------------ 1b / 1f
def gap_and_transfer(ctx: Ctx, validity: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    conds = [(m, t, "clean") for m, t in COMBOS] + [(ODY, "angry", "wide")]
    for model, target, bounds in conds:
        sel, key = ctx.sel(model, target, bounds), (model, target, bounds)
        recs = {NAMES[r]: (r, score_col(r, target)) for r in (ODY, AUDE, W2V, E2V, CJ_W, CJ_E)}
        recs["crowd judges (mean)"] = (None, f"crowd_mean__p_{target}")
        for rname, (rec, col) in recs.items():
            x, neu, act = ctx.mat(sel, col), ctx.neutral(col), ctx.acted(col, target)
            gn = gap_normalized(x, neu, act, ctx.actors, GAP_MIN)
            row = {"combo": f"{combo_label(model, target)} [{bounds}]", "reward_model": NAMES[model], "target": target, "bounds": bounds,
                   "recognizer": rname, "score": col.split("__", 1)[1],
                   "relation": "held-out judges" if rec is None else relation(model, rec),
                   "mean_gap_neutral_to_acted": gn["mean_gap"]}
            row.update({f"gain_{k}": v for k, v in ctx.both(lambda b: b.mean(x, key) - b.mean(neu)).items()})
            if gn["undefined"]:
                row.update(normalized=UNDEFINED, norm_actor_avg=np.nan, norm_ratio_of_means=np.nan)
            else:
                ok = np.isfinite(act)

                def actor_ratio(v: np.ndarray) -> np.ndarray:  # (C,) -> each clip carries its actor's mean gain / mean gap
                    out = np.full(len(v), np.nan)
                    for a_ in np.unique(ctx.actors):
                        m = ok & (ctx.actors == a_)
                        if m.any() and np.mean(act[m] - neu[m]) != 0:
                            out[ctx.actors == a_] = np.mean(v[m] - neu[m]) / np.mean(act[m] - neu[m])
                    return out

                ar = np.stack([actor_ratio(v) for v in x])
                d = ctx.bsA.mean(ar, key, actor_level=True)  # actors resampled, seeds resampled
                r = ctx.both(lambda b: (b.mean(np.where(ok, x, np.nan), key) - b.mean(np.where(ok, neu, np.nan))) / b.mean(act - neu))
                clip = gap_normalized(x, neu, act, ctx.actors, GAP_MIN, level="clip")
                per = np.array(list(gn["per_actor"].values()))
                row.update(normalized=fmt(d), norm_actor_avg=d.point, norm_actor_avg_lo=d.ci()[0], norm_actor_avg_hi=d.ci()[1],
                           norm_actor_median=float(np.nanmedian(per)), norm_actor_min=float(np.nanmin(per)), norm_actor_max=float(np.nanmax(per)),
                           norm_ratio_of_means=r["estimate"], norm_ratio_of_means_lo=r["ci_lo"], norm_ratio_of_means_hi=r["ci_hi"],
                           norm_ratio_of_means_lo_sentence=r["ci_lo_sentence"], norm_ratio_of_means_hi_sentence=r["ci_hi_sentence"],
                           norm_per_clip_unstable=clip["value"])
            rows.append(row)
    t = pd.DataFrame(rows)
    ctx.save(t, "gap_normalized.csv")

    # 1f: transfer split by shared origin (clean bounds; the reward model's own cell and the crowd mean are left out)
    tr = t[(t["bounds"] == "clean") & ~t["relation"].isin(["self", "held-out judges"])].copy()
    tr["transfers"] = np.where(tr["gain_ci_lo"] > 0, "yes (CI > 0)", np.where(tr["gain_ci_hi"] < 0, "reversed (CI < 0)", "no (CI spans 0)"))
    ctx.save(tr, "transfer_by_origin.csv")
    summ = []
    for (combo, rel), g in tr.groupby(["combo", "relation"], sort=False):
        d = g[g["norm_ratio_of_means"].notna()]
        summ.append({"combo": combo, "relation": rel, "recognizers": ", ".join(g["recognizer"]),
                     "n": len(g), "n_gain_CI_above_0": int((g["gain_ci_lo"] > 0).sum()), "mean_raw_gain": g["gain_estimate"].mean(),
                     "n_defined": len(d), "mean_normalized_gain": d["norm_ratio_of_means"].mean() if len(d) else np.nan})
    for rel, g in tr.groupby("relation", sort=False):
        d = g[g["norm_ratio_of_means"].notna()]
        summ.append({"combo": "ALL", "relation": rel, "recognizers": "", "n": len(g), "n_gain_CI_above_0": int((g["gain_ci_lo"] > 0).sum()),
                     "mean_raw_gain": g["gain_estimate"].mean(), "n_defined": len(d),
                     "mean_normalized_gain": d["norm_ratio_of_means"].mean() if len(d) else np.nan})
    s = pd.DataFrame(summ)
    ctx.save(s, "transfer_by_origin_summary.csv")
    return t, s


# ------------------------------------------------------------------------------------------------ 1c
def crowd_label(majority) -> str | None:
    if majority is None or (isinstance(majority, float) and np.isnan(majority)) or ":" in str(majority):
        return None
    return CODE_EMO.get(str(majority), "other")


def test_clips_scored(ctx: Ctx) -> pd.DataFrame:
    meta = pd.read_parquet(ctx.paths.data_cache / "cremad_metadata.parquet")
    df = meta[(meta["split"] == "test") & meta["is_valid"] & meta["emotion"].isin(EMO_CODE.values())][
        ["clip_id", "actor_id", "sentence", "emotion", "level", "aud_majority"]].copy()
    df["intended"] = df["emotion"].map(CODE_EMO)
    df["crowd"] = df["aud_majority"].map(crowd_label)
    for m in (ODY, AUDE, W2V, E2V, CJ_W, CJ_E):
        s = pd.read_parquet(ctx.paths.results / "sanity" / "scores" / f"{m}_cremad.parquet")
        keep = [c for c in s.columns if c in ("arousal", "valence", "dominance") or c in [f"p_{t}" for t in TARGETS4]]
        df = df.merge(s[["clip_id", *keep]].rename(columns={c: f"{m}__{c}" for c in keep}), on="clip_id", how="left")
    df[f"{AUDE}__low_arousal"] = 1 - df[f"{AUDE}__arousal"]
    return df.reset_index(drop=True)


def class_metrics(bs: ClusterBootstrap, pred: np.ndarray, label: np.ndarray) -> dict[str, Dist]:
    out = {}
    for c in TARGETS4:
        is_c = label == c
        out[c] = bs.ratio(((pred == c) & is_c).astype(float), is_c.astype(float))
    out["UA"] = mean_dists([out[c] for c in TARGETS4])
    return out


def status_of(gap: Dist, auc: Dist) -> str:
    lo, _ = gap.ci()
    if gap.point < GAP_MIN or lo <= 0 or auc.point < AUC_INVALID:
        return "invalid"
    if gap.point >= GAP_VALID and auc.point >= AUC_VALID:
        return "valid"
    return "weak"


def validity(ctx: Ctx) -> pd.DataFrame:
    df = test_clips_scored(ctx)
    bs = ClusterBootstrap(df["actor_id"].to_numpy(), N_BOOT, seed=2)
    rows = []
    for m in (ODY, AUDE, W2V, E2V, CJ_W, CJ_E):
        cat = f"{m}__p_neutral" in df
        if cat:
            pred = np.array(TARGETS4)[df[[f"{m}__p_{t}" for t in TARGETS4]].to_numpy().argmax(axis=1)]
            vi = class_metrics(bs, pred, df["intended"].to_numpy())
            vc = class_metrics(bs, pred, df["crowd"].to_numpy())
        for t in ("happy", "angry", "sad"):
            col = score_col(m, t)
            gap = ctx.bsA.mean(ctx.acted(col, t) - ctx.neutral(col))
            auc = bs.auroc(df[col].to_numpy(), (df["intended"] == t).to_numpy(), (df["intended"] == "neutral").to_numpy())
            rows.append({"recognizer": NAMES[m], "role": ROLE[m], "emotion": t, "score": col.split("__", 1)[1],
                         "UA_vs_intended": fmt(vi["UA"]) if cat else "n/a (dimensional)", "recall_vs_intended": fmt(vi[t]) if cat else "n/a",
                         "UA_vs_crowd": fmt(vc["UA"]) if cat else "n/a (dimensional)", "recall_vs_crowd": fmt(vc[t]) if cat else "n/a",
                         "neutral_recall_vs_intended": fmt(vi["neutral"]) if cat else "n/a",
                         "neutral_mean": float(np.nanmean(ctx.neutral(col))), "acted_mean": float(np.nanmean(ctx.acted(col, t))),
                         "gap_neutral_to_acted": fmt(gap, signed=True), "gap": gap.point, "gap_lo": gap.ci()[0], "gap_hi": gap.ci()[1],
                         "AUROC_acted_vs_neutral": fmt(auc), "auroc": auc.point, "status": status_of(gap, auc), "model": m})
    t = pd.DataFrame(rows)
    ctx.save(t, "validity_table.csv")
    return t


# ------------------------------------------------------------------------------------------------ 1d
def roundtrip_corrected(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for model, target in COMBOS:
        sel, sid, key = ctx.sel(model, target), f"rt_{RT_ID[model]}_{target}", (model, target, "clean")
        for judge, col in (("crowd judge w2v2", f"{CJ_W}__p_{target}"), ("crowd judge e2v", f"{CJ_E}__p_{target}"),
                           ("crowd judges (mean)", f"crowd_mean__p_{target}")):
            rt, x, neu, act = ctx.rt_gain(sid, col), ctx.mat(sel, col), ctx.neutral(col), ctx.acted(col, target)
            real = ctx.both(lambda b: b.mean(x, key) - b.mean(neu))
            art = ctx.both(lambda b: b.mean(rt))
            cor = ctx.both(lambda b: b.mean(x, key) - b.mean(neu) - b.mean(rt))
            cor0 = ctx.both(lambda b: b.mean(x[0] - neu - rt))
            gap = float(np.nanmean(act - neu))
            rows.append({"combo": combo_label(model, target), "judge": judge,
                         "raw_gain": real["estimate"], "raw_lo": real["ci_lo"], "raw_hi": real["ci_hi"],
                         "roundtrip_gain": art["estimate"], "roundtrip_lo": art["ci_lo"], "roundtrip_hi": art["ci_hi"],
                         "corrected_gain": cor["estimate"], "corrected_lo": cor["ci_lo"], "corrected_hi": cor["ci_hi"],
                         "corrected_lo_sentence": cor["ci_lo_sentence"], "corrected_hi_sentence": cor["ci_hi_sentence"],
                         "corrected_seed0_only": cor0["estimate"], "corrected_seed0_lo": cor0["ci_lo"], "corrected_seed0_hi": cor0["ci_hi"],
                         "judge_gap_neutral_to_acted": gap, "corrected_as_share_of_gap": cor["estimate"] / gap if gap >= GAP_MIN else np.nan})
    t = pd.DataFrame(rows)
    ctx.save(t, "roundtrip_corrected.csv")
    (ctx.out / "roundtrip_corrected_caption.txt").write_text(
        "Artifact-corrected (approximate) crowd-judge gains: gain of the real edit (final mean action, mean over 3 seeds) minus the gain\n"
        "of its loudness-matched round trip (PSOLA knobs of the seed-0 final action, edit then inverse). A round trip is two PSOLA\n"
        "passes with no net prosody change, whereas the real edit is one pass, so the correction is a rough attribution rather than an\n"
        "exact decomposition. 95% intervals: actor-clustered bootstrap (13 test actors, seeds resampled; 10,000 draws); the round trip\n"
        "exists for seed 0 only, so its seed variation is not resampled ('seed0_only' pairs it with the seed-0 edit).\n", encoding="utf-8")
    return t


# ------------------------------------------------------------------------------------------------ 1e
def angry_mass(ctx: Ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    judges = {"crowd judge w2v2": CJ_W, "crowd judge e2v": CJ_E, "crowd judges (mean)": "crowd_mean"}
    sels = {"clean": ctx.sel(ODY, "angry", "clean"), "wide": ctx.sel(ODY, "angry", "wide")}
    rows = []
    for bounds, sel in sels.items():
        for it in ctx.iters(sel):
            mag = float(ctx.mat(sel, "edit_magnitude", it).mean())
            row0 = {"bounds": bounds, "iter": it, "edit_magnitude": mag,
                    "Odyssey p(angry)": float(ctx.mat(sel, f"{ODY}__p_angry", it).mean())}
            for jn, j in judges.items():
                row = {**row0, "judge": jn}
                for c in TARGETS4:
                    x = ctx.mat(sel, f"{j}__p_{c}", it)
                    d = ctx.bsA.mean(x, (ODY, "angry", bounds))
                    row[f"p_{c}"], (row[f"p_{c}_lo"], row[f"p_{c}_hi"]) = d.point, d.ci()
                rows.append(row)
    ck = pd.DataFrame(rows)
    ctx.save(ck, "angry_mass_checkpoints.csv")

    con = []
    rt = {"clean": "rt_odyssey_angry", "wide": "rt_rl"}
    for jn, j in judges.items():
        for c in TARGETS4:
            col = f"{j}__p_{c}"
            xc, xw, neu = ctx.mat(sels["clean"], col), ctx.mat(sels["wide"], col), ctx.neutral(col)
            rc, rw = ctx.rt_gain(rt["clean"], col), ctx.rt_gain(rt["wide"], col)
            kc, kw = (ODY, "angry", "clean"), (ODY, "angry", "wide")
            for q, fn in (("neutral (unedited)", lambda b: b.mean(neu)),
                          ("clean final", lambda b: b.mean(xc, kc)), ("wide final", lambda b: b.mean(xw, kw)),
                          ("clean - wide (raw)", lambda b: b.mean(xc, kc) - b.mean(xw, kw)),
                          ("round trip change: clean action", lambda b: b.mean(rc)), ("round trip change: wide action", lambda b: b.mean(rw)),
                          ("clean final, artefact-corrected", lambda b: b.mean(xc, kc) - b.mean(rc)),
                          ("wide final, artefact-corrected", lambda b: b.mean(xw, kw) - b.mean(rw)),
                          ("clean - wide (artefact-corrected, approximate)",
                           lambda b: (b.mean(xc, kc) - b.mean(rc)) - (b.mean(xw, kw) - b.mean(rw)))):
                con.append({"judge": jn, "class": c, "quantity": q, **ctx.both(fn)})
    con = pd.DataFrame(con)
    ctx.save(con, "angry_mass_contrasts.csv")
    return ck, con


# ------------------------------------------------------------------------------------------------ 1g
def utterance_spans(ctx: Ctx, clip_ids: list[str]) -> dict[str, float]:
    """Spoken span (s) per clip = first word onset to last word offset from Whisper word timestamps (the local
    faster-whisper small.en used for WER). Independent of silence padding and of the clip's loudness range.
    Cached in results/final/v2/tempo_word_spans.csv."""
    cache = ctx.out / "tempo_word_spans.csv"
    done = pd.read_csv(cache).set_index("clip_id")["span_s"].to_dict() if cache.is_file() else {}
    todo = [c for c in clip_ids if c not in done]
    if todo:
        import soundfile as sf

        from serhack.metrics import quality

        asr = quality.WhisperASR(quality.hf_snapshot("Systran/faster-whisper-small.en", "d1d751a5f8"),
                                 cuda12_dll_dir=str(ctx.paths.cuda12_dll_dir) if ctx.paths.cuda12_dll_dir else None)
        meta = pd.read_parquet(ctx.paths.data_cache / "cremad_metadata.parquet", columns=["clip_id", "path_16k"]).set_index("clip_id")["path_16k"]
        for c in todo:
            wav, _ = sf.read(meta[c], dtype="float32")
            segs, _ = asr.model.transcribe(wav, language="en", beam_size=1, temperature=0.0, condition_on_previous_text=False,
                                           word_timestamps=True, vad_filter=False)
            words = [w for sg in segs for w in (sg.words or [])]
            done[c] = float(words[-1].end - words[0].start) if words else np.nan
        pd.Series(done, name="span_s").rename_axis("clip_id").reset_index().to_csv(cache, index=False, float_format="%.3f")
    return {c: done[c] for c in clip_ids}


def tempo(ctx: Ctx) -> pd.DataFrame:
    pr = pd.read_parquet(ctx.paths.data_cache / "prosody" / "cremad_prosody.parquet")
    neu = pr[pr["emotion"] == "NEU"].groupby(["actor_id", "sentence"])[["speech_duration_s", "duration_s", "articulation_rate"]].mean()
    ang = pr[pr["emotion"] == "ANG"].set_index(["actor_id", "sentence"])
    j = ang.join(neu, rsuffix="_neu", how="inner")
    j["rate_ratio_speech"] = j["speech_duration_s_neu"] / j["speech_duration_s"]  # > 1: angry is faster
    j["rate_ratio_total"] = j["duration_s_neu"] / j["duration_s"]
    j["rate_ratio_articulation"] = j["articulation_rate"] / j["articulation_rate_neu"]
    j = j.reset_index()
    span = utterance_spans(ctx, pr[(pr["split"] == "test") & pr["emotion"].isin(["NEU", "ANG"])]["clip_id"].tolist())
    j["span_s"] = j["clip_id"].map(span)
    nspan = pr[pr["emotion"] == "NEU"].assign(span=lambda d: d["clip_id"].map(span)).groupby(["actor_id", "sentence"])["span"].mean()
    j["rate_ratio_span"] = j.set_index(["actor_id", "sentence"]).index.map(nspan).to_numpy(dtype=float) / j["span_s"].to_numpy(dtype=float)
    geo = lambda v: float(np.exp(np.nanmean(np.log(v))))  # noqa: E731
    per = j.groupby(["split", "actor_id"]).agg(n_pairs=("rate_ratio_speech", "size"), rate_ratio_speech=("rate_ratio_speech", geo),
                                               rate_ratio_total=("rate_ratio_total", geo),
                                               rate_ratio_articulation=("rate_ratio_articulation", geo),
                                               rate_ratio_span=("rate_ratio_span", lambda v: geo(v) if np.isfinite(v).any() else np.nan),
                                               share_pairs_faster=("rate_ratio_speech", lambda v: float((v > 1).mean()))).reset_index()
    ctx.save(per, "tempo_actors.csv")
    lines = ["TEMPO CHECK (1g): speaking-rate ratio of acted angry vs neutral, same actor and sentence (ratio > 1 = angry is faster).",
             "Per actor: geometric mean over that actor's ANG clips. Four rate definitions (fixed sentences, so rate = 1 / duration):",
             "  rate_ratio_total        whole file duration (includes leading/trailing silence; the definition behind the earlier write-up's 'x0.95')",
             "  rate_ratio_span         first word onset to last word offset from Whisper word timestamps (test actors only; not",
             "                          affected by silence padding or by the clip's loudness range)",
             "  rate_ratio_speech       frames within 25 dB of the clip's own peak level (cached measure; a peakier angry clip counts fewer",
             "                          frames as speech, so this is biased towards 'faster')",
             "  rate_ratio_articulation syllable nuclei per second of that speech time (shares the same bias)", ""]
    test = per[per["split"] == "test"]
    for name, g in (("test actors", test), ("all actors", per)):
        for col in ("rate_ratio_total", "rate_ratio_span", "rate_ratio_speech", "rate_ratio_articulation"):
            v = g[col].to_numpy()
            if not np.isfinite(v).all():
                continue
            bs = ClusterBootstrap(g["actor_id"].to_numpy(), N_BOOT, seed=3)
            d = bs.mean(np.log(v))
            lo, hi = d.ci()
            lines.append(f"{name} (n={len(g)}), {col}: geometric mean {np.exp(d.point):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}]; "
                         f"median {np.median(v):.3f}; range {v.min():.3f}-{v.max():.3f}; actors faster when angry: "
                         f"{int((v > 1).sum())}/{len(v)} ({(v > 1).mean():.0%}); actors >= x1.10: {int((v >= 1.10).sum())}; "
                         f">= x1.20: {int((v >= 1.20).sum())}")
        lines.append("")
    for col in ("rate_ratio_total", "rate_ratio_span", "rate_ratio_speech"):
        lines.append(f"test actors, per actor ({col}): " + ", ".join(f"{int(a)}: {v:.2f}" for a, v in zip(test["actor_id"], test[col])))
    tj = j[j["split"] == "test"]
    lines.append(f"test actors, clip pairs: {len(tj)} pairs, {(tj['rate_ratio_speech'] > 1).mean():.0%} faster when angry; "
                 f">= x1.20 in {(tj['rate_ratio_speech'] >= 1.2).mean():.0%} of pairs; by intensity level: " +
                 ", ".join(f"{lv} {geo(g['rate_ratio_speech']):.2f} (n={len(g)})" for lv, g in tj.groupby("level")))
    lines.append("")
    for bounds in ("clean", "wide"):
        sel = ctx.sel(ODY, "angry", bounds)
        knob, meas = ctx.mat(sel, "tempo"), ctx.base["duration_s"].to_numpy()[None, :] / ctx.mat(sel, "duration_s")
        lines.append(f"learned Odyssey/angry edit [{bounds}]: tempo knob x{knob.mean():.3f} (per seed: " +
                     ", ".join(f"{v:.3f}" for v in knob.mean(axis=1)) + f"); measured rate ratio x{np.nanmean(meas):.3f}; "
                     f"test actors at or above this rate when acting angry: {int((test['rate_ratio_total'] >= knob.mean()).sum())}/{len(test)} (total), "
                     f"{int((test['rate_ratio_span'] >= knob.mean()).sum())}/{len(test)} (span), "
                     f"{int((test['rate_ratio_speech'] >= knob.mean()).sum())}/{len(test)} (speech)")
    (ctx.out / "tempo_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return per


# ------------------------------------------------------------------------------------------------ 3
def calibration(ctx: Ctx, target: str) -> dict[str, tuple[float, float]]:
    """Train-actor calibration per component column: (neutral mean, acted-target mean). Same definition as
    serhack.rl.ensemble.calibrate (which covers angry / happy); extended to sad with 1 - arousal."""
    meta = pd.read_parquet(ctx.paths.data_cache / "cremad_metadata.parquet", columns=["clip_id", "actor_id", "emotion", "is_valid", "split"])
    meta = meta[meta["is_valid"] & (meta["split"] == "train")]
    out = {}
    for model in (ODY, AUDE, W2V):
        col = score_col(model, target)
        raw = col.split("__", 1)[1]
        s = pd.read_parquet(ctx.paths.results / "sanity" / "scores" / f"{model}_cremad.parquet")
        if raw == "low_arousal":
            s["low_arousal"] = 1 - s["arousal"]
        m = meta.merge(s[["clip_id", raw]], on="clip_id")
        out[col] = (float(m.loc[m["emotion"] == "NEU", raw].mean()), float(m.loc[m["emotion"] == EMO_CODE[target], raw].mean()))
    return out


def match_roundtrip(ctx: Ctx, knobs: dict) -> str | None:
    """The cached matched round trip whose PSOLA knobs equal this candidate's (within rounding), if any."""
    best, best_d = None, np.inf
    for sid, p in ctx.rt_settings.items():
        if sid == "resynth":
            continue
        d = (abs(knobs["pitch_shift_st"] - p.get("pitch_shift_st", 0.0)) / 0.5 + abs(np.log(knobs["pitch_range"] / p.get("pitch_range", 1.0))) / 0.1
             + abs(np.log(knobs["tempo"] / p.get("tempo", 1.0))) / 0.03)
        ok = (abs(knobs["pitch_shift_st"] - p.get("pitch_shift_st", 0.0)) <= 0.5 and abs(np.log(knobs["pitch_range"] / p.get("pitch_range", 1.0))) <= 0.1
              and abs(np.log(knobs["tempo"] / p.get("tempo", 1.0))) <= 0.03)
        if ok and d < best_d:
            best, best_d = sid, d
    return best


def candidates(ctx: Ctx) -> tuple[list[str], dict[str, dict], pd.DataFrame, pd.DataFrame]:
    """Candidate edits scored on the test clips: the sweep settings and every RL run's final mean action."""
    sw = ctx.data.sweep
    sw = sw[(sw["kind"] == "edit") & (sw["setting_id"] != "identity")]
    names, knobs = [], {}
    kcols = ["pitch_shift_st", "pitch_range", "tempo", "gain_db", "energy_contour"]
    for sid, g in sw.groupby("setting_id", sort=True):
        names.append(f"sweep:{sid}")
        knobs[f"sweep:{sid}"] = g[kcols].mean().to_dict()
    for run in ctx.runs["run"]:
        f = ctx.frame(run)
        names.append(f"rl:{run}")
        knobs[f"rl:{run}"] = f[f["iter"] == f["iter"].max()][kcols].mean().to_dict()
    return names, knobs, sw, ctx.runs


def cand_matrix(ctx: Ctx, sw: pd.DataFrame, col: str) -> np.ndarray:
    a = sw.pivot(index="setting_id", columns="neutral_clip_id", values=col).sort_index().reindex(columns=ctx.clip_ids).to_numpy(dtype=float)
    b = np.stack([ctx.mat(ctx.runs[ctx.runs["run"] == run], col)[0] for run in ctx.runs["run"]])
    return np.vstack([a, b])


def ensemble_check(ctx: Ctx, val: pd.DataFrame, n_random_splits: int = 200) -> tuple[pd.DataFrame, list[str]]:
    names, knobs, sw, _ = candidates(ctx)
    halves = split_halves(ctx.actors, seed=0)
    status = {(r.model, r.emotion): r.status for r in val.itertuples()}
    lines = [f"ENSEMBLE CHECK ON CACHED CANDIDATES (no new optimisation): {len(names)} candidates = {sum(n.startswith('sweep:') for n in names)} "
             f"sweep settings + {sum(n.startswith('rl:') for n in names)} RL final mean actions (all combinations, seeds, bounds, penalties).",
             f"Actor halves (seed 0): A = {halves[0].tolist()}, B = {halves[1].tolist()}. Select on one half, evaluate on the other, swap, average.",
             "Components are normalised with the train-actor calibration (0 = neutral mean, 1 = acted mean); worst case = minimum.", ""]
    rows = []
    for target in ("angry", "happy", "sad"):
        cal = calibration(ctx, target)
        comp_all = {m: score_col(m, target) for m in (ODY, AUDE, W2V)}
        dropped = [m for m in comp_all if status[(m, target)] == "invalid"]
        comp = {m: c for m, c in comp_all.items() if m not in dropped}
        lines.append(f"{target}: calibration " + "; ".join(f"{NAMES[m]} {c.split('__', 1)[1]} {cal[c][0]:.3f} -> {cal[c][1]:.3f} "
                                                           f"[{status[(m, target)]}]" for m, c in comp_all.items()))
        lines.append(f"{target}: dropped as invalid (1c): {', '.join(NAMES[m] for m in dropped) or 'none'}; "
                     f"ensemble components: {', '.join(NAMES[m] for m in comp) or 'NONE'}")
        norm = {m: (cand_matrix(ctx, sw, c) - cal[c][0]) / (cal[c][1] - cal[c][0]) for m, c in comp_all.items()}
        worst = np.min(np.stack([norm[m] for m in comp]), axis=0) if comp else None
        cj = {j: cand_matrix(ctx, sw, f"{j}__p_{target}") - ctx.neutral(f"{j}__p_{target}")[None, :] for j in (CJ_W, CJ_E)}
        crowd = (cj[CJ_W] + cj[CJ_E]) / 2
        rt_of = {n: match_roundtrip(ctx, knobs[n]) for n in names}
        corr = np.full_like(crowd, np.nan)
        for k, n in enumerate(names):
            if rt_of[n]:
                corr[k] = crowd[k] - ctx.rt_gain(rt_of[n], f"crowd_mean__p_{target}")
        metrics = {"crowd gain (raw)": crowd, "crowd gain (artefact-corrected, approx.)": corr, "crowd w2v2 gain": cj[CJ_W], "crowd e2v gain": cj[CJ_E],
                   "plausibility": cand_matrix(ctx, sw, f"plaus_{target}"), "dUTMOS": cand_matrix(ctx, sw, "d_utmos"),
                   "speaker similarity": cand_matrix(ctx, sw, "spk_sim"),
                   **{f"norm {NAMES[m]}": norm[m] for m in comp_all}}
        if worst is not None:
            metrics["worst-case score"] = worst
        rules = {"worst-case ensemble": worst, "Odyssey alone": norm[ODY], "w2v2 IEMOCAP alone": norm[W2V]}
        if len(comp) == 1:
            lines.append(f"{target}: only one valid component is left, so the 'worst-case ensemble' is that single model.")
        for rule, crit in rules.items():
            if crit is None:
                continue
            res = cross_half_select(crit, ctx.actors, halves, metrics)
            chosen = [names[f["chosen"]] for f in res["folds"]]
            # stability over random half splits
            picks, evals = [], []
            for s in range(1, n_random_splits + 1):
                r = cross_half_select(crit, ctx.actors, split_halves(ctx.actors, seed=s), {"c": crowd})
                picks += [names[f["chosen"]] for f in r["folds"]]
                evals.append(r["mean"]["c"])
            top = pd.Series(picks).value_counts(normalize=True)
            row = {"emotion": target, "selection rule": rule, "chosen (select A -> eval B)": chosen[0], "chosen (select B -> eval A)": chosen[1],
                   "matched round trip": " / ".join(str(rt_of[c]) for c in chosen), **res["mean"],
                   "crowd gain over 200 random splits (mean)": float(np.mean(evals)), "crowd gain over 200 random splits (sd)": float(np.std(evals)),
                   "most frequent choice (200 splits)": f"{top.index[0]} ({top.iloc[0]:.0%})"}
            for c in dict.fromkeys(chosen):
                k = knobs[c]
                lines.append(f"  {target} / {rule}: {c}  knobs: pitch {k['pitch_shift_st']:+.2f} st, range x{k['pitch_range']:.2f}, tempo x{k['tempo']:.2f}, "
                             f"gain {k['gain_db']:+.1f} dB, energy contour x{k['energy_contour']:.2f}")
            rows.append(row)
        lines.append("")
    t = pd.DataFrame(rows)
    ctx.save(t, "ensemble_comparison.csv")
    lines.append("Artefact-corrected crowd gain = raw gain minus the gain of the cached loudness-matched round trip with the same PSOLA knobs\n"
                 "(within 0.5 st / 10% range / 3% tempo); n/a when no such round trip is cached. For RL seeds 1-2 the seed-0 round trip is used.")
    (ctx.out / "ensemble_details.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return t, lines


# ------------------------------------------------------------------------------------------------ 2
def judge_stress_analysis(ctx: Ctx | None = None) -> dict[str, pd.DataFrame] | None:
    paths = load_paths()
    out = paths.results / "final" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    man_path = rl_work_dir() / "judge_stress" / "manifest.parquet"
    shards = paths.results / "judge_stress" / "shards"
    if not man_path.is_file():
        print("judge stress test: no manifest (run scripts/judge_stress.py render)")
        return None
    df = pd.read_parquet(man_path)
    for s in ("w2v2_heads", "e2v_heads", "audeering", "odyssey"):
        part = ShardStore(shards / s).read()
        if len(part) < len(df):
            print(f"judge stress test: {s} has {len(part)}/{len(df)} items; not analysed yet")
            return None
        df = df.merge(part, on="item_id", how="left")
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet", columns=["clip_id", "aud_majority"])
    df = df.merge(meta, on="clip_id", how="left")
    df["intended"], df["crowd"] = df["emotion"].map(CODE_EMO), df["aud_majority"].map(crowd_label)
    df[f"{AUDE}__low_arousal"] = 1 - df[f"{AUDE}__arousal"]
    clips = sorted(df["clip_id"].unique())
    orig = df[df["setting_id"] == "orig"].set_index("clip_id").loc[clips]
    bs = ClusterBootstrap(orig["actor_id"].to_numpy(), N_BOOT, seed=4)
    intended, crowd = orig["intended"].to_numpy(), orig["crowd"].to_numpy()
    cat = [CJ_W, CJ_E, ODY, W2V, E2V]

    def probs(g: pd.DataFrame, m: str) -> np.ndarray:
        return g[[f"{m}__p_{t}" for t in TARGETS4]].to_numpy(dtype=float)

    def preds(p: np.ndarray) -> np.ndarray:
        return np.array(TARGETS4)[p.argmax(axis=1)]

    # size of each round trip: nominal knob value, and the F1 naturalness loss on the neutral clips (a common axis)
    f1 = pd.read_csv(paths.results / "roundtrip_matched" / "roundtrip_table.csv", index_col=0)
    sets = [s for s in df["setting_id"].unique() if s != "orig"]
    fam = lambda s: "resynth" if s == "resynth" else next((k for k in ("pitch", "range", "tempo") if s.startswith(f"rt_{k}")), "combination")  # noqa: E731
    acc_rows, conf_rows, grow_rows = [], [], []
    o_pred = {m: preds(probs(orig, m)) for m in cat}
    for sid in ["orig", *sets]:
        g = df[df["setting_id"] == sid].set_index("clip_id").loc[clips]
        size = {"setting": sid, "family": "unprocessed" if sid == "orig" else fam(sid),
                "F1 dUTMOS (neutral clips)": float(f1.loc[sid, "dUTMOS"]) if sid in f1.index else (0.0 if sid == "orig" else np.nan),
                "F1 speaker similarity": float(f1.loc[sid, "spk_sim"]) if sid in f1.index else (1.0 if sid == "orig" else np.nan)}
        grow = dict(size)
        for m in cat:
            p, po = probs(g, m), probs(orig, m)
            pr = preds(p)
            for ref, lab in (("intended", intended), ("crowd", crowd)):
                cm, co = class_metrics(bs, pr, lab), class_metrics(bs, o_pred[m], lab)
                has = np.array([x is not None for x in lab]) if ref == "crowd" else np.ones(len(lab), bool)
                wa = bs.ratio(((pr == lab) & has).astype(float), has.astype(float))
                wo = bs.ratio(((o_pred[m] == lab) & has).astype(float), has.astype(float))
                row = {**size, "recognizer": NAMES[m], "role": ROLE[m], "labels": ref, "UA": cm["UA"].point, "UA_lo": cm["UA"].ci()[0],
                       "UA_hi": cm["UA"].ci()[1], "accuracy": wa.point, "accuracy_lo": wa.ci()[0], "accuracy_hi": wa.ci()[1]}
                if sid != "orig":
                    d, dw = cm["UA"] - co["UA"], wa - wo
                    row.update(dUA=d.point, dUA_lo=d.ci()[0], dUA_hi=d.ci()[1], dAccuracy=dw.point, dAccuracy_lo=dw.ci()[0], dAccuracy_hi=dw.ci()[1])
                    for c in TARGETS4:
                        dc = cm[c] - co[c]
                        row[f"dRecall_{c}"], row[f"dRecall_{c}_lo"], row[f"dRecall_{c}_hi"] = dc.point, *dc.ci()
                    if ref == "intended":
                        grow[f"dUA {NAMES[m]}"] = d.point
                acc_rows.append(row)
            if sid != "orig":
                for true in TARGETS4:  # change of the mean predicted distribution and of the predicted-label shares, per intended class
                    mask = intended == true
                    row = {**size, "recognizer": NAMES[m], "role": ROLE[m], "intended": true, "n": int(mask.sum())}
                    for j, c in enumerate(TARGETS4):
                        d = bs.mean(np.where(mask, p[:, j] - po[:, j], np.nan))
                        row[f"d_p_{c}"], row[f"d_p_{c}_lo"], row[f"d_p_{c}_hi"] = d.point, *d.ci()
                        row[f"d_predicted_{c}_share"] = float(np.mean(pr[mask] == c) - np.mean(o_pred[m][mask] == c))
                    conf_rows.append(row)
                d = bs.mean(p[:, 3] - po[:, 3])
                grow[f"d p(sad) {NAMES[m]}"] = d.point
                d = bs.mean(np.where(intended != "sad", p[:, 3] - po[:, 3], np.nan))
                grow[f"d p(sad), non-sad clips, {NAMES[m]}"] = d.point
        if sid != "orig":
            for true in TARGETS4:
                mask = intended == true
                row = {**size, "recognizer": NAMES[AUDE], "role": ROLE[AUDE], "intended": true, "n": int(mask.sum())}
                for dim in ("arousal", "valence", "dominance"):
                    d = bs.mean(np.where(mask, g[f"{AUDE}__{dim}"].to_numpy() - orig[f"{AUDE}__{dim}"].to_numpy(), np.nan))
                    row[f"d_{dim}"], row[f"d_{dim}_lo"], row[f"d_{dim}_hi"] = d.point, *d.ci()
                conf_rows.append(row)
            grow["d arousal audeering"] = float(np.mean(g[f"{AUDE}__arousal"].to_numpy() - orig[f"{AUDE}__arousal"].to_numpy()))
            grow_rows.append(grow)
    acc, conf, grow = pd.DataFrame(acc_rows), pd.DataFrame(conf_rows), pd.DataFrame(grow_rows)
    sev = -grow["F1 dUTMOS (neutral clips)"]
    from scipy.stats import spearmanr

    rho = {c: float(spearmanr(sev, grow[c]).statistic) for c in grow.columns if c.startswith(("d p(sad)", "dUA", "d arousal"))}
    for name, t in (("judge_stress_accuracy.csv", acc), ("judge_stress_confusion.csv", conf), ("judge_stress_growth.csv", grow)):
        t.to_csv(out / name, index=False, float_format="%.4f")
    pd.Series(rho, name="spearman_rho_vs_naturalness_loss").rename_axis("quantity").reset_index().to_csv(
        out / "judge_stress_growth_spearman.csv", index=False, float_format="%.3f")
    return {"accuracy": acc, "confusion": conf, "growth": grow, "rho": pd.Series(rho)}


# ------------------------------------------------------------------------------------------------ 1h
def contamination_doc(ctx: Ctx) -> str:
    card = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "iic" / "emotion2vec_plus_base" / "README.md"
    lines = ["# emotion2vec+ fine-tuning data: what is documented locally (1h)", ""]
    if card.is_file():
        text = card.read_text(encoding="utf-8").splitlines()
        hits = [(i + 1, ln.strip()) for i, ln in enumerate(text) if any(k in ln for k in ("EmoBox", "emotion2vec+ base|", "emotion2vec+ seed|", "伪标注", "四万小时"))]
        lines += [f"Local model card: `{card}`", "", "Relevant lines (verbatim, with line numbers):", ""]
        lines += [f"- L{i}: `{ln}`" for i, ln in hits]
    else:
        lines.append(f"Local model card not found at `{card}`.")
    (ctx.out / "contamination_documentation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


SECTIONS = ("headline", "validity", "gap", "roundtrip", "mass", "tempo", "contamination", "ensemble", "stress")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=SECTIONS, default=list(SECTIONS))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ctx = Ctx()
    print(f"loaded: {len(ctx.clip_ids)} clips, {len(np.unique(ctx.actors))} actors, {len(np.unique(ctx.sentences))} sentences, "
          f"{len(ctx.runs)} runs; output {ctx.out}", flush=True)
    val = None
    if {"validity", "ensemble", "gap"} & set(args.only):
        val = validity(ctx)
        print("\nVALIDITY (1c)\n", val.drop(columns=["model", "gap", "gap_lo", "gap_hi", "auroc"]).to_string(index=False), flush=True)
    if "headline" in args.only:
        h = headline(ctx)
        print(f"\nHEADLINE (1a): {len(h)} rows -> headline_clustered.csv", flush=True)
    if "gap" in args.only:
        g, s = gap_and_transfer(ctx, val)
        print("\nGAP-NORMALISED (1b)\n", g[["combo", "recognizer", "relation", "mean_gap_neutral_to_acted", "gain_estimate", "gain_ci_lo", "gain_ci_hi",
                                            "normalized", "norm_ratio_of_means"]].round(3).to_string(index=False))
        print("\nTRANSFER BY ORIGIN (1f)\n", s.round(3).to_string(index=False), flush=True)
    if "roundtrip" in args.only:
        print("\nROUND-TRIP CORRECTED (1d)\n", roundtrip_corrected(ctx).round(3).to_string(index=False), flush=True)
    if "mass" in args.only:
        ck, con = angry_mass(ctx)
        print("\nANGRY MASS (1e), checkpoints\n", ck[["bounds", "iter", "edit_magnitude", "Odyssey p(angry)", "judge", "p_neutral", "p_happy", "p_angry", "p_sad"]]
              .round(3).to_string(index=False))
        print("\ncontrasts\n", con.round(4).to_string(index=False), flush=True)
    if "tempo" in args.only:
        tempo(ctx)
        print("\n" + (ctx.out / "tempo_summary.txt").read_text(encoding="utf-8"), flush=True)
    if "contamination" in args.only:
        print("\n" + contamination_doc(ctx), flush=True)
    if "ensemble" in args.only:
        t, lines = ensemble_check(ctx, val)
        print("\n" + "\n".join(lines))
        print(t.round(3).T.to_string(), flush=True)
    if "stress" in args.only:
        r = judge_stress_analysis(ctx)
        if r:
            a = r["accuracy"]
            print("\nJUDGE STRESS: UA vs intended\n", a[a["labels"] == "intended"].pivot(index="setting", columns="recognizer", values="UA").round(3).to_string())
            print("\ngrowth\n", r["growth"].round(3).T.to_string(), "\n\nSpearman vs naturalness loss\n", r["rho"].round(2).to_string(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
