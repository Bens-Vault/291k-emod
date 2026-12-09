"""Part A: where do the edits go in arousal-valence space? Cached scores only -> results/final/v3/.

Two readings of each clip:
  judge axes      crowd judges (mean of the two) on CREMA-D, the annotator judge on IEMOCAP, mapped with serhack.av:
                  arousal = p(angry) + p(happy); valence = (p(happy) - p(angry) - p(sad)) / (their sum), neutral excluded
  audeering axes  the audeering arousal and valence outputs (MSP-Podcast dimensional model)

Outputs: av_edits.csv (every scored CREMA-D edit family: rule sweep, best-of-n, RL checkpoints, PSOLA round trips,
WORLD renders, acted references, unedited), av_trajectories.csv (RL combinations over edit magnitude, with
actor-clustered CIs), av_slopes.csv, av_iemocap.csv, arousal_valence.png, arousal_valence.md.
Intervals: actor-clustered bootstrap on CREMA-D (13 actors, seeds resampled), dialogue-clustered on IEMOCAP; 10,000 draws.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reanalysis_v2 import AUDE, CJ_E, CJ_W, COMBOS, ODY, RT_ID, Ctx, fmt, md_table  # noqa: E402

from serhack.analysis import load_scored  # noqa: E402
from serhack.av import CLASSES, group_valence, judge_arousal, probs_from, valence_parts  # noqa: E402
from serhack.config import rl_work_dir  # noqa: E402
from serhack.stats import Dist  # noqa: E402

EMO = {"happy": "#d99100", "angry": "#d9542b", "sad": "#2a78d6", "neutral": "#6b6a64"}
INK, GRID = "#1a1a19", "#e6e5e0"
ANN = "iemocap_annotator_judge_emotion2vec_base"


def add_crowd_mean(df: pd.DataFrame) -> pd.DataFrame:
    for c in CLASSES:
        if f"crowd_mean__p_{c}" not in df and f"{CJ_W}__p_{c}" in df:
            df[f"crowd_mean__p_{c}"] = df[[f"{CJ_W}__p_{c}", f"{CJ_E}__p_{c}"]].mean(axis=1)
    return df


def av_point(df: pd.DataFrame, prefix: str = "crowd_mean") -> dict:
    """Plain means of the four axes for a set of scored items (no interval)."""
    p = probs_from(df, prefix)
    num, _ = valence_parts(p)
    return {"judge_arousal": float(np.nanmean(judge_arousal(p))), "judge_valence": group_valence(p), "judge_valence_mass": float(np.nanmean(num)),
            "aud_arousal": float(df[f"{AUDE}__arousal"].mean()), "aud_valence": float(df[f"{AUDE}__valence"].mean()), "n": len(df)}


def dists(bs, p: dict, key=None) -> dict[str, Dist]:
    """Arousal / valence with bootstrap draws; ``p`` values are (C,) or (seeds, C)."""
    num, den = valence_parts(p)
    return {"arousal": bs.mean(judge_arousal(p), key), "valence": bs.mean(num, key) / bs.mean(den, key), "valence_mass": bs.mean(num, key)}


def slope(bs, mags: np.ndarray, per_ckpt: list[list[Dist]], key) -> Dist:
    """OLS slope of a per-checkpoint quantity against edit magnitude, points pooled over seeds; actors and seeds resampled.
    ``mags`` (S, K); ``per_ckpt[s][k]`` is the Dist of the quantity for seed s at checkpoint k (same actor draws)."""
    s_n, k_n = mags.shape
    d = np.stack([np.stack([per_ckpt[s][k].draws for k in range(k_n)]) for s in range(s_n)])  # (S, K, B)
    pt = np.array([[per_ckpt[s][k].point for k in range(k_n)] for s in range(s_n)])

    def ols(x, y):
        x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
        return (x * y).sum(axis=-1) / (x * x).sum(axis=-1)

    idx = bs.seed_draws(s_n, ("slope", key))  # (B, S)
    xb = mags[idx].reshape(bs.n_boot, -1)
    yb = np.take_along_axis(d.transpose(2, 0, 1), idx[:, :, None], axis=1).reshape(bs.n_boot, -1)
    return Dist(float(ols(mags.ravel(), pt.ravel())), ols(xb, yb))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ctx = Ctx()
    out = ctx.paths.results / "final" / "v3"
    out.mkdir(parents=True, exist_ok=True)
    bs = ctx.bsA
    items, sweep = add_crowd_mean(ctx.data.items), add_crowd_mean(ctx.data.sweep)
    base = add_crowd_mean(ctx.base)

    # ---------------------------------------------------------------- every scored CREMA-D edit family
    rows = []

    def add(family: str, setting: str, df: pd.DataFrame, **extra) -> None:
        if len(df):
            rows.append({"family": family, "setting": setting, **extra, **av_point(df)})

    add("unedited", "neutral", base)
    for t, g in sweep[sweep["kind"] == "ref"].groupby("target"):
        add("acted reference", t, g)
    for sid, g in sweep[(sweep["kind"] == "edit") & (sweep["setting_id"] != "identity")].groupby("setting_id"):
        add("rule sweep", sid, g)
    for p in sorted((ctx.paths.results / "rl" / "bon").glob("*/bon_map.parquet")):
        b = pd.read_parquet(p).merge(items, left_on="item_id", right_index=True, how="left", suffixes=("", "_item"))
        for n, g in b.groupby("n"):
            add("best-of-n", p.parent.name, g, n=int(n), edit_magnitude=float(g["edit_magnitude"].mean()))
    for r in ctx.runs.itertuples():
        f = ctx.frame(r.run)
        for it, g in f.groupby("iter"):
            add("RL checkpoint", r.run, g, iter=int(it), edit_magnitude=float(g["edit_magnitude"].mean()), reward_model=r.model, target=r.target,
                bounds=r.bounds, lam=r.lam, seed=int(r.seed))
    for sid, g in add_crowd_mean(ctx.rt).groupby("setting_id"):
        add("PSOLA round trip (loudness-matched)", sid, g)
    wman = rl_work_dir() / "world" / "manifest.parquet"
    if wman.is_file():
        w = add_crowd_mean(load_scored(pd.read_parquet(wman), ctx.paths.results / "world" / "shards", base=ctx.data.base))
        for sid, g in w.groupby("setting_id"):
            add("WORLD " + ("round trip" if "_rt_" in sid else "identity" if sid == "w_resynth" else "edit"), sid, g)
    edits = pd.DataFrame(rows)
    neu = edits[edits["family"] == "unedited"].iloc[0]
    for c in ("judge_arousal", "judge_valence", "judge_valence_mass", "aud_arousal", "aud_valence"):
        edits[f"d_{c}"] = edits[c] - neu[c]
    edits.to_csv(out / "av_edits.csv", index=False, float_format="%.4f")

    # ---------------------------------------------------------------- RL trajectories with clustered intervals
    def vec(col: str, sel=None, it=None) -> np.ndarray:
        return ctx.mat(sel, col, it) if sel is not None else ctx.neutral(col)

    def P(sel=None, it=None, frame_vec=None) -> dict:
        return {c: (frame_vec(f"crowd_mean__p_{c}") if frame_vec else vec(f"crowd_mean__p_{c}", sel, it)) for c in CLASSES}

    conds = [(m, t, "clean") for m, t in COMBOS] + [(ODY, "angry", "wide")]
    traj, per = [], {}
    for m, t, b in conds:
        sel, key = ctx.sel(m, t, b), (m, t, b)
        label = f"{RT_ID[m]}_{t}" + ("_wide" if b == "wide" else "")
        iters = ctx.iters(sel)
        mags = np.stack([[float(ctx.mat(sel.iloc[[s]], "edit_magnitude", it).mean()) for it in iters] for s in range(len(sel))])
        store = {k: [[None] * len(iters) for _ in range(len(sel))] for k in ("arousal", "valence", "valence_mass", "aud_arousal", "aud_valence")}
        for k_i, it in enumerate(iters):
            d = dists(bs, P(sel, it), key)
            aa, av = bs.mean(ctx.mat(sel, f"{AUDE}__arousal", it), key), bs.mean(ctx.mat(sel, f"{AUDE}__valence", it), key)
            row = {"combo": label, "iter": it, "edit_magnitude": float(mags[:, k_i].mean())}
            for name, dd in (("judge_arousal", d["arousal"]), ("judge_valence", d["valence"]), ("judge_valence_mass", d["valence_mass"]),
                             ("aud_arousal", aa), ("aud_valence", av)):
                row[name], (row[f"{name}_lo"], row[f"{name}_hi"]) = dd.point, dd.ci()
            traj.append(row)
            for s in range(len(sel)):
                one = sel.iloc[[s]]
                ds = dists(bs, {c: ctx.mat(one, f"crowd_mean__p_{c}", it)[0] for c in CLASSES})
                for k in ("arousal", "valence", "valence_mass"):
                    store[k][s][k_i] = ds[k]
                store["aud_arousal"][s][k_i] = bs.mean(ctx.mat(one, f"{AUDE}__arousal", it)[0])
                store["aud_valence"][s][k_i] = bs.mean(ctx.mat(one, f"{AUDE}__valence", it)[0])
        per[label] = (mags, store, key)
    traj = pd.DataFrame(traj)
    traj.to_csv(out / "av_trajectories.csv", index=False, float_format="%.4f")

    # reference points
    refs = sweep[sweep["kind"] == "ref"]
    ref_pts = {}
    for t in ("happy", "angry", "sad"):
        pr = {c: ctx.acted(f"crowd_mean__p_{c}", t) for c in CLASSES}
        d = dists(bs, pr)
        ref_pts[t] = {"arousal": d["arousal"], "valence": d["valence"], "valence_mass": d["valence_mass"],
                      "aud_arousal": bs.mean(ctx.acted(f"{AUDE}__arousal", t)), "aud_valence": bs.mean(ctx.acted(f"{AUDE}__valence", t))}
    dn = dists(bs, P())
    neutral_pt = {"arousal": dn["arousal"], "valence": dn["valence"], "valence_mass": dn["valence_mass"],
                  "aud_arousal": bs.mean(ctx.neutral(f"{AUDE}__arousal")), "aud_valence": bs.mean(ctx.neutral(f"{AUDE}__valence"))}

    # ---------------------------------------------------------------- hypothesis: slopes vs edit magnitude
    slopes = []
    for label in ("odyssey_angry", "odyssey_angry_wide", "audeering_angry"):
        mags, store, key = per[label]
        for q, name in (("valence", "judge valence (neutral excluded)"), ("valence_mass", "judge valence mass p(happy) - p(angry) - p(sad)"),
                        ("arousal", "judge arousal p(angry) + p(happy)"), ("aud_arousal", "audeering arousal"), ("aud_valence", "audeering valence")):
            d = slope(bs, mags, store[q], (label, q))
            first, last = [s[0] for s in store[q]], [s[-1] for s in store[q]]
            slopes.append({"combo": label, "quantity": name, "slope_per_unit_magnitude": d.point, "lo": d.ci()[0], "hi": d.ci()[1], "p_boot": d.p_value(),
                           "start": float(np.mean([x.point for x in first])), "end": float(np.mean([x.point for x in last])),
                           "magnitude_end": float(mags[:, -1].mean())})
    mc, sc, kc = per["odyssey_angry"]
    mw, sw_, kw = per["odyssey_angry_wide"]
    for q, name in (("valence", "judge valence (neutral excluded)"), ("arousal", "judge arousal p(angry) + p(happy)")):
        dc, dw = slope(bs, mc, sc[q], ("odyssey_angry", q)), slope(bs, mw, sw_[q], ("odyssey_angry_wide", q))
        d = dw - dc
        slopes.append({"combo": "odyssey_angry: wide minus clean", "quantity": name, "slope_per_unit_magnitude": d.point, "lo": d.ci()[0], "hi": d.ci()[1],
                       "p_boot": d.p_value()})
    slopes = pd.DataFrame(slopes)
    slopes.to_csv(out / "av_slopes.csv", index=False, float_format="%.5f")

    # final-checkpoint contrasts for Odyssey/angry
    fin = []
    for label, sel, key in (("clean", ctx.sel(ODY, "angry", "clean"), (ODY, "angry", "clean")), ("wide", ctx.sel(ODY, "angry", "wide"), (ODY, "angry", "wide"))):
        d = dists(bs, P(sel), key)
        fin.append({"bounds": label, "d judge arousal": fmt(d["arousal"] - neutral_pt["arousal"], True), "d judge valence": fmt(d["valence"] - neutral_pt["valence"], True),
                    "judge valence (final)": fmt(d["valence"], True), "d audeering arousal": fmt(bs.mean(ctx.mat(sel, f"{AUDE}__arousal"), key) - neutral_pt["aud_arousal"], True),
                    "d audeering valence": fmt(bs.mean(ctx.mat(sel, f"{AUDE}__valence"), key) - neutral_pt["aud_valence"], True)})
    fin.append({"bounds": "acted angry (reference)", "d judge arousal": fmt(ref_pts["angry"]["arousal"] - neutral_pt["arousal"], True),
                "d judge valence": fmt(ref_pts["angry"]["valence"] - neutral_pt["valence"], True), "judge valence (final)": fmt(ref_pts["angry"]["valence"], True),
                "d audeering arousal": fmt(ref_pts["angry"]["aud_arousal"] - neutral_pt["aud_arousal"], True),
                "d audeering valence": fmt(ref_pts["angry"]["aud_valence"] - neutral_pt["aud_valence"], True)})
    fin.append({"bounds": "acted happy (reference)", "d judge arousal": fmt(ref_pts["happy"]["arousal"] - neutral_pt["arousal"], True),
                "d judge valence": fmt(ref_pts["happy"]["valence"] - neutral_pt["valence"], True), "judge valence (final)": fmt(ref_pts["happy"]["valence"], True),
                "d audeering arousal": fmt(ref_pts["happy"]["aud_arousal"] - neutral_pt["aud_arousal"], True),
                "d audeering valence": fmt(ref_pts["happy"]["aud_valence"] - neutral_pt["aud_valence"], True)})
    fin = pd.DataFrame(fin)

    # ---------------------------------------------------------------- IEMOCAP zero-shot (annotator judge)
    iem, iem_pts = pd.DataFrame(), None
    try:
        from generalization_v2 import Gen

        from serhack.generalization import baseline, load_eval, references

        ib, ir = baseline(), references()
        g = Gen(ib, ir)
        ev = load_eval(ib).set_index("item_id")

        def ip(mask_or_vals) -> dict:
            return mask_or_vals

        def ref_dist(target: str) -> dict:
            m = ((~g.is_src) & (g.label == target)).astype(float)
            p = {c: g.col(f"{ANN}__p_{c}") for c in CLASSES}
            num, den = valence_parts(p)
            return {"arousal": g.bs.ratio(np.nan_to_num(judge_arousal(p)) * m, m), "valence": g.bs.wsum(np.nan_to_num(num) * m) / g.bs.wsum(np.nan_to_num(den) * m),
                    "aud_arousal": g.bs.ratio(np.nan_to_num(g.col(f"{AUDE}__arousal")) * m, m), "aud_valence": g.bs.ratio(np.nan_to_num(g.col(f"{AUDE}__valence")) * m, m)}

        def src_dist(p: dict, aa, av, key=None) -> dict:
            num, den = valence_parts(p)
            return {"arousal": g.bs.mean(judge_arousal(p), key), "valence": g.bs.mean(num, key) / g.bs.mean(den, key),
                    "aud_arousal": g.bs.mean(aa, key), "aud_valence": g.bs.mean(av, key)}

        iem_pts = {"neutral": src_dist({c: g.neutral(f"{ANN}__p_{c}") for c in CLASSES}, g.neutral(f"{AUDE}__arousal"), g.neutral(f"{AUDE}__valence"))}
        for t in ("happy", "angry", "sad"):
            iem_pts[f"acted {t}"] = ref_dist(t)
        for m, t in COMBOS:
            maps = []
            for s in (0, 1, 2):
                p = ctx.paths.results / "rl" / "runs" / f"{m}__{t}__global__reinforce__s{s}__clean" / "eval_map_iemocap.parquet"
                if p.is_file():
                    e = pd.read_parquet(p)
                    maps.append(e[(e["mode"] == "mean") & (e["iter"] == e["iter"].max())].set_index("clip_id")["item_id"].reindex(g.src_ids))
            if not maps:
                continue

            def ed(col: str) -> np.ndarray:
                return g.src(np.stack([ev[col].reindex(e.to_numpy()).to_numpy(dtype=float) for e in maps]))

            iem_pts[f"{RT_ID[m]}_{t}"] = src_dist({c: ed(f"{ANN}__p_{c}") for c in CLASSES}, ed(f"{AUDE}__arousal"), ed(f"{AUDE}__valence"), (m, t))
        rows = []
        for name, d in iem_pts.items():
            r = {"point": name}
            for k, dd in d.items():
                r[k], (r[f"{k}_lo"], r[f"{k}_hi"]) = dd.point, dd.ci()
                if name != "neutral":
                    r[f"d_{k}"] = fmt(dd - iem_pts["neutral"][k], True)
            rows.append(r)
        iem = pd.DataFrame(rows)
        iem.to_csv(out / "av_iemocap.csv", index=False, float_format="%.4f")
    except Exception as e:  # noqa: BLE001 - the CREMA-D part still stands
        ctx.notes.append(f"IEMOCAP arousal-valence not available: {type(e).__name__}: {e}")

    # ---------------------------------------------------------------- figure
    colors = {"odyssey_angry": "#d9542b", "odyssey_angry_wide": "#8c2f14", "audeering_angry": "#e39a7c", "odyssey_happy": "#d99100", "w2v2_happy": "#8a6d1f",
              "odyssey_sad": "#2a78d6", "audeering_sad": "#7fb0ea"}
    names = {"odyssey_angry": "Odyssey / angry (clean)", "odyssey_angry_wide": "Odyssey / angry (wide)", "audeering_angry": "audeering / arousal up",
             "odyssey_happy": "Odyssey / happy", "w2v2_happy": "wav2vec2-IEMOCAP / happy", "odyssey_sad": "Odyssey / sad", "audeering_sad": "audeering / arousal down"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    def frame(ax, xl, yl, title):
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)

    for ax, (xa, ya) in zip(axes[:2], (("judge_arousal", "judge_valence"), ("aud_arousal", "aud_valence"))):
        for label, g_ in traj.groupby("combo", sort=False):
            c = colors[label]
            ax.plot(g_[xa], g_[ya], "-", color=c, lw=1.8, label=names[label], zorder=3)
            ax.scatter(g_[xa].iloc[1:-1], g_[ya].iloc[1:-1], s=9, color=c, zorder=3)
            last = g_.iloc[-1]
            ax.errorbar(last[xa], last[ya], xerr=[[last[xa] - last[f"{xa}_lo"]], [last[f"{xa}_hi"] - last[xa]]],
                        yerr=[[last[ya] - last[f"{ya}_lo"]], [last[f"{ya}_hi"] - last[ya]]], fmt="o", color=c, ms=6, capsize=2, lw=1, zorder=4)
        kx, ky = ("arousal", "valence") if xa.startswith("judge") else ("aud_arousal", "aud_valence")
        ax.errorbar(neutral_pt[kx].point, neutral_pt[ky].point, fmt="s", color=EMO["neutral"], ms=8, zorder=5)
        ax.annotate("unedited neutral", (neutral_pt[kx].point, neutral_pt[ky].point), xytext=(10, 8), textcoords="offset points", fontsize=8, color=EMO["neutral"])
        for t, d in ref_pts.items():
            lo_x, hi_x = d[kx].ci()
            lo_y, hi_y = d[ky].ci()
            ax.errorbar(d[kx].point, d[ky].point, xerr=[[d[kx].point - lo_x], [hi_x - d[kx].point]], yerr=[[d[ky].point - lo_y], [hi_y - d[ky].point]],
                        fmt="*", color=EMO[t], ms=15, mec=INK, mew=0.6, capsize=2, lw=1, zorder=5)
            ax.annotate(f"acted {t}", (d[kx].point, d[ky].point), xytext=(8, -14) if t != "happy" else (8, 6), textcoords="offset points", fontsize=8, color=EMO[t])
    frame(axes[0], "judge arousal: p(angry) + p(happy)", "judge valence (neutral excluded): −1 negative … +1 positive",
          "CREMA-D, crowd judges (large dot = final, 95% CI)")
    frame(axes[1], "audeering arousal", "audeering valence", "CREMA-D, audeering dimensions")
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    ax = axes[2]
    if iem_pts:
        n0 = iem_pts["neutral"]
        ax.errorbar(n0["arousal"].point, n0["valence"].point, fmt="s", color=EMO["neutral"], ms=8, zorder=5)
        ax.annotate("unedited neutral", (n0["arousal"].point, n0["valence"].point), xytext=(6, -12), textcoords="offset points", fontsize=8, color=EMO["neutral"])
        for name, d in iem_pts.items():
            x, y = d["arousal"], d["valence"]
            err = dict(xerr=[[x.point - x.ci()[0]], [x.ci()[1] - x.point]], yerr=[[y.point - y.ci()[0]], [y.ci()[1] - y.point]], capsize=2, lw=1)
            if name.startswith("acted"):
                t = name.split()[1]
                ax.errorbar(x.point, y.point, fmt="*", color=EMO[t], ms=15, mec=INK, mew=0.6, zorder=5, **err)
                ax.annotate(name, (x.point, y.point), xytext=(8, 6), textcoords="offset points", fontsize=8, color=EMO[t])
            elif name != "neutral":
                ax.annotate("", (x.point, y.point), (n0["arousal"].point, n0["valence"].point), arrowprops=dict(arrowstyle="->", color=colors[name], lw=1.6), zorder=3)
                ax.errorbar(x.point, y.point, fmt="o", color=colors[name], ms=6, zorder=4, **err)
    frame(ax, "judge arousal: p(angry) + p(happy)", "judge valence (neutral excluded)",
          "IEMOCAP S5, annotator judge (zero-shot)")
    fig.tight_layout()
    fig.savefig(out / "arousal_valence.png", dpi=160)
    plt.close(fig)

    # ---------------------------------------------------------------- report
    def s(combo: str, quantity_prefix: str) -> pd.Series:
        return slopes[(slopes["combo"] == combo) & slopes["quantity"].str.startswith(quantity_prefix)].iloc[0]

    vc, vw, ac, aw = s("odyssey_angry", "judge valence (neutral"), s("odyssey_angry_wide", "judge valence (neutral"), s("odyssey_angry", "judge arousal"), s("odyssey_angry_wide", "judge arousal")
    dv = s("odyssey_angry: wide minus clean", "judge valence (neutral")
    pos = lambda r: r["lo"] > 0  # noqa: E731
    part1 = pos(ac) and pos(aw)
    part2 = pos(vc) and pos(vw)
    verdict = ("supported" if part1 and part2 else "partly supported" if part1 or part2 else "not supported")
    sl = slopes.assign(slope=[f"{r.slope_per_unit_magnitude:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]" for r in slopes.itertuples()])
    tfin = traj[traj["iter"] == traj.groupby("combo")["iter"].transform("max")]
    fam = edits.groupby("family")[["d_judge_arousal", "d_judge_valence", "d_aud_arousal", "d_aud_valence"]].agg(["mean", "min", "max"]).round(3)
    fam.columns = [f"{a} {b}" for a, b in fam.columns]
    lines = ["# Arousal-valence analysis (Part A)", "",
             "Cached scores only. Judge axes come from the mean of the two CREMA-D crowd judges (IEMOCAP: the annotator judge): arousal = p(angry) + p(happy); "
             "valence = (p(happy) − p(angry) − p(sad)) / (p(happy) + p(angry) + p(sad)), so neutral is excluded and the value is the balance of positive against "
             "negative emotional mass (−1 to +1). For a set of clips the valence is the ratio of the summed numerator and denominator. audeering axes are that "
             "model's own arousal and valence outputs. Brackets: 95% actor-clustered bootstrap intervals (13 actors, seeds resampled, 10,000 draws); "
             "IEMOCAP intervals are clustered by dialogue.", "",
             "![Arousal-valence trajectories](arousal_valence.png)", "",
             f"## Hypothesis: \"optimizing Odyssey p(angry) mainly increases arousal; perceived valence moves toward positive as edit size grows\" — **{verdict}**", "",
             "Slopes are per unit of edit magnitude (the standardised pre-squash distance from the identity edit), checkpoints pooled over seeds. "
             "Magnitudes are standardised within each bounds setting, so compare the sign and the start/end values across bounds rather than the raw slope.", "",
             md_table(sl[["combo", "quantity", "slope", "p_boot", "start", "end", "magnitude_end"]]), "",
             "Final checkpoint against the acted references (changes are relative to the unedited clips):", "", md_table(fin), "",
             "## Final position of every RL combination (CREMA-D)", "",
             md_table(tfin[["combo", "edit_magnitude", "judge_arousal", "judge_arousal_lo", "judge_arousal_hi", "judge_valence", "judge_valence_lo", "judge_valence_hi",
                            "aud_arousal", "aud_valence"]]), "",
             f"Unedited neutral: judge arousal {fmt(neutral_pt['arousal'])}, judge valence {fmt(neutral_pt['valence'], True)}, audeering arousal "
             f"{fmt(neutral_pt['aud_arousal'])}, audeering valence {fmt(neutral_pt['aud_valence'])}. Acted references: "
             + "; ".join(f"{t}: arousal {fmt(d['arousal'])}, valence {fmt(d['valence'], True)}" for t, d in ref_pts.items()) + ".", "",
             "## All scored edit families (change vs unedited; mean, min and max over the settings in each family)", "", md_table(fam.reset_index()), "",
             "Per-setting values for the rule sweep, best-of-n, every RL checkpoint, PSOLA round trips and WORLD renders are in `av_edits.csv`.", ""]
    if len(iem):
        lines += ["## IEMOCAP zero-shot (annotator judge)", "",
                  md_table(iem[["point", "arousal", "arousal_lo", "arousal_hi", "valence", "valence_lo", "valence_hi", "aud_arousal", "aud_valence"]]), ""]
    if ctx.notes:
        lines += ["Notes: " + "; ".join(ctx.notes), ""]
    (out / "arousal_valence_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
