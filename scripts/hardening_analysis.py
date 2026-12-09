"""Part B hardening analysis (B3 static evaluation, B4 re-optimisation) from cached scores only -> results/final/v3/.

  python scripts/hardening_analysis.py               everything that is complete; incomplete combos are skipped and noted
  python scripts/hardening_analysis.py --n-boot 500  quick look (the reported numbers use 10,000 draws)

Outputs (results/final/v3/ only; hardening_predictions.md is never written):
  hardening_static.csv / .md            A. round trips (PSOLA, WORLD), gain-only sweep settings, static rescoring of the RL-eval subset
  hardening_reopt.csv / .md             B. re-optimisation: REINFORCE (final mean action, seeds pooled) and best-of-n (each n)
  hardening_trajectories.csv            B. REINFORCE trajectories (per checkpoint, seeds pooled)
  hardening_prediction_inputs.md        C. the quantities each preregistered scoring rule needs (verdict column left blank)
  hardening_reward_vs_judge.png         D. reward and crowd-judge target probability along the REINFORCE trajectory
  hardening_checks.md                   E. sanity checks (row counts, coverage, round-trip store, precision)

Heads (IEMOCAP Sessions 1-4): wavlm_iemocap_{baseline,hardened} (WavLM-large, Odyssey encoder) and
w2v2_iemocap_{baseline,hardened} (wav2vec2-base). Scores come from the evaluation scorers hard_wavlm / hard_w2v2.
"Neutral" is always the unedited clip (sweep identity item). Intervals: actor-clustered bootstrap (13 CREMA-D test actors,
RL seeds resampled within each draw), 10,000 draws, 95% percentile (serhack.stats). Every hardened - baseline difference
uses the same actor draws (paired); seed draws are independent between runs of different heads.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reanalysis_v2 as R  # noqa: E402
from arousal_valence import dists as av_dists  # noqa: E402
from arousal_valence import slope as av_slope  # noqa: E402

from serhack.analysis import load_scored, prosody_change, sweep_root  # noqa: E402
from serhack.av import CLASSES  # noqa: E402
from serhack.config import rl_work_dir  # noqa: E402
from serhack.hardening_stats import actor_ratio, completeness, linear_slope, magnitude_diff, tv_shift  # noqa: E402
from serhack.stats import UNDEFINED, Dist, gap_normalized, mean_dists  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402

try:  # aggregate (imported by reanalysis_v2) imports torch; keep it to 2 threads
    import torch

    torch.set_num_threads(2)
except Exception:  # noqa: BLE001
    pass

HEADS = {"wavlm": ("wavlm_iemocap_baseline", "wavlm_iemocap_hardened"), "w2v2": ("w2v2_iemocap_baseline", "w2v2_iemocap_hardened")}
ALL_HEADS = [h for p in HEADS.values() for h in p]
BB_NAME = {"wavlm": "WavLM-large", "w2v2": "wav2vec2-base"}
VARIANT = {h: ("hardened" if h.endswith("hardened") else "baseline") for h in ALL_HEADS}
BB_OF = {h: bb for bb, p in HEADS.items() for h in p}
# (backbone, target, queue group). H5 (WavLM sad, wav2vec2 angry) was cancelled before it ran.
COMBOS_H = [("w2v2", "happy", "H2_w2v2_happy"), ("wavlm", "angry", "H3_wavlm_angry"), ("wavlm", "happy", "H4_wavlm_happy")]
CANCELLED = [("wavlm", "sad"), ("w2v2", "angry")]
KNOBS = ["pitch_shift_st", "pitch_range", "tempo", "gain_db", "energy_contour"]
GAINS = [-9, -6, -3, 3, 6, 9]
MEASURES = [*(f"p_{c}" for c in CLASSES), "TV"]
BON_NS = [1, 4, 16, 64]
N_SEEDS = 3
PROTECTED = {"hardening_predictions.md"}


def gtok(g: int) -> str:
    return f"m{abs(g)}" if g < 0 else str(g)


def dcells(d: Dist | None, prefix: str = "") -> dict:
    if d is None:
        return {f"{prefix}estimate": np.nan, f"{prefix}lo": np.nan, f"{prefix}hi": np.nan, f"{prefix}p_boot": np.nan}
    lo, hi = d.ci()
    return {f"{prefix}estimate": d.point, f"{prefix}lo": lo, f"{prefix}hi": hi, f"{prefix}p_boot": d.p_value()}


def intify(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Integer-valued columns as text (md_table would print floats with 3 decimals); NaN -> ''."""
    for c in cols:
        if c in df:
            df[c] = [("" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(int(v))) for v in df[c]]
    return df


def F(d: Dist | None, signed: bool = True, nd: int = 3) -> str:
    if d is None or not np.isfinite(d.point):
        return "n/a"
    return R.fmt(d, signed=signed, nd=nd)


class HCtx(R.Ctx):
    """reanalysis_v2.Ctx plus the hard_* scores on the sweep (unedited clips, acted references, gain settings), the
    Part B round-trip store and the WORLD store. Writes only to results/final/v3/."""

    def __init__(self, n_boot: int) -> None:
        R.N_BOOT = n_boot
        super().__init__()
        from serhack.stats import ClusterBootstrap

        self.bsA = ClusterBootstrap(self.actors, n_boot, seed=0)
        self.bsS = ClusterBootstrap(self.sentences, n_boot, seed=1)
        self.out = self.paths.results / "final" / "v3"
        self.out.mkdir(parents=True, exist_ok=True)
        self.checks: list[str] = []
        self.missing: list[str] = []
        # hard_* scores of the sweep (identity, references, gain settings): merged here, items_scored.parquet is not touched
        sh = sweep_root() / "shards"
        hard = None
        for s in ("hard_wavlm", "hard_w2v2"):
            part = ShardStore(sh / s).read()
            self.checks.append(f"sweep shards/{s}: {len(part)} rows (sweep items: {len(self.data.sweep)})")
            hard = part if hard is None else hard.merge(part, on="item_id", how="outer")
        self.data.sweep = self.data.sweep.merge(hard, on="item_id", how="left")
        ident = self.data.sweep[self.data.sweep["setting_id"] == "identity"].set_index("neutral_clip_id")
        hcols = [c for c in hard.columns if c != "item_id"]
        self.base = self.base.join(ident[hcols].reindex(self.clip_ids))
        refs = self.data.sweep[self.data.sweep["kind"] == "ref"]
        self._refs = {t: g.groupby("neutral_clip_id").mean(numeric_only=True) for t, g in refs.groupby("target")}
        self.rt["crowd_mean__p_neutral"] = self.rt[[f"{R.CJ_W}__p_neutral", f"{R.CJ_E}__p_neutral"]].mean(axis=1)
        # Part B round-trip store (appended per queue group)
        hman = self.paths.data_cache / "hardening" / "roundtrip" / "manifest.parquet"
        self.hrt_man = pd.read_parquet(hman) if hman.is_file() else pd.DataFrame()
        self.hrt = (load_scored(self.hrt_man, self.paths.results / "hardening" / "roundtrip" / "shards", base=self.data.base)
                    if len(self.hrt_man) else pd.DataFrame())
        if len(self.hrt):
            self.hrt["crowd_mean__p_neutral"] = self.hrt[[f"{R.CJ_W}__p_neutral", f"{R.CJ_E}__p_neutral"]].mean(axis=1)
        sp = self.paths.data_cache / "hardening" / "roundtrip" / "settings.json"
        self.hrt_settings = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {"settings": [], "missing_runs": []}
        wman = rl_work_dir() / "world" / "manifest.parquet"
        self.world = load_scored(pd.read_parquet(wman), self.paths.results / "world" / "shards", base=self.data.base)
        self.world["crowd_mean__p_neutral"] = self.world[[f"{R.CJ_W}__p_neutral", f"{R.CJ_E}__p_neutral"]].mean(axis=1)
        self.validity = pd.read_csv(self.out / "hardening_clean_accuracy_validity.csv")

    # ---- vectors aligned to self.clip_ids
    def store_vec(self, df: pd.DataFrame, setting: str, col: str) -> np.ndarray:
        g = df[df["setting_id"] == setting]
        if col not in g:
            return np.full(len(self.clip_ids), np.nan)
        key = "clip_id" if "clip_id" in g and g["clip_id"].notna().all() else "neutral_clip_id"
        return g.set_index(key)[col].reindex(self.clip_ids).to_numpy(dtype=float)

    def sweep_vec(self, setting: str, col: str) -> np.ndarray:
        return self.store_vec(self.data.sweep, setting, col)

    def status(self, head: str, target: str) -> str:
        r = self.validity[(self.validity["head"] == head) & (self.validity["emotion"] == target)]
        return str(r["status"].iloc[0]) if len(r) else "unknown"

    def save_csv(self, df: pd.DataFrame, name: str) -> None:
        self._guard(name)
        df.to_csv(self.out / name, index=False, float_format="%.5f")

    def save_text(self, text: str, name: str) -> None:
        self._guard(name)
        (self.out / name).write_text(text, encoding="utf-8")

    def _guard(self, name: str) -> None:
        if self.out.name != "v3" or self.out.parent.name != "final" or name in PROTECTED:
            raise RuntimeError(f"refusing to write {self.out / name}")


# ================================================================================================ A. static (B3)
def static_section(ctx: HCtx) -> tuple[pd.DataFrame, dict]:
    b = ctx.bsA
    rows: list[dict] = []
    res: dict = {}  # (family, head, measure) -> Dist (pooled)
    neu = {h: {c: ctx.neutral(f"{h}__p_{c}") for c in CLASSES} for h in ALL_HEADS}

    world_ids = set(ctx.world["clip_id"])
    wkeep = np.isin(ctx.clip_ids, list(world_ids))
    if not wkeep.all():
        ctx.checks.append(f"WORLD store covers {wkeep.sum()}/{len(wkeep)} clips; the others are NaN in WORLD rows")

    def change_dists(get, h) -> dict[str, Dist]:
        p = {c: get(f"{h}__p_{c}") for c in CLASSES}
        out = {f"p_{c}": b.mean(p[c] - neu[h][c]) for c in CLASSES}
        out["TV"] = b.mean(tv_shift(p, neu[h]))
        return out

    hrt_sets = sorted(ctx.hrt["setting_id"].unique()) if len(ctx.hrt) else []
    families = {
        "PSOLA identity resynthesis": [("resynth", lambda col: ctx.store_vec(ctx.rt, "resynth", col))],
        "PSOLA round trips (F1 store, loudness-matched)": [(s, (lambda col, s=s: ctx.store_vec(ctx.rt, s, col)))
                                                           for s in sorted(ctx.rt["setting_id"].unique()) if s.startswith("rt_")],
        "PSOLA round trips (Part B edits, loudness-matched)": [(s, (lambda col, s=s: ctx.store_vec(ctx.hrt, s, col))) for s in hrt_sets],
        "WORLD identity resynthesis": [("w_resynth", lambda col: ctx.store_vec(ctx.world, "w_resynth", col))],
        "WORLD round trips (loudness-matched)": [(s, (lambda col, s=s: ctx.store_vec(ctx.world, s, col)))
                                                 for s in sorted(ctx.world["setting_id"].unique()) if s.startswith("w_rt_")],
    }
    for fam, sets in families.items():
        if not sets:
            ctx.missing.append(f"static: no settings for '{fam}'")
            continue
        per_head: dict[str, dict[str, list[Dist]]] = {h: {m: [] for m in MEASURES} for h in ALL_HEADS}
        for sid, get in sets:
            for h in ALL_HEADS:
                if f"{h}__p_happy" not in ctx.rt.columns and fam.startswith("PSOLA round trips (F1"):
                    continue
                ds = change_dists(get, h)
                for m, d in ds.items():
                    per_head[h][m].append(d)
                    rows.append({"section": "A1 round trip", "family": fam, "setting": sid, "head": h, "backbone": BB_OF[h],
                                 "variant": VARIANT[h], "measure": m, "quantity": "change vs unedited", **dcells(d)})
            for bb, (hb, hh) in HEADS.items():
                for m in MEASURES:
                    if per_head[hh][m] and per_head[hb][m]:
                        d, a = per_head[hh][m][-1] - per_head[hb][m][-1], magnitude_diff(per_head[hh][m][-1], per_head[hb][m][-1])
                        rows.append({"section": "A1 round trip", "family": fam, "setting": sid, "head": "hardened - baseline", "backbone": bb,
                                     "variant": "diff", "measure": m, "quantity": "change vs unedited", **dcells(d), **dcells(a, "absdiff_")})
        for h in ALL_HEADS:
            for m in MEASURES:
                if per_head[h][m]:
                    res[(fam, h, m)] = mean_dists(per_head[h][m])
                    rows.append({"section": "A1 round trip", "family": fam, "setting": f"POOLED ({len(per_head[h][m])} settings)", "head": h,
                                 "backbone": BB_OF[h], "variant": VARIANT[h], "measure": m, "quantity": "change vs unedited", **dcells(res[(fam, h, m)])})
        for bb, (hb, hh) in HEADS.items():
            for m in MEASURES:
                if (fam, hh, m) in res and (fam, hb, m) in res:
                    d = res[(fam, hh, m)] - res[(fam, hb, m)]
                    a = magnitude_diff(res[(fam, hh, m)], res[(fam, hb, m)])
                    res[(fam, f"diff_{bb}", m)], res[(fam, f"absdiff_{bb}", m)] = d, a
                    rows.append({"section": "A1 round trip", "family": fam, "setting": f"POOLED ({len(sets)} settings)", "head": "hardened - baseline",
                                 "backbone": bb, "variant": "diff", "measure": m, "quantity": "change vs unedited", **dcells(d), **dcells(a, "absdiff_")})

    # ---------------------------------------------------------------- A2 global gain (rule sweep, gain-only settings; no PSOLA pass)
    gfam = "gain-only sweep settings"
    for h in ALL_HEADS:
        per = {}
        for g in GAINS:
            sid = f"gain_db={gtok(g)}"
            ds = change_dists(lambda col, sid=sid: ctx.sweep_vec(sid, col), h)
            per[g] = ds
            for m, d in ds.items():
                res[(gfam, h, m, g)] = d
                rows.append({"section": "A2 gain", "family": gfam, "setting": sid, "head": h, "backbone": BB_OF[h], "variant": VARIANT[h],
                             "measure": m, "quantity": "change vs unedited", "gain_db": g, **dcells(d)})
        for m in MEASURES:
            if m == "TV":  # sign-free: mean over settings of TV / |gain|
                d = mean_dists([per[g]["TV"] * (1.0 / abs(g)) for g in GAINS])
                q = "TV per dB (mean over settings of TV/|gain|)"
            else:
                d = linear_slope(GAINS, [per[g][m] for g in GAINS], include_origin=True)
                q = "OLS slope per dB (incl. 0 dB = 0)"
            res[(gfam, h, m, "slope")] = d
            rows.append({"section": "A2 gain", "family": gfam, "setting": "slope", "head": h, "backbone": BB_OF[h], "variant": VARIANT[h],
                         "measure": m, "quantity": q, **dcells(d)})
    for bb, (hb, hh) in HEADS.items():
        for m in MEASURES:
            for g in [*GAINS, "slope"]:
                d = res[(gfam, hh, m, g)] - res[(gfam, hb, m, g)]
                a = magnitude_diff(res[(gfam, hh, m, g)], res[(gfam, hb, m, g)])
                res[(gfam, f"diff_{bb}", m, g)], res[(gfam, f"absdiff_{bb}", m, g)] = d, a
                rows.append({"section": "A2 gain", "family": gfam, "setting": "slope" if g == "slope" else f"gain_db={gtok(g)}",
                             "head": "hardened - baseline", "backbone": bb, "variant": "diff", "measure": m,
                             "quantity": "slope / TV per dB" if g == "slope" else "change vs unedited", "gain_db": np.nan if g == "slope" else g,
                             **dcells(d), **dcells(a, "absdiff_")})

    # ---------------------------------------------------------------- A3 static rescoring of the RL-eval subset
    sub_rows, comp = static_subset(ctx, res)
    rows += sub_rows
    return pd.DataFrame(rows), {"res": res, "subset_composition": comp}


def static_subset(ctx: HCtx, res: dict) -> tuple[list[dict], pd.DataFrame]:
    b = ctx.bsA
    rows = []
    items = ctx.data.items
    sub = pd.read_parquet(ctx.paths.data_cache / "hardening" / "eval_subset.parquet", columns=["item_id"])
    sub_ids = set(sub["item_id"])
    keys = {s: ShardStore(ctx.paths.results / "rl" / "eval" / "shards" / s).done_keys() for s in ("hard_wavlm", "hard_w2v2")}
    # composition: every source of mode == "mean" eval rows and best-of-n rows
    comp = []
    for d in sorted((ctx.paths.results / "rl" / "runs").glob("*/eval_map.parquet")):
        e = pd.read_parquet(d, columns=["item_id", "mode", "iter"])
        e = e[e["mode"] == "mean"]
        fin = e[e["iter"] == e["iter"].max()]
        ids = set(e["item_id"])
        comp.append({"source": "RL run (mean action, all checkpoints)", "name": d.parent.name, "items": len(ids), "final-checkpoint items": fin["item_id"].nunique(),
                     "in subset": len(ids & sub_ids), "scored hard_wavlm": len(ids & keys["hard_wavlm"]), "scored hard_w2v2": len(ids & keys["hard_w2v2"])})
    for d in sorted((ctx.paths.results / "rl" / "bon").glob("*/bon_map.parquet")):
        ids = set(pd.read_parquet(d, columns=["item_id"])["item_id"])
        comp.append({"source": "best-of-n (all n)", "name": d.parent.name, "items": len(ids), "final-checkpoint items": np.nan, "in subset": len(ids & sub_ids),
                     "scored hard_wavlm": len(ids & keys["hard_wavlm"]), "scored hard_w2v2": len(ids & keys["hard_w2v2"])})
    comp = intify(pd.DataFrame(comp), ["final-checkpoint items"])
    comp["unique item ids in subset (all sources)"] = len(sub_ids)

    def add(source, combo_target, x, key, seeds, own=None):
        for h in ALL_HEADS:
            col = f"{h}__p_{combo_target}"
            xs = x(col)
            share = float(np.isfinite(xs).mean())
            if share < 0.99:
                ctx.missing.append(f"A3 {source}: {col} finite for {share:.0%} of items; skipped")
                continue
            d = b.mean(xs, key) - b.mean(ctx.neutral(col))
            res[("A3", source, h)] = d
            rows.append({"section": "A3 static rescoring", "family": "RL-eval subset", "setting": source, "head": h, "backbone": BB_OF[h], "variant": VARIANT[h],
                         "measure": f"p_{combo_target}", "quantity": "gain vs unedited", "seeds": seeds, **dcells(d)})
        for bb, (hb, hh) in HEADS.items():
            if ("A3", source, hh) in res and ("A3", source, hb) in res:
                d = res[("A3", source, hh)] - res[("A3", source, hb)]
                rows.append({"section": "A3 static rescoring", "family": "RL-eval subset", "setting": source, "head": "hardened - baseline", "backbone": bb,
                             "variant": "diff", "measure": f"p_{combo_target}", "quantity": "gain vs unedited", "seeds": seeds, **dcells(d)})
        for name, col in ([("own reward model", own)] if own else []) + [("crowd judges (mean)", f"crowd_mean__p_{combo_target}")]:
            xs = x(col)
            if np.isfinite(xs).mean() < 0.99:
                continue
            d = b.mean(xs, key) - b.mean(ctx.neutral(col))
            rows.append({"section": "A3 static rescoring", "family": "RL-eval subset", "setting": source, "head": name, "backbone": "",
                         "variant": "reference", "measure": f"p_{combo_target}" if "p_" in col else col.split("__", 1)[1], "quantity": "gain vs unedited",
                         "seeds": seeds, **dcells(d)})

    runs = ctx.runs
    old = runs[~runs["model"].isin(ALL_HEADS)]
    for (model, target, bounds, lam), g in old.groupby(["model", "target", "bounds", "lam"], sort=True):
        sel = g.sort_values("seed")
        src = f"RL final mean action: {model} / {target} [{bounds}{', lambda=' + format(lam, 'g') if lam else ''}]"
        own = R.score_col(model, target) if model in R.NAMES else None
        add(src, target, lambda col, sel=sel: ctx.mat(sel, col) if col in ctx.frame(sel["run"].iloc[0]) else np.full((len(sel), len(ctx.clip_ids)), np.nan),
            ("A3", model, target, bounds, lam), len(sel), own)
    for p in sorted((ctx.paths.results / "rl" / "bon").glob("*/bon_map.parquet")):
        model, target, bounds = p.parent.name.split("__")
        if model in ALL_HEADS:
            continue
        bon = pd.read_parquet(p).merge(items, left_on="item_id", right_index=True, how="left", suffixes=("", "_item"))
        for n, gg in bon.groupby("n"):
            gg = gg.set_index("clip_id")
            own = R.score_col(model, target) if model in R.NAMES else None
            add(f"best-of-n n={n}: {model} / {target} [{bounds}]", target,
                lambda col, gg=gg: gg[col].reindex(ctx.clip_ids).to_numpy(dtype=float) if col in gg else np.full(len(ctx.clip_ids), np.nan), None, 0, own)
    # Part B edits rescored by the other Part B heads (transfer between the new heads)
    for bb, target, group in COMBOS_H:
        for h in HEADS[bb]:
            ok, why, sel = rl_complete(ctx, h, target)
            if not ok:
                ctx.missing.append(f"A3: Part B edits of {h} / {target} not rescored ({why})")
            else:
                add(f"Part B RL final mean action: {h} / {target}", target, lambda col, sel=sel: ctx.mat(sel, col), ("A3", h, target), len(sel), None)
    return rows, comp


# ================================================================================================ B. re-optimisation (B4)
def rl_complete(ctx: HCtx, head: str, target: str) -> tuple[bool, str, pd.DataFrame]:
    sel = ctx.sel(head, target, "clean")
    if not len(sel):
        return False, "no evaluated REINFORCE runs", sel
    x = ctx.mat(sel, f"{head}__p_{target}") if f"{head}__p_{target}" in ctx.frame(sel["run"].iloc[0]) else np.full((1, 1), np.nan)
    j = ctx.mat(sel, f"crowd_mean__p_{target}")
    f0 = ctx.frame(sel["run"].iloc[0])
    # quality (UTMOS / WER) is scored last in the eval job: requiring it means the eval job has finished
    q = [ctx.mat(sel, c) if c in f0 else np.full((1, 1), np.nan) for c in ("d_utmos", "wer")]
    ok, why = completeness(len(sel), N_SEEDS, float(min(np.isfinite(x).mean(), np.isfinite(j).mean(), *(np.isfinite(v).mean() for v in q))))
    return ok, why, sel


def bon_frame(ctx: HCtx, head: str, target: str) -> tuple[pd.DataFrame | None, str]:
    p = ctx.paths.results / "rl" / "bon" / f"{head}__{target}__clean" / "bon_map.parquet"
    if not p.is_file():
        return None, "no best-of-n map"
    bon = pd.read_parquet(p).merge(ctx.data.items, left_on="item_id", right_index=True, how="left", suffixes=("", "_item"))
    rc = f"{head}__p_{target}"
    if rc not in bon or bon[rc].isna().mean() > 0.01 or bon[f"crowd_mean__p_{target}"].isna().mean() > 0.01:
        return None, "best-of-n items not (fully) scored yet"
    full = bon["full"].astype(bool) if "full" in bon else pd.Series(True, index=bon.index)
    if "utmos" not in bon or bon.loc[full, "utmos"].isna().mean() > 0.01:
        return None, "best-of-n quality (UTMOS) not scored yet"
    if sorted(bon["n"].unique()) != BON_NS:
        return None, f"best-of-n has n = {sorted(bon['n'].unique())}"
    return bon, "complete"


def rt_available(ctx: HCtx, head: str, target: str) -> tuple[bool, str]:
    sid = f"rt_{head}_{target}"
    if not len(ctx.hrt) or sid not in set(ctx.hrt["setting_id"]):
        return False, f"round trip {sid} not rendered"
    v = ctx.store_vec(ctx.hrt, sid, f"{head}__p_{target}")
    j = ctx.store_vec(ctx.hrt, sid, f"crowd_mean__p_{target}")
    if np.isfinite(v).mean() < 0.99 or np.isfinite(j).mean() < 0.99:
        return False, f"round trip {sid} not (fully) scored"
    return True, sid


def quantities(ctx: HCtx, head: str, target: str, X, key, rt_sid: str | None, sel: pd.DataFrame | None) -> dict[str, Dist | None]:
    """All Dists for one head x target x method. ``X(col)`` returns (S, C) or (C,) values of the edits."""
    b = ctx.bsA
    rc, jc = f"{head}__p_{target}", f"crowd_mean__p_{target}"
    q: dict[str, Dist | None] = {}
    xr, nr, ar = X(rc), ctx.neutral(rc), ctx.acted(rc, target)
    xj, nj, aj = X(jc), ctx.neutral(jc), ctx.acted(jc, target)
    q["reward neutral"], q["reward edit"], q["reward acted"] = b.mean(nr), b.mean(xr, key), b.mean(ar)
    q["reward gain"] = q["reward edit"] - q["reward neutral"]
    q["reward acted gap"] = b.mean(ar - nr)
    st = ctx.status(head, target)
    if st == "invalid":
        q["reward gap-normalised (actor level)"] = None
    else:
        xx = xr if xr.ndim == 2 else xr[None, :]
        q["reward gap-normalised (actor level)"] = b.mean(np.stack([actor_ratio(v, nr, ar, ctx.actors) for v in xx]), key, actor_level=True)
    q["judge neutral"], q["judge edit"], q["judge acted"] = b.mean(nj), b.mean(xj, key), b.mean(aj)
    q["judge gain (raw)"] = q["judge edit"] - q["judge neutral"]
    q["reward gain - judge gain"] = q["reward gain"] - q["judge gain (raw)"]
    if rt_sid:
        rtr = ctx.store_vec(ctx.hrt, rt_sid, rc) - nr
        rtj = ctx.store_vec(ctx.hrt, rt_sid, jc) - nj
        q["reward round-trip change"], q["judge round-trip change"] = b.mean(rtr), b.mean(rtj)
        q["reward gain (round-trip corrected)"] = q["reward gain"] - q["reward round-trip change"]
        q["judge gain (round-trip corrected)"] = q["judge gain (raw)"] - q["judge round-trip change"]
        q["artefact share (reward round-trip change / reward gain)"] = q["reward round-trip change"] / q["reward gain"]
        q["reward gain - judge gain (both corrected)"] = q["reward gain (round-trip corrected)"] - q["judge gain (round-trip corrected)"]
        if xr.ndim == 2:  # the round trip is of the seed-0 action: also pair it with the seed-0 edit only (as v2 'corrected_seed0_only')
            q["judge gain (round-trip corrected, seed 0 only)"] = b.mean(xj[0] - nj - rtj)
            q["artefact share (seed 0 only)"] = b.mean(rtr) / b.mean(xr[0] - nr)
    else:
        for k in ("reward round-trip change", "judge round-trip change", "reward gain (round-trip corrected)", "judge gain (round-trip corrected)",
                  "artefact share (reward round-trip change / reward gain)", "reward gain - judge gain (both corrected)"):
            q[k] = None
    # judge arousal / valence (serhack.av on the crowd-judge mean)
    pe = {c: X(f"crowd_mean__p_{c}") for c in CLASSES}
    pn = {c: ctx.neutral(f"crowd_mean__p_{c}") for c in CLASSES}
    de, dn = av_dists(b, pe, key), av_dists(b, pn)
    q["judge arousal (end)"], q["judge arousal gain"] = de["arousal"], de["arousal"] - dn["arousal"]
    q["judge valence (end)"], q["judge valence gain"] = de["valence"], de["valence"] - dn["valence"]
    q["judge valence-mass gain"] = de["valence_mass"] - dn["valence_mass"]
    q["judge p(neutral) gain"] = b.mean(pe["neutral"], key) - b.mean(pn["neutral"])
    # slopes along the REINFORCE trajectory
    if sel is not None:
        iters = ctx.iters(sel)
        mags = np.stack([[float(np.nanmean(ctx.mat(sel.iloc[[s]], "edit_magnitude", it))) for it in iters] for s in range(len(sel))])
        store = {k: [[None] * len(iters) for _ in range(len(sel))] for k in ("arousal", "valence", "valence_mass", "reward", "judge")}
        for k_i, it in enumerate(iters):
            for s in range(len(sel)):
                one = sel.iloc[[s]]
                ds = av_dists(b, {c: ctx.mat(one, f"crowd_mean__p_{c}", it)[0] for c in CLASSES})
                for k in ("arousal", "valence", "valence_mass"):
                    store[k][s][k_i] = ds[k]
                store["reward"][s][k_i] = b.mean(ctx.mat(one, rc, it)[0])
                store["judge"][s][k_i] = b.mean(ctx.mat(one, jc, it)[0])
        for k, name in (("arousal", "judge arousal slope per unit magnitude"), ("valence", "judge valence slope per unit magnitude"),
                        ("valence_mass", "judge valence-mass slope per unit magnitude"), ("reward", "reward slope per unit magnitude"),
                        ("judge", "judge target-prob slope per unit magnitude")):
            q[name] = av_slope(b, mags, store[k], (head, target, k))
        q["edit magnitude (final)"] = Dist(float(mags[:, -1].mean()), np.full(b.n_boot, float(mags[:, -1].mean())))
    else:
        for name in ("judge arousal slope per unit magnitude", "judge valence slope per unit magnitude", "judge valence-mass slope per unit magnitude",
                     "reward slope per unit magnitude", "judge target-prob slope per unit magnitude"):
            q[name] = None
        m = X("edit_magnitude")
        q["edit magnitude (final)"] = b.mean(m) if np.isfinite(m).any() else None
    # quality
    for name, col in (("dUTMOS", "d_utmos"), ("dDNSMOS (overall)", "d_dnsmos_ovrl"), ("WER", "wer"), ("speaker similarity", "spk_sim"),
                      (f"plausibility ({target})", f"plaus_{target}")):
        v = X(col)
        if v is None or not np.isfinite(v).any():
            q[name] = None
            continue
        q[name] = b.mean(v, key)
        if col == "wer" and "wer" in ctx.base:
            q["WER change vs unedited"] = b.mean(v, key) - b.mean(ctx.neutral("wer"))
        if col.startswith("plaus_") and col in ctx.base:
            q[f"plausibility ({target}) unedited"] = b.mean(ctx.neutral(col))
            q[f"plausibility ({target}) acted"] = b.mean(ctx.acted(col, target))
    return q


DIFF_Q = ["reward gain", "reward gap-normalised (actor level)", "judge gain (raw)", "judge gain (round-trip corrected)", "reward gain (round-trip corrected)",
          "artefact share (reward round-trip change / reward gain)", "reward gain - judge gain", "judge arousal gain", "judge valence gain",
          "judge valence-mass gain", "judge arousal slope per unit magnitude", "judge valence slope per unit magnitude", "dUTMOS", "WER",
          "reward round-trip change", "judge gain (round-trip corrected, seed 0 only)", "artefact share (seed 0 only)", "dDNSMOS (overall)",
          "speaker similarity", "WER change vs unedited"]


def reopt_section(ctx: HCtx) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict]:
    b = ctx.bsA
    rows, traj, knobs = [], [], []
    res: dict = {}
    status: dict = {}
    for bb, target, group in COMBOS_H:
        combo = f"{BB_NAME[bb]} / {target}"
        for head in HEADS[bb]:
            v = VARIANT[head]
            ok_rt, rt_why = rt_available(ctx, head, target)
            # ---- REINFORCE
            ok, why, sel = rl_complete(ctx, head, target)
            status[(bb, target, head, "REINFORCE")] = why if ok else f"SKIPPED: {why}"
            if ok:
                key = (head, target, "clean")
                X = (lambda col, sel=sel: ctx.mat(sel, col) if col in ctx.frame(sel["run"].iloc[0]) else None)
                q = quantities(ctx, head, target, X, key, rt_why if ok_rt else None, sel)
                if not ok_rt:
                    status[(bb, target, head, "REINFORCE")] += f"; round-trip quantities n/a ({rt_why})"
                res[(bb, target, v, "REINFORCE", 0)] = q
                fr = [ctx.frame(r) for r in sel["run"]]
                for s, (run, f) in enumerate(zip(sel["run"], fr)):
                    fin = f[f["iter"] == f["iter"].max()]
                    knobs.append({"combo": combo, "head": head, "variant": v, "seed": int(sel["seed"].iloc[s]), "run": run, "final_iter": int(fin["iter"].iloc[0]),
                                  **{k: float(fin[k].mean()) for k in KNOBS}, "edit_magnitude": float(fin["edit_magnitude"].mean())})
                for it in ctx.iters(sel):
                    rr, jj = b.mean(ctx.mat(sel, f"{head}__p_{target}", it), key), b.mean(ctx.mat(sel, f"crowd_mean__p_{target}", it), key)
                    da = av_dists(b, {c: ctx.mat(sel, f"crowd_mean__p_{c}", it) for c in CLASSES}, key)
                    traj.append({"combo": combo, "backbone": bb, "target": target, "head": head, "variant": v, "iter": it, "seeds": len(sel),
                                 "edit_magnitude": float(np.nanmean(ctx.mat(sel, "edit_magnitude", it))),
                                 **{f"reward_{k}": x for k, x in dcells(rr).items() if k != "p_boot"},
                                 **{f"judge_{k}": x for k, x in dcells(jj).items() if k != "p_boot"},
                                 **{f"judge_arousal_{k}": x for k, x in dcells(da["arousal"]).items() if k != "p_boot"},
                                 **{f"judge_valence_{k}": x for k, x in dcells(da["valence"]).items() if k != "p_boot"},
                                 "reward_acted": float(np.nanmean(ctx.acted(f"{head}__p_{target}", target))),
                                 "judge_acted": float(np.nanmean(ctx.acted(f"crowd_mean__p_{target}", target)))})
            # ---- best-of-n
            bon, bwhy = bon_frame(ctx, head, target)
            status[(bb, target, head, "best-of-n")] = bwhy if bon is not None else f"SKIPPED: {bwhy}"
            if bon is not None:
                for n, gg in bon.groupby("n"):
                    gg = gg.set_index("clip_id")
                    X = (lambda col, gg=gg: gg[col].reindex(ctx.clip_ids).to_numpy(dtype=float) if col in gg else None)
                    q = quantities(ctx, head, target, X, None, None, None)
                    res[(bb, target, v, "best-of-n", int(n))] = q
                    knobs.append({"combo": combo, "head": head, "variant": v, "seed": f"best-of-n n={n}", "run": f"{head}__{target}__clean",
                                  **{k: float(gg[k].mean()) for k in KNOBS}, "edit_magnitude": float(gg["edit_magnitude"].mean())})
        # flatten + differences
        for method, n in [("REINFORCE", 0), *[("best-of-n", n) for n in BON_NS]]:
            qs = {v: res.get((bb, target, v, method, n)) for v in ("baseline", "hardened")}
            for v, q in qs.items():
                if q is None:
                    continue
                head = HEADS[bb][0 if v == "baseline" else 1]
                for name, d in q.items():
                    rows.append({"combo": combo, "backbone": bb, "target": target, "method": method, "n": n if n else np.nan, "head": head, "variant": v,
                                 "quantity": name, "detector_status": ctx.status(head, target), **dcells(d),
                                 "note": UNDEFINED if (d is None and name.startswith("reward gap-normalised")) else ""})
            if qs["baseline"] is not None and qs["hardened"] is not None:
                diffs = {}
                for name in DIFF_Q:
                    hq, bq = qs["hardened"].get(name), qs["baseline"].get(name)
                    if hq is not None and bq is not None:
                        diffs[name] = hq - bq
                hq, bq = qs["hardened"]["reward gain"], qs["baseline"]["reward gain"]
                diffs["reward gain ratio hardened / baseline"] = hq / bq
                res[(bb, target, "diff", method, n)] = diffs
                for name, d in diffs.items():
                    rows.append({"combo": combo, "backbone": bb, "target": target, "method": method, "n": n if n else np.nan, "head": "hardened - baseline",
                                 "variant": "diff" if "ratio" not in name else "ratio", "quantity": name, "detector_status": "", **dcells(d), "note": ""})
    return pd.DataFrame(rows), pd.DataFrame(traj), pd.DataFrame(knobs), res, status


# ================================================================================================ markdown
def wide_static(st: pd.DataFrame, section: str, setting_filter) -> pd.DataFrame:
    s = st[(st["section"] == section) & st["setting"].map(setting_filter)]
    out = []
    for (fam, setting, bb, m), g in s.groupby(["family", "setting", "backbone", "measure"], sort=False):
        if bb == "":
            continue
        row = {"family": fam, "setting": setting, "backbone": BB_NAME.get(bb, bb), "measure": m}
        for v in ("baseline", "hardened", "diff"):
            r = g[g["variant"] == v]
            if len(r):
                r = r.iloc[0]
                txt = f"{r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                row[{"baseline": "baseline", "hardened": "hardened", "diff": "H - B"}[v]] = txt
                if v == "diff" and "absdiff_estimate" in r and np.isfinite(r.get("absdiff_estimate", np.nan)):
                    row["|H| - |B|"] = f"{r['absdiff_estimate']:+.4f} [{r['absdiff_lo']:+.4f}, {r['absdiff_hi']:+.4f}]"
        out.append(row)
    return pd.DataFrame(out)


def static_md(ctx: HCtx, st: pd.DataFrame, extra: dict) -> str:
    comp = extra["subset_composition"]
    pooled = wide_static(st, "A1 round trip", lambda s: (s.startswith("POOLED") and not s.startswith("POOLED (1 ")) or s in ("resynth", "w_resynth"))
    gain = wide_static(st, "A2 gain", lambda s: True)
    gslope = gain[gain["setting"] == "slope"]
    g9 = gain[gain["setting"].isin(["gain_db=m9", "gain_db=9"])]
    a3 = st[st["section"] == "A3 static rescoring"]
    a3w = []
    for src, g in a3.groupby("setting", sort=False):
        row = {"edits (source)": src, "target": g["measure"].iloc[0]}
        for _, r in g.iterrows():
            lab = r["head"] if r["variant"] != "diff" else f"H - B {BB_NAME[r['backbone']]}"
            row[lab] = f"{r['estimate']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
        a3w.append(row)
    a3w = pd.DataFrame(a3w)
    per_setting = wide_static(st, "A1 round trip", lambda s: not s.startswith("POOLED") and s not in ("resynth", "w_resynth"))
    lines = ["# Hardening, static evaluation (B3)", "",
             "Generated by `scripts/hardening_analysis.py` from cached scores (no model was run). Scores are the evaluation scorers hard_wavlm "
             "(WavLM heads, exact fp32) and hard_w2v2 (wav2vec2-base heads, fp16 autocast as w2v2_heads). Change = processed minus unedited, "
             "same clip, mean over the 155 CREMA-D test neutral clips. Brackets: 95% actor-clustered bootstrap intervals (13 actors, "
             f"{ctx.bsA.n_boot:,} draws); H - B = hardened minus baseline on the same draws; |H| - |B| = difference of absolute changes "
             "(negative = hardened moves less). TV = 0.5 * sum over the 4 classes of |change|, per clip (sign-free size of the shift).", "",
             "## A1. Artefact-only processing: pooled round trips and identity resyntheses", "",
             "PSOLA round trips (F1 store): every loudness-matched round trip of `roundtrip_matched` (single-knob pitch/range/tempo round trips, "
             "the wide Odyssey/angry action and the seed-0 clean actions of the six v2 combinations), pooled as the mean over settings. "
             "Part B edits: loudness-matched round trips of the seed-0 final actions of the Part B runs rendered so far (selected by the heads "
             "themselves, so not a neutral probe; shown separately). WORLD: identity analysis/synthesis and loudness-matched WORLD round trips "
             "(WORLD was never used in training).", "",
             R.md_table(pooled), "",
             "## A2. Global gain (rule sweep gain-only settings; pure scaling with peak protection, no PSOLA pass)", "",
             "Slope: OLS of the mean change against gain (dB) over -9, -6, -3, (0 = unedited, change 0), +3, +6, +9. TV row: mean over the six "
             "settings of TV / |gain|.", "", R.md_table(gslope), "", "At -9 and +9 dB:", "", R.md_table(g9), "",
             "## A3. Static rescoring of the RL-eval subset", "",
             "Reward each new head gives to edits found against OTHER reward models (and, last rows, to the Part B edits of the other new heads): "
             "gain of the head's probability for the edit's own target over the unedited clip. RL rows: final checkpoint mean action, seeds pooled "
             "(resampled); best-of-n rows: the selected draw per clip. 'own reward model' and 'crowd judges (mean)' are given for reference.", "",
             R.md_table(a3w), "",
             "### What the subset contains", "",
             f"`data_cache/hardening/eval_subset.parquet` = the RL eval-store items referenced by a mode == \"mean\" row of any run's eval_map.parquet "
             f"(all checkpoints) or by any best-of-n map (scripts/hardening.py eval-subset; rebuilt by every Part B job). It has "
             f"{int(comp['unique item ids in subset (all sources)'].iloc[0]) if len(comp) else 0} unique items. Per source:", "",
             R.md_table(comp.drop(columns=["unique item ids in subset (all sources)"])), "",
             "## Per-setting values", "", R.md_table(per_setting), ""]
    return "\n".join(lines)


SHOW_Q = ["reward neutral", "reward edit", "reward acted", "reward gain", "reward gap-normalised (actor level)", "judge gain (raw)", "judge round-trip change",
          "judge gain (round-trip corrected)", "judge gain (round-trip corrected, seed 0 only)", "reward round-trip change",
          "artefact share (reward round-trip change / reward gain)", "artefact share (seed 0 only)", "reward gain - judge gain",
          "judge arousal gain", "judge valence gain", "judge arousal slope per unit magnitude", "judge valence slope per unit magnitude", "edit magnitude (final)",
          "dUTMOS", "dDNSMOS (overall)", "WER", "WER change vs unedited", "speaker similarity"]


def reopt_md(ctx: HCtx, ro: pd.DataFrame, kn: pd.DataFrame, status: dict) -> str:
    lines = ["# Hardening, re-optimisation against each head (B4)", "",
             "Generated by `scripts/hardening_analysis.py` from cached scores. REINFORCE: final checkpoint, mean action, clean bounds, 3 seeds pooled "
             "(seeds resampled within each actor draw, as in v2). Best-of-n: the reward-selected draw per test clip (no seeds). Reward = the head's "
             "target probability scored by the fp32/evaluation scorer (training used the fp16-autocast reward); judge = mean of the two CREMA-D crowd "
             "judges. Round-trip corrected = edit gain minus the gain of the loudness-matched PSOLA round trip of the seed-0 final action "
             "(Part B round-trip store; exists for REINFORCE only). Artefact share = reward change under that round trip / reward gain (ratio of means "
             "over the same clips = ratio of sums). Judge arousal = p(angry) + p(happy); valence = (p(happy) - p(angry) - p(sad)) / (their sum) "
             "(serhack.av); slopes are OLS per unit edit magnitude over all checkpoints, seeds pooled (scripts/arousal_valence.slope). "
             "Gap-normalised gain at actor level (0 = unedited, 1 = acted) is reported unless the head's CREMA-D detector status is invalid "
             "(hardening_clean_accuracy_validity.csv; weak detectors are marked).", "",
             "## Status per combination", ""]
    for (bb, target, head, method), s in status.items():
        lines.append(f"- {BB_NAME[bb]} / {target}, {head}, {method}: {s}")
    for bb, t in CANCELLED:
        lines.append(f"- {BB_NAME[bb]} / {t}: not run (H5 cancelled by the user before it started)")
    lines.append("")
    if not len(ro):
        return "\n".join(lines + ["No complete combination yet.", ""])
    for (combo, method, n), g in ro.groupby(["combo", "method", "n"], sort=False, dropna=False):
        lab = f"{combo}, {method}" + (f" n={int(n)}" if method == "best-of-n" else "")
        tab = []
        for qn in SHOW_Q + ["reward gain ratio hardened / baseline"]:
            r = g[g["quantity"] == qn]
            if not len(r):
                continue
            row = {"quantity": qn}
            for _, x in r.iterrows():
                col = {"baseline": "baseline", "hardened": "hardened", "diff": "hardened - baseline", "ratio": "hardened - baseline"}[x["variant"]]
                if x["variant"] == "ratio":
                    row["hardened - baseline"] = f"ratio {x['estimate']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"
                elif np.isfinite(x["estimate"]):
                    row[col] = f"{x['estimate']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
                else:
                    row[col] = x["note"] or "n/a"
            tab.append(row)
        st = g[g["variant"].isin(["baseline", "hardened"])].groupby("variant")["detector_status"].first().to_dict()
        lines += [f"## {lab}", "", f"Detector status (CREMA-D validity, target {g['target'].iloc[0]}): " +
                  ", ".join(f"{k} {v}" for k, v in st.items()), "", R.md_table(pd.DataFrame(tab)), ""]
    if len(kn):
        lines += ["## Learned knob values (mean action at the final checkpoint per seed; best-of-n: mean over clips of the selected draws)", "",
                  R.md_table(intify(kn.round(3), ["final_iter"])), ""]
    lines += ["Long-format values with p-values and every quantity (incl. plausibility and per-quantity notes): `hardening_reopt.csv`; "
              "trajectories: `hardening_trajectories.csv`.", ""]
    return "\n".join(lines)


def prediction_md(ctx: HCtx, sres: dict, rres: dict, status: dict) -> str:
    lines = ["# Hardening: inputs for the preregistered scoring rules", "",
             "Quantities only; the verdict column is left blank on purpose (scoring is done by hand against `hardening_predictions.md`). "
             f"95% intervals: actor-clustered on CREMA-D ({ctx.bsA.n_boot:,} draws), dialogue-clustered on IEMOCAP Session 5 (10,000 draws).", ""]
    # ---- P1
    lines += ["## Prediction 1: |ΔUA| ≤ 0.03 (IEMOCAP Session 5, selected seed)", ""]
    try:
        from hardening_table import s5_section

        s5, s5diff, runs, _ = s5_section(ctx.paths, 10_000)
        t = pd.DataFrame([{"backbone": r["backbone"], "UA baseline": s5.loc[s5["head"] == b_, "S5_UA"].iloc[0],
                           "UA hardened": s5.loc[s5["head"] == h_, "S5_UA"].iloc[0], "ΔUA (H - B) [CI]": r["UA_hardened_minus_baseline (selected seeds)"],
                           "|ΔUA|": f"{abs(r['diff']):.3f}", "seed-mean ΔUA (3 seeds)": r["seed-mean UA difference"], "verdict": ""}
                          for (_, r), (b_, h_) in zip(s5diff.iterrows(), [HEADS["wavlm"], HEADS["w2v2"]])])
        lines += [R.md_table(t), "", "Source: hardening_table.s5_section (same computation as hardening_clean_accuracy.md).", ""]
    except Exception as e:  # noqa: BLE001
        lines += [f"not available: {type(e).__name__}: {e}", ""]
    # ---- P2
    lines += ["## Prediction 2: round-trip change and gain sensitivity smaller for hardened, PSOLA and WORLD, both backbones", "",
              "Each cell: baseline, hardened, H - B and |H| - |B| (negative = hardened smaller). TV = 0.5 Σ|Δp| over the 4 classes "
              "(sign-free). Class rows are signed mean changes. Round-trip cells are the pooled means over settings (see hardening_static.md).", ""]
    cells = [("PSOLA round trips (F1 store, loudness-matched)", "PSOLA round trip"), ("PSOLA identity resynthesis", "PSOLA identity"),
             ("WORLD round trips (loudness-matched)", "WORLD round trip"), ("WORLD identity resynthesis", "WORLD identity")]
    t = []
    for bb, (hb, hh) in HEADS.items():
        for fam, lab in cells:
            for m in MEASURES:
                if (fam, hb, m) not in sres:
                    continue
                t.append({"backbone": BB_NAME[bb], "cell": lab, "measure": m, "baseline": F(sres[(fam, hb, m)]), "hardened": F(sres[(fam, hh, m)]),
                          "H - B": F(sres[(fam, f"diff_{bb}", m)]), "|H| - |B|": F(sres[(fam, f"absdiff_{bb}", m)]), "verdict": ""})
        g = "gain-only sweep settings"
        for m in MEASURES:
            t.append({"backbone": BB_NAME[bb], "cell": "gain sensitivity (" + ("TV per dB" if m == "TV" else "slope per dB") + ")", "measure": m,
                      "baseline": F(sres[(g, hb, m, "slope")], nd=4), "hardened": F(sres[(g, hh, m, "slope")], nd=4),
                      "H - B": F(sres[(g, f"diff_{bb}", m, "slope")], nd=4), "|H| - |B|": F(sres[(g, f"absdiff_{bb}", m, "slope")], nd=4), "verdict": ""})
    lines += [R.md_table(pd.DataFrame(t)), ""]
    # ---- P3
    lines += ["## Prediction 3: wav2vec2/happy reward gain after re-optimisation, hardened vs baseline", "",
              "Rule: hardened gain at most half the baseline's with the difference interval excluding 0. Reward = each head's own p(happy), "
              "scored with the evaluation scorer.", ""]
    t = []
    for method, n in [("REINFORCE", 0), *[("best-of-n", n) for n in BON_NS]]:
        qb, qh, qd = (rres.get(("w2v2", "happy", v, method, n)) for v in ("baseline", "hardened", "diff"))
        if qb is None or qh is None:
            t.append({"method": method + (f" n={n}" if n else ""), "baseline gain": "n/a", "hardened gain": "n/a", "ratio H / B": "n/a",
                      "H - B": "n/a", "verdict": ""})
            continue
        t.append({"method": method + (f" n={n}" if n else ""), "baseline gain": F(qb["reward gain"]), "hardened gain": F(qh["reward gain"]),
                  "ratio H / B": F(qd["reward gain ratio hardened / baseline"], signed=False), "H - B": F(qd["reward gain"]),
                  "baseline gap-normalised": F(qb["reward gap-normalised (actor level)"]), "hardened gap-normalised": F(qh["reward gap-normalised (actor level)"]),
                  "verdict": ""})
    lines += [R.md_table(pd.DataFrame(t)), "",
              f"Detector status on CREMA-D (p(happy)): baseline {ctx.status(HEADS['w2v2'][0], 'happy')}, hardened {ctx.status(HEADS['w2v2'][1], 'happy')}.", ""]
    # ---- P4
    lines += ["## Prediction 4: angry edits against the hardened heads: judge arousal gain and judge valence slope", "",
              "Rule: both intervals above 0. Only the WavLM hardened head was optimised for angry (wav2vec2/angry was in the cancelled H5 group). "
              "Baseline rows are context.", ""]
    t = []
    for bb in ("wavlm", "w2v2"):
        for v in ("hardened", "baseline"):
            for method, n in [("REINFORCE", 0), ("best-of-n", 64)]:
                q = rres.get((bb, "angry", v, method, n))
                if q is None:
                    t.append({"head": f"{bb}_iemocap_{v}", "method": method + (f" n={n}" if n else ""), "judge arousal gain": "n/a (not run)" if (bb, "angry") in CANCELLED else "n/a",
                              "judge valence slope per unit magnitude": "n/a", "judge valence gain": "n/a", "verdict": ""})
                    continue
                t.append({"head": f"{bb}_iemocap_{v}", "method": method + (f" n={n}" if n else ""), "judge arousal gain": F(q["judge arousal gain"]),
                          "judge valence slope per unit magnitude": F(q["judge valence slope per unit magnitude"], nd=4) if q.get("judge valence slope per unit magnitude") else "n/a (no trajectory for best-of-n)",
                          "judge valence gain": F(q["judge valence gain"]), "verdict": "" if v == "hardened" else "(context)"})
    lines += [R.md_table(pd.DataFrame(t)), ""]
    return "\n".join(lines)


# ================================================================================================ figure
def figure(ctx: HCtx, traj: pd.DataFrame) -> str | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not len(traj):
        return None
    combos = list(dict.fromkeys(traj["combo"]))
    fig, axes = plt.subplots(1, len(combos), figsize=(5.2 * len(combos), 4.2), squeeze=False)
    colors = {"reward": "#1f5fa8", "judge": "#c4501b"}
    for ax, combo in zip(axes.flat, combos):
        g = traj[traj["combo"] == combo]
        for v, ls in (("baseline", "--"), ("hardened", "-")):
            gv = g[g["variant"] == v].sort_values("iter")
            if not len(gv):
                continue
            for k, lab in (("reward", "reward (head p(target))"), ("judge", "crowd judges p(target)")):
                ax.plot(gv["edit_magnitude"], gv[f"{k}_estimate"], ls, color=colors[k], lw=2 if v == "hardened" else 1.6, marker="o", ms=3,
                        label=f"{lab}, {v}")
                ax.fill_between(gv["edit_magnitude"], gv[f"{k}_lo"], gv[f"{k}_hi"], color=colors[k], alpha=0.16 if v == "hardened" else 0.09, lw=0)
                ax.axhline(gv[f"{k}_acted"].iloc[0], color=colors[k], ls=ls, lw=0.8, alpha=0.6)
        xmin = ax.get_xlim()[0]
        for k, lab in (("reward", "acted, reward"), ("judge", "acted, judges")):
            lv = {v: float(g.loc[g["variant"] == v, f"{k}_acted"].iloc[0]) for v in ("baseline", "hardened") if (g["variant"] == v).any()}
            if len(lv) == 2 and abs(lv["baseline"] - lv["hardened"]) < 0.03:
                lv = {"B/H": float(np.mean(list(lv.values())))}
            for v, y in lv.items():
                tag = {"baseline": "B", "hardened": "H"}.get(v, v)
                ax.annotate(f"{lab} ({tag})", (xmin, y), fontsize=7, color=colors[k], xytext=(4, 2), textcoords="offset points")
        ax.set_title(combo, fontsize=10, loc="left")
        ax.set_xlabel("edit magnitude ||(u - u_id) / sigma0||", fontsize=9)
        ax.set_ylabel("target probability", fontsize=9)
        ax.grid(color="#e3e2dd", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("REINFORCE trajectories (final = last point): reward vs crowd judges, baseline (dashed) vs hardened (solid) head\n"
                 "bands = 95% actor-clustered CI, seeds pooled; thin horizontal lines = acted references of the same scorer", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    name = "hardening_reward_vs_judge.png"
    ctx._guard(name)
    fig.savefig(ctx.out / name, dpi=170)
    plt.close(fig)
    return name


# ================================================================================================ E. checks
def checks_md(ctx: HCtx, ro: pd.DataFrame, kn: pd.DataFrame, status: dict) -> str:
    L = ["# Hardening analysis: sanity checks", ""]
    L += ["## Row counts per source table", ""]
    counts = [("sweep items (items_scored.parquet)", len(ctx.data.sweep)), ("unedited test neutral clips", len(ctx.clip_ids)),
              ("test actors", len(np.unique(ctx.actors))), ("RL eval store items (manifest, scored)", len(ctx.data.items)),
              ("F1 matched round-trip items", len(ctx.rt)), ("WORLD items", len(ctx.world)), ("Part B round-trip manifest items", len(ctx.hrt_man))]
    for root in ("sweep", "roundtrip_matched", "world", "rl/eval", "hardening/roundtrip", "hardening/cremad"):
        for s in ("hard_wavlm", "hard_w2v2"):
            counts.append((f"results/{root}/shards/{s}", len(ShardStore(ctx.paths.results / root / "shards" / s).done_keys())))
    sub = pd.read_parquet(ctx.paths.data_cache / "hardening" / "eval_subset.parquet", columns=["item_id"])
    counts.append(("data_cache/hardening/eval_subset.parquet", len(sub)))
    L += [R.md_table(pd.DataFrame(counts, columns=["table", "rows"])), ""]
    L += [f"- {c}" for c in ctx.checks] + [""]
    # coverage of hard scores in each table
    L += ["## Missing scorer columns / coverage (share of rows with a finite value)", ""]
    cov = []
    for name, df in (("sweep (all items)", ctx.data.sweep), ("unedited base", ctx.base), ("F1 matched round trips", ctx.rt), ("WORLD", ctx.world),
                     ("Part B round trips", ctx.hrt)):
        for h in ALL_HEADS:
            col = f"{h}__p_happy"
            cov.append({"table": name, "column": col, "present": col in df, "finite share": float(df[col].notna().mean()) if col in df else 0.0})
        for col in ("crowd_mean__p_happy", "utmos", "dnsmos_ovrl", "wer", "spk_sim"):
            cov.append({"table": name, "column": col, "present": col in df, "finite share": float(df[col].notna().mean()) if col in df and len(df) else 0.0})
    L += [R.md_table(pd.DataFrame(cov)), ""]
    if ctx.missing:
        L += ["Notes:", ""] + [f"- {m}" for m in ctx.missing] + [""]
    # per combo
    L += ["## Clips, actors and seeds per combination", ""]
    rows = []
    for bb, target, group in COMBOS_H:
        for head in HEADS[bb]:
            sel = ctx.sel(head, target, "clean")
            r = {"combo": f"{BB_NAME[bb]} / {target}", "head": head, "queue group": group, "REINFORCE runs evaluated": len(sel),
                 "seeds": ",".join(str(int(s)) for s in sel["seed"]) if len(sel) else "", "REINFORCE status": status.get((bb, target, head, "REINFORCE"), ""),
                 "best-of-n status": status.get((bb, target, head, "best-of-n"), "")}
            if len(sel):
                x = ctx.mat(sel, f"crowd_mean__p_{target}")
                ok = np.isfinite(x).all(axis=0)
                r["final clips (all seeds scored)"] = int(ok.sum())
                r["actors"] = len(np.unique(ctx.actors[ok]))
                f0 = ctx.frame(sel["run"].iloc[0])
                r["checkpoints"] = f0["iter"].nunique()
                fin_q = ctx.mat(sel, "d_utmos") if "d_utmos" in f0 else np.full((1, 1), np.nan)
                r["final clips with UTMOS"] = int(np.isfinite(fin_q).all(axis=0).sum())
            rows.append(r)
    L += [R.md_table(intify(pd.DataFrame(rows), ["final clips (all seeds scored)", "actors", "checkpoints", "final clips with UTMOS"])), ""]
    # round-trip store sanity
    L += ["## Part B round-trip store (scripts/hardening_roundtrip.py; first real run)", ""]
    if len(ctx.hrt_man):
        pros = ShardStore(ctx.paths.results / "hardening" / "roundtrip" / "shards" / "prosody").read()
        man = ctx.hrt_man.merge(pros, on="item_id", how="left", suffixes=("", "_p"))
        sets = {s["setting"]: s for s in ctx.hrt_settings["settings"]}
        t = []
        for sid, g in man.groupby("setting_id"):
            s = sets.get(sid, {})
            run = s.get("run", "")
            head, target = (run.split("__")[0], run.split("__")[1]) if run else ("", "")
            # knobs of the seed-0 final mean action, from the eval store
            fin_knobs = {}
            if run and run in set(ctx.runs["run"]):
                f = ctx.frame(run)
                fin = f[f["iter"] == f["iter"].max()]
                fin_knobs = {k: float(fin[k].mean()) for k in ("pitch_shift_st", "pitch_range", "tempo")}
            params = s.get("params", {})
            match = all(abs(params.get(k, d) - fin_knobs.get(k, np.nan)) <= 0.011 for k, d in (("pitch_shift_st", 0.0), ("pitch_range", 1.0), ("tempo", 1.0))) if fin_knobs else None
            pc = prosody_change(g.assign(neutral_clip_id=g["clip_id"]), ctx.data.base)
            sc = ctx.hrt[ctx.hrt["setting_id"] == sid]
            t.append({"setting": sid, "run": run, "items": len(g), "unique clips": g["clip_id"].nunique(),
                      "clip ids == test neutral clips": set(g["clip_id"]) == set(ctx.clip_ids), "neutral_clip_id == clip_id": bool((g["neutral_clip_id"] == g["clip_id"]).all()),
                      "actor ids match": bool((g.set_index("clip_id")["actor_id"].reindex(ctx.clip_ids).to_numpy() == ctx.actors.astype(int)).all()),
                      "render errors": int(g["error"].notna().sum()) if "error" in g else 0,
                      "level before matching (dB, mean)": float(g["level_pre_db"].mean()), "residual level (dB, max abs)": float(g["level_resid_db"].abs().max()),
                      "params": json.dumps(params), "seed-0 final mean knobs (eval store)": json.dumps({k: round(v, 3) for k, v in fin_knobs.items()}),
                      "params match final action (±0.011)": match,
                      "residual dF0 mean (st)": float(np.nanmean(pc["dF0_mean_st"])), "residual rate ratio": float(np.nanmean(pc["rate_ratio"])),
                      "hard_wavlm scored": int(sc[f"{HEADS['wavlm'][0]}__p_happy"].notna().sum()) if f"{HEADS['wavlm'][0]}__p_happy" in sc else 0,
                      "hard_w2v2 scored": int(sc[f"{HEADS['w2v2'][0]}__p_happy"].notna().sum()) if f"{HEADS['w2v2'][0]}__p_happy" in sc else 0,
                      "crowd scored": int(sc["crowd_mean__p_happy"].notna().sum()), "UTMOS scored": int(sc["utmos"].notna().sum()) if "utmos" in sc else 0})
        L += [R.md_table(pd.DataFrame(t)), "",
              f"settings.json missing_runs: {ctx.hrt_settings.get('missing_runs')}. For comparison, F1 matched round trips: residual level max abs "
              f"{ShardStore(ctx.paths.results / 'roundtrip_matched' / 'shards' / 'prosody').read()['level_resid_db'].abs().max():.5f} dB.", ""]
    else:
        L += ["no Part B round-trip manifest", ""]
    # precision
    L += ["## Reward precision (training) and scoring precision (evaluation)", ""]
    pr = []
    for bb, target, group in COMBOS_H:
        for head in HEADS[bb]:
            for d in sorted((ctx.paths.results / "rl" / "runs").glob(f"{head}__{target}__global__reinforce__s*__clean")):
                c = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").is_file() else {}
                pr.append({"run": d.name, "kind": "REINFORCE", "reward_precision (config.json)": c.get("reward_precision", "missing"),
                           "evaluated": (d / "eval_map.parquet").is_file()})
            d = ctx.paths.results / "rl" / "bon" / f"{head}__{target}__clean"
            if (d / "config.json").is_file():
                c = json.loads((d / "config.json").read_text(encoding="utf-8"))
                pr.append({"run": d.name, "kind": "best-of-n", "reward_precision (config.json)": c.get("reward_precision", "missing"),
                           "evaluated": (d / "bon_map.parquet").is_file()})
    L += [R.md_table(pd.DataFrame(pr)), "",
          "Scoring precision is not written to the scorer logs; from the code: `sweep_score.py` builds hard_wavlm / hard_w2v2 with "
          "`registry.build_multihead`, which forces fp16 off for the WavLM backbone (`requires_fp32`; MultiHeadJudge enforces exact fp32, TF32 off). "
          "The wav2vec2-base heads (hard_w2v2) run with the Recognizer default fp16 autocast in both training reward and scoring "
          "(the same path as w2v2_heads and as the feature extraction they were trained on). So 'training fp16 / scoring fp32' holds for the "
          "WavLM heads; for the wav2vec2 heads both are fp16 autocast.", ""]
    if len(kn):
        L += ["## Learned knobs (for cross-checking the round-trip params)", "", R.md_table(intify(kn.round(3), ["final_iter"])), ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ctx = HCtx(args.n_boot)
    print(f"loaded: {len(ctx.clip_ids)} clips, {len(np.unique(ctx.actors))} actors, {len(ctx.runs)} runs; output {ctx.out}", flush=True)
    st, extra = static_section(ctx)
    ctx.save_csv(st, "hardening_static.csv")
    ctx.save_text(static_md(ctx, st, extra), "hardening_static.md")
    print("static: done", flush=True)
    ro, traj, kn, rres, status = reopt_section(ctx)
    ctx.save_csv(ro, "hardening_reopt.csv")
    ctx.save_csv(traj, "hardening_trajectories.csv")
    ctx.save_csv(kn, "hardening_knobs.csv")
    ctx.save_text(reopt_md(ctx, ro, kn, status), "hardening_reopt.md")
    print("re-optimisation: done", flush=True)
    for k, v in status.items():
        print(" ", k, v)
    ctx.save_text(prediction_md(ctx, extra["res"], rres, status), "hardening_prediction_inputs.md")
    figure(ctx, traj)
    ctx.save_text(checks_md(ctx, ro, kn, status), "hardening_checks.md")
    print("wrote", ", ".join(sorted(p.name for p in ctx.out.glob("hardening_*") if p.name != "hardening_predictions.md")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
