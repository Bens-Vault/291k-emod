"""fp16 vs exact-fp32 consistency check of the wav2vec2-base Part B heads (w2v2_iemocap_{baseline,hardened}).

  python scripts/w2v2_fp32_consistency.py            score the sample (resumable), then write the report
  python scripts/w2v2_fp32_consistency.py --report   report only (from the stored shards)

The cached hard_w2v2 scores (scripts/sweep_score.py, registry.build_multihead -> Recognizer default fp16 autocast) are
compared with a rescoring of a stratified ~600-item sample by the same scorer with autocast off and TF32 off
(serhack.w2v2_precision.build_hard_w2v2(fp32=True)). As a reproducibility reference the same sample is also rescored
live with the cached default (fp16 autocast). Nothing under results/ is overwritten: new scores go to
results/hardening/w2v2_precision/shards/{fp32,fp16_live}; outputs are results/final/v3/w2v2_fp32_consistency.{md,csv}.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from serhack.config import load_paths, rl_work_dir  # noqa: E402
from serhack.utils.log import get_logger  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402
from serhack.w2v2_precision import TARGETS4, W2V2_HEADS, md_table, prob_diff_summary, score_items, stratified_sample  # noqa: E402

log = get_logger("w2v2_fp32_consistency")
OUT_NAMES = ("w2v2_fp32_consistency.md", "w2v2_fp32_consistency.csv")
QUOTA = {"unedited test neutral": None, "gain sweep": 96, "F1 matched round trips": 60, "WORLD": 60, "Part B round trips": 60}
N_RL_CLIPS = 30  # x 3 seeds x 2 heads = 180 RL final-checkpoint items


def pcols(h):
    return [f"{h}__p_{t}" for t in TARGETS4]


def stores(paths) -> dict[str, tuple[pd.DataFrame, Path]]:
    sweep = pd.read_parquet(paths.data_cache / "sweep" / "manifest.parquet")
    return {
        "unedited test neutral": (sweep[sweep["setting_id"] == "identity"], paths.results / "sweep" / "shards"),
        "gain sweep": (sweep[sweep["setting_id"].str.startswith("gain_db=")], paths.results / "sweep" / "shards"),
        "F1 matched round trips": (pd.read_parquet(rl_work_dir() / "roundtrip_matched" / "manifest.parquet"), paths.results / "roundtrip_matched" / "shards"),
        "WORLD": (pd.read_parquet(rl_work_dir() / "world" / "manifest.parquet"), paths.results / "world" / "shards"),
        "Part B round trips": (pd.read_parquet(paths.data_cache / "hardening" / "roundtrip" / "manifest.parquet"),
                               paths.results / "hardening" / "roundtrip" / "shards"),
    }


def rl_final(paths) -> pd.DataFrame:
    """Final-checkpoint mean-action items of the six wav2vec2 happy REINFORCE runs (clean bounds)."""
    man = pd.read_parquet(rl_work_dir() / "eval" / "manifest.parquet")
    rows = []
    for h in W2V2_HEADS:
        for s in range(3):
            d = paths.results / "rl" / "runs" / f"{h}__happy__global__reinforce__s{s}__clean"
            e = pd.read_parquet(d / "eval_map.parquet")
            e = e[e["mode"] == "mean"]
            e = e[e["iter"] == e["iter"].max()][["item_id", "clip_id", "iter"]].assign(run_head=h, seed=s)
            rows.append(e)
    rl = pd.concat(rows, ignore_index=True)
    return rl.merge(man.drop(columns=["clip_id"]), on="item_id", how="left")


def build_sample(paths) -> pd.DataFrame:
    parts = []
    for name, (man, root) in stores(paths).items():
        s = stratified_sample(man.assign(store=name), "store", {name: QUOTA[name]}, seed=0).assign(cache_root=str(root))
        parts.append(s)
    rl = rl_final(paths)
    clips = sorted(rl["clip_id"].unique())
    rng = np.random.default_rng(0)
    pick = set(np.asarray(clips)[rng.choice(len(clips), N_RL_CLIPS, replace=False)])
    rl = rl[rl["clip_id"].isin(pick)].assign(store="RL final checkpoint (w2v2 happy runs)", cache_root=str(paths.results / "rl" / "eval" / "shards"))
    parts.append(rl)
    cols = ["item_id", "store", "cache_root", "path", "actor_id", "clip_id", "neutral_clip_id", "setting_id", "run_head", "seed"]
    return pd.concat([p.reindex(columns=cols) for p in parts], ignore_index=True)


def cached(sample: pd.DataFrame) -> pd.DataFrame:
    out = []
    for root, g in sample.groupby("cache_root"):
        c = ShardStore(Path(root) / "hard_w2v2").read()
        out.append(g[["item_id"]].drop_duplicates().merge(c, on="item_id", how="left"))
    return pd.concat(out, ignore_index=True).drop_duplicates("item_id")


def report(paths, sample: pd.DataFrame, fp32: pd.DataFrame, live16: pd.DataFrame) -> None:
    c16 = cached(sample)
    S = sample.merge(c16, on="item_id", how="left")
    F = sample[["item_id"]].merge(fp32, on="item_id", how="left")
    L = sample[["item_id"]].merge(live16, on="item_id", how="left")
    rows = []
    store_order = list(QUOTA) + ["RL final checkpoint (w2v2 happy runs)"]
    for h in W2V2_HEADS:
        for st in store_order + ["ALL"]:
            m = (S["store"] == st).to_numpy() if st != "ALL" else np.ones(len(S), bool)
            # an item can sit in two RL rows only if two runs chose identical knobs: dedupe for per-item stats
            keep = m & ~S["item_id"].duplicated().to_numpy()
            a, b, l = F.loc[keep, pcols(h)].to_numpy(float), S.loc[keep, pcols(h)].to_numpy(float), L.loc[keep, pcols(h)].to_numpy(float)
            if not np.isfinite(b).all() or not np.isfinite(a).all():
                raise SystemExit(f"missing scores for {h} / {st}")
            r = {"comparison": "fp32 - cached fp16", "head": h, "store": st, **prob_diff_summary(a, b)}
            rows.append(r)
            rows.append({"comparison": "live fp16 - cached fp16", "head": h, "store": st, **prob_diff_summary(l, b)})
    tab = pd.DataFrame(rows)

    # headline: own-reward gain p(happy) of the final-checkpoint edits over their unedited clips, on the sampled clips
    neu = S[S["store"] == "unedited test neutral"].set_index("neutral_clip_id")
    neu32 = F[S["store"].to_numpy() == "unedited test neutral"].set_index(neu.index)
    neu16l = L[S["store"].to_numpy() == "unedited test neutral"].set_index(neu.index)
    rl_m = (S["store"] == "RL final checkpoint (w2v2 happy runs)").to_numpy()
    rl, rl32, rl16l = S[rl_m], F[rl_m], L[rl_m]
    head_rows = []
    for run_head in W2V2_HEADS:
        for scorer in W2V2_HEADS:
            col = f"{scorer}__p_happy"
            sel = (rl["run_head"] == run_head).to_numpy()
            clips = rl.loc[sel, "clip_id"].to_numpy()
            g16 = rl.loc[sel, col].to_numpy(float).mean() - neu.loc[np.unique(clips), col].mean()
            g32 = rl32.loc[sel, col].to_numpy(float).mean() - neu32.loc[np.unique(clips), col].mean()
            g16l = rl16l.loc[sel, col].to_numpy(float).mean() - neu16l.loc[np.unique(clips), col].mean()
            head_rows.append({"edits of runs against": run_head, "scored by": scorer, "own reward": run_head == scorer,
                              "sample clips": len(np.unique(clips)), "edit items": int(sel.sum()),
                              "gain cached fp16": g16, "gain fp32": g32, "gain fp32 - fp16": g32 - g16, "gain live fp16": g16l})
    heads_df = pd.DataFrame(head_rows)
    # same quantity on ALL 155 clips from the cached scores, for reference (no fp32 counterpart: not rescored)
    full = []
    for run_head in W2V2_HEADS:
        col = f"{run_head}__p_happy"
        rlall = rl_final(paths).merge(ShardStore(paths.results / "rl" / "eval" / "shards" / "hard_w2v2").read(), on="item_id", how="left")
        rlall = rlall[rlall["run_head"] == run_head]
        nall = ShardStore(paths.results / "sweep" / "shards" / "hard_w2v2").read()
        nall = nall[nall["item_id"].str.startswith("identity|")]
        per_seed = rlall.groupby("seed")[col].mean()
        full.append({"run head": run_head, "cached fp16 own-reward gain, all 155 clips x 3 seeds": float(per_seed.mean() - nall[col].mean()),
                     "edit items": len(rlall)})
    full_df = pd.DataFrame(full)

    out = paths.results / "final" / "v3"
    for n in OUT_NAMES:
        if (out / n).exists():
            raise SystemExit(f"{out / n} exists; refusing to overwrite")
    csv = pd.concat([tab.assign(table="per head x store"), heads_df.assign(table="headline gain (sample)"),
                     full_df.assign(table="headline gain (all clips, cached only)")], ignore_index=True)
    csv.to_csv(out / OUT_NAMES[1], index=False, float_format="%.6f")

    def md(df):
        return md_table(df)
    counts = sample.drop_duplicates("item_id").groupby("store").size().reindex(store_order)
    t32 = tab[tab["comparison"] == "fp32 - cached fp16"].drop(columns="comparison")
    t16 = tab[tab["comparison"] == "live fp16 - cached fp16"].drop(columns="comparison")
    lines = [
        "# wav2vec2-base Part B heads: exact fp32 vs cached fp16 scores", "",
        "## What was done", "",
        "- Heads: w2v2_iemocap_baseline, w2v2_iemocap_hardened (frozen wav2vec2-base, linear heads; no head was retrained).",
        "- Cached scores: hard_w2v2 shards (scripts/sweep_score.py -> registry.build_multihead -> Recognizer default "
        "fp16 autocast; TF32 default flags).",
        "- Rescoring: same scorer (serhack.w2v2_precision.build_hard_w2v2), `fp16=False` (autocast off) and "
        "`torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False`; batch 16, max 60 s per batch "
        "(the sweep_score.py defaults); cached audio files read as float32 as in sweep_score.py. No input normalisation "
        "(the checkpoint's preprocessor has do_normalize=false, as in the cached path).",
        "- Reference: the same sample rescored live with the cached default (fp16 autocast) shows how far a plain fp16 "
        "re-run moves from the cache (batch composition differs from the original runs).",
        f"- Sample (fixed seed 0): {', '.join(f'{k}: {int(v)}' for k, v in counts.items())}; total {int(counts.sum())} unique items. "
        f"RL items: final checkpoint, mean action, {N_RL_CLIPS} randomly drawn clips x 3 seeds x 2 heads "
        "(w2v2_iemocap_{baseline,hardened} / happy / clean).",
        "- |dp| statistics are over all 4 class probabilities of all items of the cell. Target p = p(happy).", "",
        "## fp32 minus cached fp16, per head and store", "", md(t32), "",
        "## live fp16 re-run minus cached fp16 (reproducibility reference)", "", md(t16), "",
        "## Headline: p(happy) gain of the final-checkpoint edits over their unedited clips (sampled clips)", "",
        "Gain = mean over the sampled edit items (3 seeds pooled) minus mean over the same clips' unedited scores, each "
        "scorer's own precision for both terms.", "", md(heads_df), "",
        "Same quantity (own reward) from the cached scores on all 155 clips, for scale:", "", md(full_df), "",
        "## Against the reported intervals", "",
    ]
    own = heads_df[heads_df["own reward"]]
    mx = float(own["gain fp32 - fp16"].abs().max())
    mxall = float(heads_df["gain fp32 - fp16"].abs().max())
    mdp = float(t32["max_abs_dp"].max())
    lines += [f"Largest |fp32 - fp16| in the sampled own-reward gain: {mx:.5f} (any scorer: {mxall:.5f}); largest per-item "
              f"|dp| anywhere in the sample: {mdp:.5f}; largest |mean p(happy) difference| in any store: "
              f"{float(t32['mean_target_new_minus_old'].abs().max()):.5f}. Reward-gain CI half-widths are about 0.03, so the "
              f"largest gain difference is {mx / 0.03:.1%} of a half-width.", ""]
    (out / OUT_NAMES[0]).write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", [str(out / n) for n in OUT_NAMES])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="report from the stored shards only (no scoring)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    paths = load_paths()
    sample = build_sample(paths)
    root = paths.results / "hardening" / "w2v2_precision" / "shards"
    items = sample.drop_duplicates("item_id")
    if not args.report:
        import torch

        torch.set_num_threads(min(args.threads, 4))
        from serhack.w2v2_precision import build_hard_w2v2

        for name, fp32 in (("fp32", True), ("fp16_live", False)):
            log.info("scoring %d items: %s", len(items), name)
            run = build_hard_w2v2(fp32=fp32, normalize=False)
            score_items(run, items, ShardStore(root / name), log=log)
            del run
            torch.cuda.empty_cache()
    fp32 = ShardStore(root / "fp32").read()
    live = ShardStore(root / "fp16_live").read()
    report(paths, sample, fp32, live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
