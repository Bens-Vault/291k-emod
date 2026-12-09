"""Per-clip input normalisation on the gain sweep, wav2vec2-base Part B heads (w2v2_iemocap_{baseline,hardened}).

  python scripts/w2v2_input_norm_gain.py            score (resumable), then write the report
  python scripts/w2v2_input_norm_gain.py --report   report only (from the stored shards)

The current wav2vec2 path does NOT standardise the waveform: Wav2Vec2Backbone follows the checkpoint's preprocessor
config, and superb/wav2vec2-base-superb-er has do_normalize=false (see the report header for file / line references).
This script therefore rescores, in exact fp32 (autocast off, TF32 off), with the backbone's own do_normalize switch set
(per-clip (x - mean) / sqrt(var + 1e-7), the HF Wav2Vec2FeatureExtractor formula, applied to each clip before padding):
  * the cached gain-only sweep renders (gain_db = -9, -6, -3, +3, +6, +9; 6 x 155 items) and the 155 unedited clips,
  * the 698 CREMA-D test clips (data_cache/hardening/cremad_test_manifest.parquet),
  * IEMOCAP Session 5 (1241 utterances of the head-training index, loaded with serhack.utils.audio.load_audio as in
    feature extraction),
and the same items unnormalised in fp32 (to separate precision from normalisation). Diagnostic only: the 155 unedited
clips scaled in memory by exact float gains (no 16-bit requantisation, no peak protection), both ways.
No head is retrained. Statistics: the A2 gain block of scripts/hardening_analysis.py (serhack.w2v2_precision.gain_block,
same primitives), actor-clustered bootstrap (13 actors, 10,000 draws, seed 0, = HCtx.bsA); CREMA-D 698-clip metrics with
the actor bootstrap seed 2 and Session 5 with the dialogue-clustered bootstrap seed 0, as scripts/hardening_table.py.
New scores: results/hardening/w2v2_precision/shards/{fp32,fp32_norm,diag_float_fp32,diag_float_fp32_norm}.
Outputs: results/final/v3/w2v2_input_norm_gain.{md,csv} (never overwritten).
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reanalysis_v2 import class_metrics  # noqa: E402

from serhack.config import load_paths  # noqa: E402
from serhack.hardening import dialogue  # noqa: E402
from serhack.stats import ClusterBootstrap  # noqa: E402
from serhack.utils.log import get_logger  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402
from serhack.w2v2_precision import (TARGETS4, W2V2_HEADS, gain_block, md_table, read_16k, score_items, standardize,  # noqa: E402
                                    within_group_spread)

log = get_logger("w2v2_input_norm_gain")
GAINS = [-9, -6, -3, 3, 6, 9]
N_BOOT = 10_000
OUT_NAMES = ("w2v2_input_norm_gain.md", "w2v2_input_norm_gain.csv")
CODE = {"NEU": "neutral", "HAP": "happy", "ANG": "angry", "SAD": "sad"}
VARIANTS = ("cached fp16", "fp32", "fp32 + norm")


def gtok(g: int) -> str:
    return f"m{abs(g)}" if g < 0 else str(g)


def pcols(h):
    return [f"{h}__p_{t}" for t in TARGETS4]


def item_sets(paths) -> dict[str, pd.DataFrame]:
    sweep = pd.read_parquet(paths.data_cache / "sweep" / "manifest.parquet")
    base = sweep[sweep["setting_id"] == "identity"]
    gain = sweep[sweep["setting_id"].isin([f"gain_db={gtok(g)}" for g in GAINS])]
    if len(base) != 155 or len(gain) != 6 * 155:
        raise SystemExit(f"unexpected sweep sizes: {len(base)} unedited, {len(gain)} gain items")
    cr = pd.read_parquet(paths.data_cache / "hardening" / "cremad_test_manifest.parquet")
    idx = pd.read_parquet(paths.data_cache / "hardening" / "features" / "wav2vec2_base_clean.parquet")
    s5 = idx[idx["session"] == 5].assign(item_id=lambda d: d["utt_id"], actor_id=lambda d: d["speaker"])
    return {"base": base, "gain": gain, "cremad": cr, "s5": s5}


def load_iemocap(p):
    from serhack.utils.audio import load_audio

    return load_audio(p)[0]


def load_float_gain(spec: str) -> np.ndarray:
    """'<path>::<gain dB>' -> the cached clip scaled in memory by 10 ** (g / 20) (no requantisation, no peak limit)."""
    p, g = spec.rsplit("::", 1)
    return (read_16k(p) * np.float32(10.0 ** (float(g) / 20.0))).astype(np.float32)


def diag_items(base: pd.DataFrame) -> pd.DataFrame:
    rows = [{"item_id": f"floatgain={gtok(g)}|{r.neutral_clip_id}", "path": f"{r.path}::{g}", "actor_id": r.actor_id,
             "neutral_clip_id": r.neutral_clip_id, "g": g} for r in base.itertuples() for g in GAINS]
    return pd.DataFrame(rows)


def score_all(paths, sets, root: Path) -> None:
    import torch

    from serhack.w2v2_precision import build_hard_w2v2

    torch.set_num_threads(4)
    plain = pd.concat([sets["base"], sets["gain"], sets["cremad"]])[["item_id", "path", "actor_id"]]
    for name, norm in (("fp32", False), ("fp32_norm", True)):
        t0 = time.time()
        run = build_hard_w2v2(fp32=True, normalize=norm)
        log.info("%s: CREMA-D sweep / test items (%d)", name, len(plain.drop_duplicates("item_id")))
        score_items(run, plain, ShardStore(root / name), log=log)
        log.info("%s: IEMOCAP Session 5 (%d)", name, len(sets["s5"]))
        score_items(run, sets["s5"][["item_id", "path", "actor_id"]], ShardStore(root / name), log=log, loader=load_iemocap)
        log.info("%s: float-gain diagnostic", name)
        score_items(run, diag_items(sets["base"]), ShardStore(root / f"diag_float_{name}"), log=log, loader=load_float_gain)
        log.info("%s done in %.0f s", name, time.time() - t0)
        del run
        torch.cuda.empty_cache()


def eps_probe(sets, root: Path) -> None:
    """Diagnostic for the unnormalised path: conv0 per-channel output variance vs the first-layer GroupNorm eps, and the
    within-clip spread over in-memory float gains -9 / 0 / +9 dB with eps as shipped vs eps = 1e-12 (fp32, unnormalised).
    Writes <root>/eps_probe_variance.csv and <root>/eps_probe_spread.csv (skipped if present)."""
    import torch

    from serhack.w2v2_precision import build_hard_w2v2

    fv, fs = root / "eps_probe_variance.csv", root / "eps_probe_spread.csv"
    if fv.is_file() and fs.is_file():
        return
    base = sets["base"].sort_values("neutral_clip_id")
    wavs = [read_16k(p) for p in base["path"]]
    run = build_hard_w2v2(fp32=True, normalize=False)
    bb = run.recognizer.backbone
    l0 = bb.model.feature_extractor.conv_layers[0]
    gn = l0.layer_norm
    eps0 = float(gn.eps)
    rows = []
    with torch.no_grad():
        for g in (-9, 0, 9):
            a = np.float32(10 ** (g / 20))
            v = np.concatenate([l0.conv(torch.from_numpy(w * a).to(bb.device)[None, None])[0].var(dim=1, unbiased=False).cpu().numpy() for w in wavs])
            rows.append({"gain_db": g, "GroupNorm eps": eps0, "channel-clip pairs": len(v), "median channel variance": float(np.median(v)),
                         "share var < eps": float((v < eps0).mean()), "share var < 10 eps": float((v < 10 * eps0).mean()),
                         "median eps / (var + eps)": float(np.median(eps0 / (v + eps0)))})
    pd.DataFrame(rows).to_csv(fv, index=False)
    srows = []
    ids = np.arange(len(wavs))
    for eps in (eps0, 1e-12):
        gn.eps = eps
        P = {h: [] for h in W2V2_HEADS}
        for g in (-9, 0, 9):
            out = run([w * np.float32(10 ** (g / 20)) for w in wavs], base["actor_id"].tolist())
            for h in W2V2_HEADS:
                P[h].append(np.stack([out[f"{h}__p_{t}"] for t in TARGETS4], 1))
        for h in W2V2_HEADS:
            s = within_group_spread(np.concatenate(P[h]), np.tile(ids, 3))
            srows.append({"head": h, "GroupNorm eps": eps, "clips": len(s), "max": s.max(), "median": float(np.median(s)), "mean": s.mean()})
    gn.eps = eps0
    pd.DataFrame(srows).to_csv(fs, index=False)
    del run
    torch.cuda.empty_cache()


def ci_str(d, nd=4, signed=True) -> str:
    lo, hi = d.ci()
    f = f"{{:{'+' if signed else ''}.{nd}f}}"
    return f"{f.format(d.point)} [{f.format(lo)}, {f.format(hi)}]"


def row(section, head, variant, measure, setting, d, **extra) -> dict:
    lo, hi = d.ci()
    return {"section": section, "head": head, "variant": variant, "measure": measure, "setting": setting,
            "estimate": d.point, "lo": lo, "hi": hi, "p_boot": d.p_value(), **extra}


def report(paths, sets, root: Path) -> None:
    out = paths.results / "final" / "v3"
    for n in OUT_NAMES:
        if (out / n).exists():
            raise SystemExit(f"{out / n} exists; refusing to overwrite")
    stores = {"cached fp16": pd.concat([ShardStore(paths.results / "sweep" / "shards" / "hard_w2v2").read(),
                                        ShardStore(paths.results / "hardening" / "cremad" / "shards" / "hard_w2v2").read()]),
              "fp32": ShardStore(root / "fp32").read(), "fp32 + norm": ShardStore(root / "fp32_norm").read()}
    stores = {k: v.drop_duplicates("item_id").set_index("item_id") for k, v in stores.items()}
    diag = {"fp32": ShardStore(root / "diag_float_fp32").read().set_index("item_id"),
            "fp32 + norm": ShardStore(root / "diag_float_fp32_norm").read().set_index("item_id")}
    base = sets["base"].sort_values("neutral_clip_id")
    clip_ids = base["neutral_clip_id"].tolist()
    actors = base["actor_id"].to_numpy()
    b = ClusterBootstrap(actors, N_BOOT, seed=0)  # = HCtx.bsA (sorted clip ids, seed 0)
    gain = sets["gain"]
    gid = {g: gain[gain["setting_id"] == f"gain_db={gtok(g)}"].set_index("neutral_clip_id").loc[clip_ids, "item_id"].to_numpy() for g in GAINS}
    bid = base["item_id"].to_numpy()

    def vec(v, ids, col):
        x = stores[v][col].reindex(ids).to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise SystemExit(f"{v}: missing {col} for {int((~np.isfinite(x)).sum())} items")
        return x

    rows: list[dict] = []
    res = {}
    # ---------------------------------------------------------------- A. gain slopes
    for h in W2V2_HEADS:
        for v in VARIANTS:
            neu = {c: vec(v, bid, f"{h}__p_{c}") for c in TARGETS4}
            res[(h, v)] = gain_block(b, lambda g, c, v=v: vec(v, gid[g], f"{h}__p_{c}"), neu, GAINS)
            for (g, m), d in res[(h, v)].items():
                rows.append(row("A gain", h, v, m, "slope / TV per dB" if g == "slope" else f"gain_db={g}", d))
        for a, bb in (("fp32 + norm", "cached fp16"), ("fp32 + norm", "fp32"), ("fp32", "cached fp16")):
            for m in [*(f"p_{c}" for c in TARGETS4), "TV"]:
                d = res[(h, a)][("slope", m)] - res[(h, bb)][("slope", m)]
                rows.append(row("A gain", h, f"{a} minus {bb}", m, "slope / TV per dB", d))
    # reproduction of the cached numbers in hardening_static.csv
    st = pd.read_csv(out / "hardening_static.csv")
    st = st[(st["section"] == "A2 gain") & (st["setting"] == "slope") & st["head"].isin(W2V2_HEADS)]
    repro = []
    for r in st.itertuples():
        d = res[(r.head, "cached fp16")][("slope", r.measure)]
        repro.append({"head": r.head, "measure": r.measure, "hardening_static.csv": r.estimate, "recomputed (cached fp16)": d.point,
                      "abs diff": abs(d.point - r.estimate), "lo csv": r.lo, "lo recomputed": d.ci()[0]})
    repro = pd.DataFrame(repro)

    # ---------------------------------------------------------------- B. invariance: spread over the 7 levels of a clip
    inv = []
    for h in W2V2_HEADS:
        for v in VARIANTS:
            P = np.concatenate([stores[v].loc[bid, pcols(h)].to_numpy(float)] + [stores[v].loc[gid[g], pcols(h)].to_numpy(float) for g in GAINS])
            grp = np.tile(np.arange(len(bid)), 1 + len(GAINS))
            s = within_group_spread(P, grp)
            inv.append({"head": h, "audio": "cached 16-bit renders", "variant": v, "clips": len(s), "max": s.max(), "p99": np.quantile(s, 0.99),
                        "median": np.median(s), "mean": s.mean()})
        for v in ("fp32", "fp32 + norm"):
            dd = diag[v]
            P = np.concatenate([stores[v].loc[bid, pcols(h)].to_numpy(float)] +
                               [dd.loc[[f"floatgain={gtok(g)}|{c}" for c in clip_ids], pcols(h)].to_numpy(float) for g in GAINS])
            grp = np.tile(np.arange(len(bid)), 1 + len(GAINS))
            s = within_group_spread(P, grp)
            inv.append({"head": h, "audio": "in-memory float gain (diagnostic)", "variant": v, "clips": len(s), "max": s.max(),
                        "p99": np.quantile(s, 0.99), "median": np.median(s), "mean": s.mean()})
    inv = pd.DataFrame(inv)
    # audio-level facts about the renders: peak protection and 16-bit requantisation after standardisation
    aud = []
    bw = {r.neutral_clip_id: read_16k(r.path) for r in base.itertuples()}
    for g in GAINS:
        gi = gain[gain["setting_id"] == f"gain_db={gtok(g)}"]
        peaks, ratio_err, std_err, lens = [], [], [], []
        for r in gi.itertuples():
            y, x = read_16k(r.path), bw[r.neutral_clip_id]
            lens.append(len(y) == len(x))
            peaks.append(float(np.abs(y).max()))
            a = float(np.dot(x, y) / np.dot(x, x))  # applied scale
            ratio_err.append(20 * np.log10(a))
            zx, zy = standardize(x), standardize(y)
            std_err.append(float(np.sqrt(np.mean((zy - zx) ** 2))))
        peaks, ratio_err, std_err = map(np.asarray, (peaks, ratio_err, std_err))
        aud.append({"gain_db": g, "items": len(gi), "same length as unedited": int(np.sum(lens)), "peak >= 0.998 (protection applied)": int((peaks >= 0.998).sum()),
                    "applied gain dB median": float(np.median(ratio_err)), "applied gain dB min": float(ratio_err.min()),
                    "applied gain dB max": float(ratio_err.max()),
                    "RMS(std(gain) - std(unedited)) median": float(np.median(std_err)), "max": float(std_err.max())})
    aud = pd.DataFrame(aud)
    # does the leftover spread under normalisation follow the requantisation residual? (per clip, max over gains)
    resid = np.zeros(len(clip_ids))
    for g in GAINS:
        gi = gain[gain["setting_id"] == f"gain_db={gtok(g)}"].set_index("neutral_clip_id").loc[clip_ids]
        resid = np.maximum(resid, [float(np.sqrt(np.mean((standardize(read_16k(p)) - standardize(bw[c])) ** 2))) for c, p in zip(clip_ids, gi["path"])])

    # ---------------------------------------------------------------- C. cost on CREMA-D
    cost_neu, cost_cr = [], []
    bsA = b
    for h in W2V2_HEADS:
        for v in VARIANTS:
            P = stores[v].loc[bid, pcols(h)].to_numpy(float)
            r = {"head": h, "variant": v, "n": len(P), **{f"mean p_{t}": P[:, i].mean() for i, t in enumerate(TARGETS4)},
                 "accuracy (argmax = neutral)": float((P.argmax(1) == 0).mean())}
            cost_neu.append(r)
        for v in ("fp32 + norm",):
            for ref in ("cached fp16", "fp32"):
                for i, t in enumerate(TARGETS4):
                    d = bsA.mean(vec(v, bid, f"{h}__p_{t}") - vec(ref, bid, f"{h}__p_{t}"))
                    rows.append(row("C CREMA-D 155 unedited neutral", h, f"{v} minus {ref}", f"mean p_{t}", "", d))
                acc = lambda vv: (stores[vv].loc[bid, pcols(h)].to_numpy(float).argmax(1) == 0).astype(float)  # noqa: E731
                rows.append(row("C CREMA-D 155 unedited neutral", h, f"{v} minus {ref}", "accuracy (neutral)", "", bsA.mean(acc(v) - acc(ref))))
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    cr = meta[(meta["split"] == "test") & meta["is_valid"] & meta["emotion"].isin(CODE)][["clip_id", "actor_id", "sentence", "emotion"]].copy()
    cr = cr.sort_values("clip_id").reset_index(drop=True)  # as hardening_table.cremad_scores
    cr["intended"] = cr["emotion"].map(CODE)
    if len(cr) != 698 or set(cr["clip_id"]) != set(sets["cremad"]["item_id"]):
        raise SystemExit("CREMA-D test clip set differs from the hardening manifest")
    bs2 = ClusterBootstrap(cr["actor_id"].to_numpy(), N_BOOT, seed=2)
    truth = cr["intended"].to_numpy()
    cm = {}
    for h in W2V2_HEADS:
        for v in VARIANTS:
            P = stores[v].loc[cr["clip_id"], pcols(h)].to_numpy(float)
            pred = np.array(TARGETS4)[P.argmax(1)]
            m = class_metrics(bs2, pred, truth)
            m["WA"] = bs2.ratio((pred == truth).astype(float), np.ones(len(truth)))
            cm[(h, v)] = m
            r = {"head": h, "variant": v, "n": len(P), **{f"mean p_{t}": P[:, i].mean() for i, t in enumerate(TARGETS4)},
                 **{f"mean p_{t} on {t} clips": P[truth == t, i].mean() for i, t in enumerate(TARGETS4)},
                 "UA": ci_str(m["UA"], 3, False), "WA": ci_str(m["WA"], 3, False), **{f"recall {t}": m[t].point for t in TARGETS4}}
            cost_cr.append(r)
            for k in ("UA", "WA", *TARGETS4):
                rows.append(row("C CREMA-D 698 test clips", h, v, "recall " + k if k in TARGETS4 else k, "", m[k]))
        for a, bb in (("fp32 + norm", "cached fp16"), ("fp32 + norm", "fp32"), ("fp32", "cached fp16")):
            for k in ("UA", "WA", *TARGETS4):
                rows.append(row("C CREMA-D 698 test clips", h, f"{a} minus {bb}", "recall " + k if k in TARGETS4 else k, "", cm[(h, a)][k] - cm[(h, bb)][k]))
    val = pd.read_csv(out / "hardening_clean_accuracy_validity.csv")
    # ---------------------------------------------------------------- D. IEMOCAP Session 5
    s5 = sets["s5"].sort_values("utt_id")
    utts = s5["utt_id"].tolist()
    bsD = ClusterBootstrap([dialogue(u) for u in utts], N_BOOT, seed=0)
    s5rows, s5m = [], {}
    jd = paths.results / "hardening" / "judges"
    for h in W2V2_HEADS:
        runs = pd.read_csv(jd / h / "runs.csv")
        seed = int(runs.loc[runs["selected"].astype(bool), "seed"].iloc[0])
        sp = pd.read_parquet(jd / h / "s5_predictions.parquet")
        sp = sp[sp["seed"] == seed].set_index("utt_id").loc[utts]
        truth5 = sp["true"].to_numpy()
        if not (s5.set_index("utt_id").loc[utts, "label4"].to_numpy() == truth5).all():
            raise SystemExit("S5 labels differ between the feature index and the stored predictions")
        preds = {"stored (training pipeline: fp16 features, selected seed)": sp["pred"].to_numpy()}
        probs = {"stored (training pipeline: fp16 features, selected seed)": sp[[f"p_{t}" for t in TARGETS4]].to_numpy(float)}
        for v in ("fp32", "fp32 + norm"):
            P = stores[v].loc[utts, pcols(h)].to_numpy(float)
            probs[v], preds[v] = P, np.array(TARGETS4)[P.argmax(1)]
        for v, pred in preds.items():
            m = class_metrics(bsD, pred, truth5)
            m["WA"] = bsD.ratio((pred == truth5).astype(float), np.ones(len(truth5)))
            s5m[(h, v)] = m
            agree = float((pred == preds["stored (training pipeline: fp16 features, selected seed)"]).mean())
            s5rows.append({"head": h, "variant": v, "n": len(pred), "UA": ci_str(m["UA"], 3, False), "WA": ci_str(m["WA"], 3, False),
                           **{f"recall {t}": m[t].point for t in TARGETS4}, "argmax agreement with stored": agree,
                           "mean |dp| vs stored": float(np.abs(probs[v] - probs["stored (training pipeline: fp16 features, selected seed)"]).mean())})
            for k in ("UA", "WA"):
                rows.append(row("D IEMOCAP S5", h, v, k, "", m[k]))
        for a, bb in (("fp32 + norm", "fp32"), ("fp32", "stored (training pipeline: fp16 features, selected seed)")):
            for k in ("UA", "WA"):
                rows.append(row("D IEMOCAP S5", h, f"{a} minus {bb}", k, "", s5m[(h, a)][k] - s5m[(h, bb)][k]))
    s5df = pd.DataFrame(s5rows)

    # ---------------------------------------------------------------- write
    csv = pd.DataFrame(rows)
    csv.to_csv(out / OUT_NAMES[1], index=False, float_format="%.6f")
    L = ["# wav2vec2-base Part B heads: per-clip input normalisation and gain sensitivity", "", "## What was done", "",
         "- Heads: w2v2_iemocap_baseline, w2v2_iemocap_hardened (checkpoints/judges/*.pt). **No head was retrained**; the heads were "
         "trained on features from the unnormalised path, so normalised input is a distribution shift for them.",
         "- Precision: exact fp32 for every new score (Recognizer fp16 autocast off; `torch.backends.cuda.matmul.allow_tf32` and "
         "`torch.backends.cudnn.allow_tf32` False). 'cached fp16' = the existing hard_w2v2 shards (fp16 autocast, the numbers in "
         "hardening_static.md). 'fp32' = same path, unnormalised, fp32 (separates precision from normalisation).",
         "- Normalisation ('fp32 + norm'): per-clip zero-mean / unit-variance of the input waveform, `(x - mean(x)) / sqrt(var(x) + 1e-7)` "
         "over the whole clip (the HF Wav2Vec2FeatureExtractor `do_normalize` formula), applied immediately before the backbone "
         "(before padding) by setting `Wav2Vec2Backbone.do_normalize = True` (src/serhack/recognizers/backbones.py lines 82-83).",
         f"- Items: 155 unedited CREMA-D test neutral clips; 930 cached gain-only sweep renders (gain_db in {GAINS}, 155 each; "
         "cached 16-bit WAVs, not re-rendered); 698 CREMA-D test clips (data_cache/hardening/cremad_test_manifest.parquet); "
         f"{len(utts)} IEMOCAP Session 5 utterances (the head-training index, audio loaded with load_audio as in extraction). "
         "Diagnostic only: the 155 unedited clips scaled in memory by exact float gains (no requantisation, no peak protection).",
         "- Statistics: the A2 block of scripts/hardening_analysis.py re-run through serhack.w2v2_precision.gain_block (same "
         "linear_slope / tv_shift / mean_dists / ClusterBootstrap.mean): change vs the unedited clip under the same variant; "
         "slope = OLS over -9..+9 dB including (0, 0); TV per dB = mean over the six settings of TV/|gain|. 95% actor-clustered "
         "bootstrap, 13 actors, 10,000 draws, seed 0 (identical draws to HCtx.bsA, so variant differences are paired). CREMA-D "
         "698-clip metrics: actor bootstrap seed 2 (as hardening_table.py); Session 5: dialogue-clustered bootstrap seed 0, 10,000 draws.", "",
         "## What the current wav2vec2 path does to the waveform", "",
         "- `src/serhack/recognizers/backbones.py` lines 47-48: `fe = Wav2Vec2FeatureExtractor.from_pretrained(...)`; "
         "`self.do_normalize = bool(fe.do_normalize)`. Lines 82-83: `if self.do_normalize: wavs = [(w - w.mean()) / np.sqrt(w.var() + 1e-7) for w in wavs]`.",
         "- The checkpoint `superb/wav2vec2-base-superb-er` (revision 5342d99f..., configs/models.yaml lines 11-16) ships "
         "`preprocessor_config.json` with `\"do_normalize\": false`, so this line is skipped: **no per-clip zero-mean/unit-variance, "
         "peak or RMS normalisation is applied, in scoring or in training-feature extraction** (scripts/hardening.py lines 173-184 "
         "`cmd_extract` uses the same `make_backbone(...).layer_means` under fp16 autocast; scripts/extract_features.py lines 63-79 likewise). "
         "Waveforms reach the model as read from file (sf.read float32 in sweep_score.py; load_audio for IEMOCAP extraction), zero-padded.",
         "- Not a waveform normalisation but relevant: the model config has `feat_extract_norm: \"group\"` and `conv_bias: false`, so "
         "the first conv layer is followed by GroupNorm with one group per channel, i.e. each channel of the first conv output is "
         "normalised over time per clip (backbones.py lines 55-79 replace it with a masked per-clip version over valid frames). "
         "With a bias-free conv this would make the network invariant to a global input scale except through GroupNorm's eps "
         "(1e-5); on CREMA-D levels the conv0 channel variances are of the order of that eps, so it is not (section E).",
         "- Because the path does not already standardise, the requested zero-mean/unit-variance test was run (not the RMS fallback).", "",
         "## A. Gain sensitivity: unnormalised (cached) vs normalised", ""]
    for h in W2V2_HEADS:
        t = []
        for m in [*(f"p_{c}" for c in TARGETS4), "TV"]:
            r = {"measure": ("TV per dB" if m == "TV" else f"slope per dB {m}")}
            for v in VARIANTS:
                r[v] = ci_str(res[(h, v)][("slope", m)])
            r["norm - cached"] = ci_str(res[(h, "fp32 + norm")][("slope", m)] - res[(h, "cached fp16")][("slope", m)])
            r["norm - fp32"] = ci_str(res[(h, "fp32 + norm")][("slope", m)] - res[(h, "fp32")][("slope", m)])
            r["fp32 - cached"] = ci_str(res[(h, "fp32")][("slope", m)] - res[(h, "cached fp16")][("slope", m)])
            t.append(r)
        L += [f"### {h}", "", md_table(pd.DataFrame(t)), ""]
    L += ["Change vs unedited at -9 and +9 dB (p_happy, p_angry, TV):", ""]
    t = []
    for h in W2V2_HEADS:
        for v in VARIANTS:
            t.append({"head": h, "variant": v, **{f"{m} @ {g:+d} dB": ci_str(res[(h, v)][(g, m)]) for g in (-9, 9) for m in ("p_happy", "p_angry", "TV")}})
    L += [md_table(pd.DataFrame(t)), "",
          "Reproduction check: the cached-fp16 slopes recomputed here vs `hardening_static.csv` (A2 gain, slope rows):", "",
          md_table(repro), "",
          "## B. Is gain removed? Spread of each clip's 4-class probabilities across its 7 levels (0 dB + six gains)", "",
          "Per clip: max over classes of (max - min over the 7 levels) of p. Then max / 99th percentile / median / mean over the 155 clips.", "",
          md_table(inv), "",
          "Audio facts of the cached gain renders (serhack.prosody.edit.apply_level_edits: `out * 10**(g/20)`, then "
          "serhack.utils.audio.prevent_clipping, which rescales the whole clip to peak 0.999 only if its peak exceeds 0.999; written "
          "as 16-bit PCM by scripts/sweep_render.py line 75). Applied gain = least-squares scale of the render on the unedited clip. "
          "Last two columns: RMS difference between the standardised render and the standardised unedited clip (unit-variance "
          "units), i.e. what normalisation cannot remove.", "", md_table(aud), "",
          f"Per clip, Spearman correlation between that residual (max over gains) and the normalised spread: "
          + ", ".join(f"{h}: {pd.Series(resid).corr(pd.Series(_spread), method='spearman'):.3f}" for h, _spread in
                      ((h, within_group_spread(np.concatenate([stores['fp32 + norm'].loc[bid, pcols(h)].to_numpy(float)] +
                                                              [stores['fp32 + norm'].loc[gid[g], pcols(h)].to_numpy(float) for g in GAINS]),
                                               np.tile(np.arange(len(bid)), 1 + len(GAINS)))) for h in W2V2_HEADS)) + ".", "",
          "## C. Cost of normalisation on CREMA-D", "", "155 unedited test neutral clips (accuracy = share with argmax neutral):", "",
          md_table(pd.DataFrame(cost_neu)), "",
          "Normalised minus unnormalised on these clips (actor bootstrap):", "",
          md_table(pd.DataFrame([{"head": r["head"], "comparison": r["variant"], "measure": r["measure"],
                                  "estimate [95% CI]": f"{r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"}
                                 for r in rows if r["section"] == "C CREMA-D 155 unedited neutral"])), "",
          "698 CREMA-D test clips vs intended labels (UA/WA with 95% actor-clustered CIs, seed 2):", "", md_table(pd.DataFrame(cost_cr)), "",
          "Differences (paired draws):", "",
          md_table(pd.DataFrame([{"head": r["head"], "comparison": r["variant"], "measure": r["measure"],
                                  "estimate [95% CI]": f"{r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"}
                                 for r in rows if r["section"] == "C CREMA-D 698 test clips" and "minus" in r["variant"]])), "",
          "Cached UA in hardening_clean_accuracy_validity.csv for reference: " +
          ", ".join(f"{h}: {val[(val['head'] == h)]['UA_vs_intended'].iloc[0]}" for h in W2V2_HEADS) + ".", "",
          "## D. Cost on IEMOCAP Session 5 (dialogue-clustered bootstrap)", "",
          f"Session 5 audio is local ({len(utts)} utterances, {s5['duration'].sum() / 3600:.2f} h); both fp32 variants were scored "
          "live. 'stored' = the selected seed's predictions saved by head training (fp16-autocast features stored as fp16), for reference.", "",
          md_table(s5df), "", "Differences (paired dialogue draws):", "",
          md_table(pd.DataFrame([{"head": r["head"], "comparison": r["variant"], "measure": r["measure"],
                                  "estimate [95% CI]": f"{r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"}
                                 for r in rows if r["section"] == "D IEMOCAP S5" and "minus" in r["variant"]])), ""]
    fv, fs = root / "eps_probe_variance.csv", root / "eps_probe_spread.csv"
    if fv.is_file() and fs.is_file():
        L += ["## E. Diagnostic: where the unnormalised path's gain sensitivity enters", "",
              "Section B shows the unnormalised fp32 model moving by up to ~0.87 in probability under exact in-memory float "
              "gain (no requantisation, no peak protection), although conv0 has no bias and is followed by per-channel GroupNorm. "
              "Per-channel variance of the first conv output (155 unedited clips x 512 channels, scaled in memory) against the "
              "GroupNorm eps:", "", md_table(pd.read_csv(fv), nd=6), "",
              "Within-clip spread over in-memory float gains -9 / 0 / +9 dB (fp32, unnormalised), GroupNorm eps as shipped vs "
              "eps set to 1e-12 (diagnostic only; not a scoring configuration):", "", md_table(pd.read_csv(fs), nd=6), ""]
    (out / OUT_NAMES[0]).write_text("\n".join(L), encoding="utf-8")
    log.info("wrote %s", [str(out / n) for n in OUT_NAMES])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    paths = load_paths()
    sets = item_sets(paths)
    root = paths.results / "hardening" / "w2v2_precision" / "shards"
    if not args.report:
        score_all(paths, sets, root)
        eps_probe(sets, root)
    report(paths, sets, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
