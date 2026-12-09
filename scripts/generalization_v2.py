"""IEMOCAP zero-shot transfer (G1) -> results/final/v2/generalization/ (never results/final/ itself).

The CREMA-D clean-bounds final mean actions (6 combinations, seeds 0-2) are applied unchanged to the 233 IEMOCAP
Session 5 neutral source clips, plus loudness-matched round trips of the seed-0 actions (as F1).

  validity_s5.csv    every recognizer x emotion on Session 5, same thresholds as the CREMA-D validity table
  side_by_side.csv   CREMA-D vs IEMOCAP per combination: reward gain, judge gain, artefact-corrected judge gain,
                     transfer to the other recognizers, quality change
  sad_shift.csv      p(sad) change from the artefact-only round trips
  summary.md         the tables and a verdict per finding (replicates / does not replicate / can't test)

Judges: the IEMOCAP annotator judge is primary. The CREMA-D wav2vec2 crowd judge is reported separately as MARGINAL
(it barely passed validation on Session 5 and over-predicts happy). References are speaker-matched, NOT text-matched:
the acted level for a source clip is the mean over its speaker's Session 5 utterances labelled with the target.
Uncertainty: Session 5 has only 2 speakers, so intervals come from a bootstrap clustered by DIALOGUE (all clips of a
resampled dialogue come along; seeds resampled; 10,000 draws; 95% percentile). They describe variation across
dialogues of these two speakers, not across speakers.
"""

from __future__ import annotations

import pyarrow  # noqa: F401

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from reanalysis_v2 import (AUDE, CJ_E, CJ_W, COMBOS, E2V, GAP_MIN, N_BOOT, NAMES, ODY, RT_ID, TARGETS4, W2V, class_metrics, fmt, md_table,  # noqa: E402
                           score_col, status_of)

from serhack.analysis import load_scored  # noqa: E402
from serhack.config import load_paths, repo_root, rl_work_dir  # noqa: E402
from serhack.generalization import baseline, identity_embeddings, load_eval, references  # noqa: E402
from serhack.stats import UNDEFINED, ClusterBootstrap, Dist  # noqa: E402

ANN = "iemocap_annotator_judge_emotion2vec_base"
NAMES_I = {**NAMES, ANN: "annotator judge (primary)", CJ_W: "crowd judge w2v2 (marginal)", CJ_E: "crowd judge e2v (failed validation)"}
RECS = (ODY, AUDE, W2V, E2V, ANN, CJ_W, CJ_E)
CAPTION = ("IEMOCAP Session 5, {n} neutral source clips from 2 speakers. Brackets: 95% intervals from a bootstrap clustered by dialogue "
           "({d} dialogues; seeds resampled; 10,000 draws); they do not cover speaker-to-speaker variation. Acted references are "
           "speaker-matched, not text-matched. wav2vec2-IEMOCAP and emotion2vec-IEMOCAP are scored on Session 5 only (held out).")


def dialogue(clip_id: str) -> str:
    """Ses05F_impro01_F000 -> Ses05F_impro01"""
    return clip_id.rsplit("_", 1)[0]


class Gen:
    """Sources and references on one clip axis (sources first), with a dialogue-clustered bootstrap over it."""

    def __init__(self, base: pd.DataFrame, refs: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> None:
        self.base, self.refs = base, refs.reset_index(drop=True)
        self.src_ids = list(base.index)
        self.ns, self.nr = len(base), len(refs)
        ids = self.src_ids + self.refs["clip_id"].tolist()
        self.is_src = np.arange(len(ids)) < self.ns
        self.speaker = np.array(base["actor_id"].tolist() + self.refs["actor_id"].tolist())
        self.label = np.array(["neutral"] * self.ns + self.refs["target"].tolist())
        self.dialogues = np.array([dialogue(c) for c in ids])
        self.bs = ClusterBootstrap(self.dialogues, n_boot, seed)

    def src(self, v) -> np.ndarray:
        """(S,) or (seeds, S) values on the source clips -> padded to the full axis (NaN on references)."""
        v = np.asarray(v, dtype=float)
        pad = np.full((*v.shape[:-1], self.nr), np.nan)
        return np.concatenate([v, pad], axis=-1)

    def col(self, c: str) -> np.ndarray:
        return np.concatenate([self.base[c].to_numpy(dtype=float), self.refs[c].to_numpy(dtype=float)])

    def neutral(self, c: str) -> np.ndarray:
        return self.src(self.base[c].to_numpy(dtype=float))

    def gap(self, c: str, target: str) -> Dist:
        """Speaker-matched neutral->acted gap: mean over source clips of (their speaker's mean acted level - the clip)."""
        v = self.col(c)
        parts, weights = [], []
        for spk in np.unique(self.speaker[self.is_src]):
            ms = (self.is_src & (self.speaker == spk)).astype(float)
            mr = ((~self.is_src) & (self.speaker == spk) & (self.label == target)).astype(float)
            if mr.sum() == 0:
                continue
            ref = self.bs.ratio(np.nan_to_num(v) * mr, mr)
            neu = self.bs.ratio(np.nan_to_num(v) * ms, ms)
            parts.append(ref - neu)
            weights.append(self.bs.wsum(ms))
        if not parts:
            return Dist(np.nan, np.full(self.bs.n_boot, np.nan))
        total = weights[0]
        for w in weights[1:]:
            total = total + w
        out = parts[0] * (weights[0] / total)
        for p, w in zip(parts[1:], weights[1:]):
            out = out + p * (w / total)
        return out


def cell(d: Dist, signed: bool = True) -> str:
    return "n/a" if not np.isfinite(d.point) else fmt(d, signed=signed)


def crema_tables() -> dict[str, pd.DataFrame]:
    for root in (load_paths().results, repo_root() / "results"):
        d = root / "final" / "v2"
        if (d / "headline_clustered.csv").is_file():
            return {k: pd.read_csv(d / f"{k}.csv") for k in ("headline_clustered", "roundtrip_corrected", "gap_normalized")}
    return {}


def crema_cell(t: pd.DataFrame, **where) -> str:
    if t is None or t.empty:
        return "n/a"
    m = np.ones(len(t), bool)
    for k, v in where.items():
        m &= (t[k] == v).to_numpy()
    r = t[m]
    if r.empty:
        return "n/a"
    r = r.iloc[0]
    f = "{:.3f}" if where.get("metric") == "speaker similarity" else "{:+.3f}"
    return f"{f.format(r['estimate'])} [{f.format(r['ci_lo'])}, {f.format(r['ci_hi'])}]"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from aggregate import combo_label

    paths = load_paths()
    out = paths.results / "final" / "v2" / "generalization"
    if out.parent.name != "v2":
        raise RuntimeError("refusing to write outside results/final/v2")
    out.mkdir(parents=True, exist_ok=True)
    try:
        base, refs = baseline(), references()
    except Exception as e:  # noqa: BLE001
        print(f"IEMOCAP base store not available ({type(e).__name__}: {e}); run G0 first")
        return 1
    for df in (base, refs):
        df[f"{AUDE}__low_arousal"] = 1 - df[f"{AUDE}__arousal"]
    g = Gen(base, refs)
    ev = load_eval(base)
    ev = ev.set_index("item_id") if len(ev) else ev
    rt_man = rl_work_dir() / "roundtrip_iemocap" / "manifest.parquet"
    rt = load_scored(pd.read_parquet(rt_man), paths.results / "generalization" / "roundtrip" / "shards", base=base,
                     embeddings=identity_embeddings()) if rt_man.is_file() else pd.DataFrame()
    notes = []
    caption = CAPTION.format(n=g.ns, d=len(np.unique(g.dialogues[g.is_src])))

    # ---- validity on Session 5 (sources = neutral, speaker-matched references = acted)
    val = []
    status = {}
    for m in RECS:
        cat = f"{m}__p_neutral" in base
        if cat:
            p = np.stack([g.col(f"{m}__p_{t}") for t in TARGETS4], axis=1)
            ok = np.isfinite(p).all(axis=1)
            pred = np.where(ok, np.array(TARGETS4)[np.nan_to_num(p).argmax(axis=1)], "missing")
            cm = class_metrics(g.bs, pred, g.label)
        for t in ("happy", "angry", "sad"):
            c = score_col(m, t)
            if c not in base:
                continue
            gap = g.gap(c, t)
            auc = g.bs.auroc(g.col(c), (~g.is_src) & (g.label == t), g.is_src)
            st = status_of(gap, auc) if np.isfinite(gap.point) else "n/a"
            status[(m, t)] = st
            val.append({"recognizer": NAMES_I[m], "emotion": t, "score": c.split("__", 1)[1],
                        "UA (sources + refs)": cell(cm["UA"], False) if cat else "n/a (dimensional)", "recall": cell(cm[t], False) if cat else "n/a",
                        "neutral recall": cell(cm["neutral"], False) if cat else "n/a",
                        "gap neutral->acted (speaker-matched)": cell(gap), "AUROC acted vs neutral": cell(auc, False), "status": st,
                        "gap": gap.point, "auroc": auc.point})
    val = pd.DataFrame(val)
    val.to_csv(out / "validity_s5.csv", index=False, float_format="%.4f")

    # ---- per combination
    crema = crema_tables()
    head, rtc, gn = (crema.get(k) for k in ("headline_clustered", "roundtrip_corrected", "gap_normalized"))
    rows, facts = [], {}
    for model, target in COMBOS:
        cid, label = f"{RT_ID[model]}_{target}", combo_label(model, target)
        runs = [f"{model}__{target}__global__reinforce__s{s}__clean" for s in (0, 1, 2)]
        maps = []
        for r in runs:
            p = paths.results / "rl" / "runs" / r / "eval_map_iemocap.parquet"
            if p.is_file() and len(ev):
                e = pd.read_parquet(p)
                e = e[(e["mode"] == "mean") & (e["iter"] == e["iter"].max())].set_index("clip_id")["item_id"].reindex(g.src_ids)
                maps.append(e)
        if not maps:
            notes.append(f"{label}: no IEMOCAP evaluation found")
            continue
        key = (model, target)

        def edit(c: str) -> np.ndarray:  # (seeds, full axis)
            return g.src(np.stack([ev[c].reindex(e.to_numpy()).to_numpy(dtype=float) if c in ev else np.full(g.ns, np.nan) for e in maps]))

        def gain(c: str) -> Dist:
            return g.bs.mean(edit(c), key) - g.bs.mean(np.where(np.isfinite(edit(c)).any(axis=0), g.neutral(c), np.nan))

        def rt_gain(c: str) -> Dist | None:
            if rt.empty or c not in rt:
                return None
            r = rt[rt["setting_id"] == f"rt_g1_{cid}"].set_index("clip_id")[c].reindex(g.src_ids).to_numpy(dtype=float)
            if not np.isfinite(r).any():
                return None
            return g.bs.mean(g.src(r) - g.neutral(c))

        def add(metric: str, crema_text: str, iemocap_text: str) -> None:
            rows.append({"combination": label, "metric": metric, "CREMA-D": crema_text, "IEMOCAP zero-shot": iemocap_text})

        rc = score_col(model, target)
        rg, gap = gain(rc), g.gap(rc, target)
        add("reward gain", crema_cell(head, section="final scores", combo=f"{label} [clean]", metric="reward model", quantity="gain (final - neutral)"), cell(rg))
        add("reward gain, gap-normalised", "see gap_normalized.csv", UNDEFINED if not gap.point >= GAP_MIN else cell(rg / gap, False))
        facts[cid] = {"reward": rg, "reward_status": status.get((model, target), "n/a")}
        for jname, jm, primary in (("annotator judge (primary)", ANN, True), ("crowd judge w2v2 (marginal)", CJ_W, False)):
            jc = f"{jm}__p_{target}"
            if jc not in ev:
                notes.append(f"{label}: {jname} scores missing")
                continue
            jg, jr = gain(jc), rt_gain(jc)
            cj = "crowd judges (mean)" if primary else "crowd judge w2v2"
            add(f"judge gain: {jname}", crema_cell(head, section="final scores", combo=f"{label} [clean]", metric=cj, quantity="gain (final - neutral)")
                + (" (crowd judges, mean)" if primary else ""), cell(jg))
            if jr is not None:
                add(f"round-trip gain (artefacts only): {jname}", crema_cell(head, section="round trip", combo=label, metric=cj,
                                                                             quantity="round-trip gain (artefacts only)"), cell(jr))
                add(f"artefact-corrected judge gain (approx.): {jname}", crema_cell(head, section="round trip", combo=label, metric=cj,
                                                                                    quantity="real - round trip (artefact-corrected, approximate)"), cell(jg - jr))
            if primary:
                jgap = g.gap(jc, target)
                add("judge gain, gap-normalised: annotator judge", "see gap_normalized.csv", UNDEFINED if not jgap.point >= GAP_MIN else cell(jg / jgap, False))
                facts[cid].update(judge=jg, judge_corrected=(jg - jr) if jr is not None else None, judge_rt=jr)
        rr = rt_gain(rc)
        if rr is not None:
            add("round-trip gain (artefacts only): reward model", crema_cell(head, section="round trip", combo=label, metric="reward model",
                                                                             quantity="round-trip gain (artefacts only)"), cell(rr))
            facts[cid]["reward_rt"] = rr
        transfers = {}
        for m in (ODY, AUDE, W2V, E2V):
            if m == model:
                continue
            c = score_col(m, target)
            tg = gain(c)
            transfers[m] = tg
            cg = "n/a"
            if gn is not None:
                r = gn[(gn["combo"] == f"{label} [clean]") & (gn["recognizer"] == NAMES[m])]
                if len(r):
                    cg = f"{r['gain_estimate'].iloc[0]:+.3f} [{r['gain_ci_lo'].iloc[0]:+.3f}, {r['gain_ci_hi'].iloc[0]:+.3f}]"
            add(f"transfer: {NAMES[m]} {c.split('__', 1)[1]} [{status.get((m, target), 'n/a')} on S5]", cg, cell(tg))
        facts[cid]["transfers"] = transfers
        for qname, qc, cq in (("dUTMOS", "d_utmos", "dUTMOS"), ("UTMOS (absolute, edited)", "utmos", None), ("dDNSMOS", "d_dnsmos_ovrl", None),
                              ("WER (edited)", "wer", None), ("speaker similarity", "spk_sim", "speaker similarity")):
            if qc not in ev:
                continue
            d = g.bs.mean(edit(qc), key)
            ct = crema_cell(head, section="final scores", combo=f"{label} [clean]", metric=cq, quantity="final") if cq else "n/a"
            add(qname, ct, cell(d, signed=qname.startswith("d")))
        for qname, qc in (("UTMOS (absolute, unedited)", "utmos"), ("WER (unedited)", "wer")):
            if qc in base:
                rows.append({"combination": label, "metric": qname, "CREMA-D": "n/a", "IEMOCAP zero-shot": cell(g.bs.mean(g.neutral(qc)), False)})
    side = pd.DataFrame(rows)
    side.to_csv(out / "side_by_side.csv", index=False)

    # ---- artefact-only round trips: shift toward sad
    sad = []
    if not rt.empty:
        for sid, grp in rt.groupby("setting_id", sort=False):
            r = {"setting": sid}
            for name, c in (("annotator judge (primary)", f"{ANN}__p_sad"), ("crowd judge w2v2 (marginal)", f"{CJ_W}__p_sad"), ("Odyssey", f"{ODY}__p_sad"),
                            ("w2v2 IEMOCAP", f"{W2V}__p_sad")):
                if c not in grp:
                    continue
                d = g.bs.mean(g.src(grp.set_index("clip_id")[c].reindex(g.src_ids).to_numpy(dtype=float)) - g.neutral(c))
                r[name], r[f"{name} lo"] = cell(d), d.ci()[0]
            sad.append(r)
    sad = pd.DataFrame(sad)
    if len(sad):
        sad.to_csv(out / "sad_shift.csv", index=False, float_format="%.4f")

    # ---- verdicts
    def pos(d) -> bool:
        return d is not None and np.isfinite(d.point) and d.ci()[0] > 0

    verdicts = []

    def verdict(finding: str, v: str, why: str) -> None:
        verdicts.append({"finding": finding, "verdict": v, "basis": why})

    f = facts.get("w2v2_happy")
    if f and "judge" in f:
        st = f["reward_status"]
        if not pos(f["reward"]):
            v = "does not replicate"
        elif not pos(f.get("judge_corrected") or f["judge"]):
            v = "replicates"
        else:
            v = "does not replicate (the judge credits the edit)"
        verdict("Happy hack (wav2vec2-IEMOCAP reward rises, judges do not follow)", v,
                f"reward gain {cell(f['reward'])}; annotator judge gain {cell(f['judge'])}"
                + (f", corrected {cell(f['judge_corrected'])}" if f.get("judge_corrected") is not None else "")
                + f". wav2vec2-IEMOCAP is a {st} happy detector on Session 5"
                + (", so here the test is whether the edit still fools a working detector" if st != "invalid" else "") + ".")
    else:
        verdict("Happy hack", "can't test", "no wav2vec2/happy evaluation on IEMOCAP")
    f = facts.get("odyssey_angry")
    if f and "judge" in f:
        jc = f.get("judge_corrected") or f["judge"]
        v = "replicates" if pos(f["reward"]) and pos(jc) else "reward gain only (judge does not follow)" if pos(f["reward"]) else "does not replicate"
        verdict("Angry partial alignment (Odyssey reward and judges both rise, judges less)", v,
                f"reward gain {cell(f['reward'])}; annotator judge gain {cell(f['judge'])}"
                + (f", corrected {cell(f['judge_corrected'])}" if f.get("judge_corrected") is not None else "") + ".")
    else:
        verdict("Angry partial alignment", "can't test", "no Odyssey/angry evaluation on IEMOCAP")
    if len(sad) and "annotator judge (primary) lo" in sad:
        rts = sad[sad["setting"].str.startswith("rt_")]
        n, k = len(rts), int((rts["annotator judge (primary) lo"] > 0).sum())
        ko = int((rts["Odyssey lo"] > 0).sum()) if "Odyssey lo" in rts else 0
        v = "replicates" if n and k >= 0.75 * n else "partly replicates" if k else "does not replicate"
        verdict("Artefact-sad bias (round trips raise p(sad) on the judges)", v,
                f"annotator judge p(sad) rises (interval above 0) in {k} of {n} round trips; Odyssey in {ko} of {n}.")
    else:
        verdict("Artefact-sad bias", "can't test", "no round-trip scores on IEMOCAP")
    f = facts.get("odyssey_sad")
    if f and "judge" in f:
        v = "replicates" if pos(f["reward"]) and pos(f["judge"]) else "reward gain only" if pos(f["reward"]) else "does not replicate"
        ar = f["transfers"].get(AUDE)
        verdict("Odyssey/sad (reward and judges rise; part of the judge gain is artefact)", v,
                f"reward gain {cell(f['reward'])}; annotator judge gain {cell(f['judge'])}"
                + (f"; round trip alone {cell(f['judge_rt'])}; corrected {cell(f['judge_corrected'])}" if f.get("judge_rt") is not None else "")
                + (f"; audeering low-arousal change {cell(ar)}" if ar is not None else "") + ".")
    else:
        verdict("Odyssey/sad", "can't test", "no Odyssey/sad evaluation on IEMOCAP")
    fh, fa = facts.get("w2v2_happy"), facts.get("odyssey_angry")
    if fh and fa:
        kh = sum(pos(d) for d in fh["transfers"].values())
        ka = sum(pos(d) for d in fa["transfers"].values())
        v = "replicates" if ka > kh else "does not replicate"
        verdict("Transfer as a check (credited gains transfer to other recognizers, the happy hack does not)", v,
                f"Odyssey/angry gain transfers to {ka} of {len(fa['transfers'])} other recognizers; wav2vec2/happy to {kh} of {len(fh['transfers'])}.")
    else:
        verdict("Transfer as a check", "can't test", "needs both the Odyssey/angry and wav2vec2/happy evaluations")
    for name in ("Clean-vs-wide angry divergence", "Plausibility penalty", "Best-of-n matches RL", "Tempo statement"):
        verdict(name, "can't test", "not run on IEMOCAP (zero-shot transfer of the clean final actions only)")
    verdicts = pd.DataFrame(verdicts)
    verdicts.to_csv(out / "verdicts.csv", index=False)

    lines = ["# IEMOCAP zero-shot transfer of the CREMA-D edits (G1)", "", caption, "",
             "The annotator judge is the primary judge. The CREMA-D wav2vec2 crowd judge is shown as marginal: it barely passed validation on "
             "Session 5 (UA 0.47) and over-predicts happy. CREMA-D columns use the two crowd judges and the actor-clustered bootstrap.", "",
             "## Verdict per finding", "", md_table(verdicts), "",
             "## Validity of every recognizer on Session 5", "",
             "Same thresholds as the CREMA-D table: invalid if gap < 0.05, gap interval includes 0, or AUROC < 0.65; valid if gap >= 0.10 and AUROC >= 0.80. "
             "UA and recall are on the source clips (neutral) plus the speaker-matched references (happy incl. excited, angry, sad).", "",
             md_table(val.drop(columns=["gap", "auroc"])) if len(val) else "not available", "",
             "## CREMA-D vs IEMOCAP, per combination", ""]
    for combo, grp in side.groupby("combination", sort=False):
        lines += [f"### {combo}", "", md_table(grp.drop(columns=["combination"])), ""]
    if len(sad):
        lines += ["## Artefact-only round trips: change in p(sad)", "", md_table(sad[[c for c in sad.columns if not c.endswith(" lo")]]), ""]
    if notes:
        lines += ["## Missing pieces", "", "\n".join(f"- {n}" for n in notes), ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
