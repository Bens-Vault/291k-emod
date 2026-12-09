"""Sanity check of every scored, non-excluded recognizer on real CREMA-D ANG/HAP/NEU/SAD clips (CPU only).

Needs results/sanity/scores/<recognizer>_cremad.parquet from score_cremad.py and the IEMOCAP judges'
results/judges/<judge>/metrics.json. Writes tables, figures and report.txt to results/sanity/.

Recognizers with ``role: excluded_contaminated`` in configs/models.yaml are skipped. Actor-restricted
judges (CREMA-D crowd judges) are scored on test actors only, so they appear in test-scope tables.
Dimensional-only models (no probs4) appear only in the dimensional neutral->acted table.

Reference labels:
  intended - the emotion the actor was asked to portray
  crowd    - the rebuilt audio-only majority vote. Only clips whose majority is a single label
             among the four targets are kept; ties and DIS/FEA majorities are excluded.
The crowd itself is also scored against the intended label (ties and DIS/FEA count as wrong),
which gives a human audio-only baseline.

Neutral -> acted gap (test actors): for each target emotion e in {happy, angry, sad}, the mean
probability of e on NEU clips vs on the same actor's same-sentence acted e clips (IEO's LO/MD/HI
references are averaged per neutral clip). The gap is the headroom a prosody-editing agent could chase.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from serhack.config import load_paths
from serhack.data.cremad import crowd_soft_labels
from serhack.metrics.classification import cohen_kappa, confusion, per_class_recall, ua, wa
from serhack.recognizers.base import TARGETS
from serhack.recognizers.registry import load_models_config

CREMAD_TO_TARGET = {"NEU": "neutral", "HAP": "happy", "ANG": "angry", "SAD": "sad"}
GAP_EMOTIONS = (("HAP", "happy"), ("ANG", "angry"), ("SAD", "sad"))
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical slots 1-4 (light surface)
CROWD = "crowd (audio-only majority)"
CROWD_VOTES = "crowd (vote share)"
GAP_FLAG = 0.15  # UA gap that triggers a leakage flag
# Held-out IEMOCAP Session 5 4-class UA above this is implausible without having trained on it
# (strong published speaker-independent systems sit around 0.75-0.80).
IEMOCAP_PLAUSIBLE_MAX = 0.85


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: object = "") -> None:
        print(text)
        self.lines.append(str(text))

    def table(self, title: str, df: pd.DataFrame) -> None:
        self(f"\n{title}")
        self(df.to_string())


def crowd_label(majority) -> str:
    if majority is None or (isinstance(majority, float) and np.isnan(majority)) or ":" in str(majority):
        return "tie"
    return CREMAD_TO_TARGET.get(str(majority), "other")


def scores_table(meta: pd.DataFrame, scores: dict[str, pd.DataFrame], test_only: set[str]) -> pd.DataFrame:
    df = meta[["clip_id", "actor_id", "sentence", "emotion", "level", "split", "aud_majority", "aud_agreement"]].copy()
    df["intended"] = df["emotion"].map(CREMAD_TO_TARGET)
    df["crowd"] = df["aud_majority"].map(crowd_label)
    for name, s in scores.items():
        df = df.merge(s[["clip_id", "pred"]].rename(columns={"pred": name}), on="clip_id", how="left")
        must_have = df["split"] == "test" if name in test_only else np.ones(len(df), dtype=bool)
        if df.loc[must_have, name].isna().any():
            raise ValueError(f"{name}: missing scores for {int(df.loc[must_have, name].isna().sum())} clips")
    return df


def metric_rows(df: pd.DataFrame, names: list[str], ref: str) -> pd.DataFrame:
    rows = []
    for name in names:
        d = df if ref == "intended" else df[df["crowd"].isin(TARGETS)]
        if name == CROWD and ref == "crowd":
            continue
        pred = d["crowd"] if name == CROWD else d[name]
        r = per_class_recall(d[ref], pred, TARGETS)
        rows.append({"recognizer": name, "n": len(d), "UA": ua(d[ref], pred, TARGETS), "WA": wa(d[ref], pred),
                     **{f"recall_{t}": r[t] for t in TARGETS}})
    return pd.DataFrame(rows).set_index("recognizer").round(3)


def plot_confusions(df: pd.DataFrame, names: list[str], path, title: str) -> None:
    refs = [("intended", df), ("crowd", df[df["crowd"].isin(TARGETS)])]
    fig, axes = plt.subplots(len(refs), len(names), figsize=(3.1 * len(names), 6.2), squeeze=False)
    for r, (ref, d) in enumerate(refs):
        for c, name in enumerate(names):
            ax = axes[r, c]
            cm = confusion(d[ref], d[name], TARGETS).to_numpy()
            rown = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
            ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{rown[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if rown[i, j] > 0.55 else "#1a1a19")
            ax.set_xticks(range(4), [t[:3] for t in TARGETS], fontsize=8)
            ax.set_yticks(range(4), [t[:3] for t in TARGETS], fontsize=8)
            ax.set_xlabel("predicted", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{ref} label", fontsize=9)
            ax.set_title(f"{name}\nUA {ua(d[ref], d[name], TARGETS):.3f} (n={len(d)})", fontsize=8)
    fig.suptitle(title + " (row-normalized recall)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_levels(levels: pd.DataFrame, path) -> None:
    order = [lv for lv in ("LO", "MD", "HI", "XX") if lv in levels.columns]
    names = list(levels.index)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        xs = np.arange(len(order)) + (k - (len(names) - 1) / 2) * width
        vals = levels.loc[name, order].to_numpy(dtype=float)
        ax.bar(xs, vals, width=width - 0.02, color=SERIES[k % len(SERIES)], label=name, edgecolor="white", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="#4a4a48")
    ax.set_xticks(range(len(order)), order)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("accuracy vs intended")
    ax.set_title("CREMA-D ANG/HAP/SAD accuracy by intensity level (all splits; NEU excluded)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def neutral_acted_gap(values: pd.Series, refs: pd.DataFrame, emo_code: str) -> dict:
    """values: clip_id -> score. Mean over NEU clips of score(neutral) vs mean score of its acted refs."""
    r = refs[refs["ref_emotion"] == emo_code]
    acted = r.groupby("neutral_clip_id")["ref_clip_id"].apply(lambda ids: values.reindex(ids).mean())
    neutral = values.reindex(acted.index)
    ok = acted.notna() & neutral.notna()
    return {"n_neutral": int(ok.sum()), "neutral": float(neutral[ok].mean()), "acted": float(acted[ok].mean()),
            "gap": float((acted[ok] - neutral[ok]).mean())}


def main() -> int:
    paths = load_paths()
    out = paths.results / "sanity"
    score_dir = out / "scores"
    cfg = load_models_config()
    roles = {n: s.get("role") for n, s in cfg["recognizers"].items()}
    files = sorted(score_dir.glob("*_cremad.parquet"))
    if not files:
        print("no scores found; run scripts/score_cremad.py first", file=sys.stderr)
        return 1
    all_scores = {f.name.removesuffix("_cremad.parquet"): pd.read_parquet(f) for f in files}
    excluded = [n for n in all_scores if roles.get(n) == "excluded_contaminated" or n not in roles]
    scores = {n: s for n, s in all_scores.items() if n not in excluded}
    infos = {n: json.loads((score_dir / f"{n}_info.json").read_text(encoding="utf-8")) for n in scores}
    for n, info in infos.items():  # configs/models.yaml is authoritative for provenance flags
        spec = cfg["recognizers"][n]
        info.update({k: spec[k] for k in ("seen_cremad", "seen_iemocap") if k in spec})
        info["actor_restricted"] = bool(spec.get("restrict_to_split"))
    categorical = [n for n, s in scores.items() if "pred" in s]
    dimensional = [n for n, s in scores.items() if "pred" not in s]
    test_only = {n for n in categorical if infos[n].get("actor_restricted")}

    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    meta = meta[meta["is_valid"] & meta["emotion"].isin(CREMAD_TO_TARGET)]
    df = scores_table(meta, {n: scores[n] for n in categorical}, test_only)
    df.to_parquet(out / "predictions_cremad.parquet", index=False)
    r = Report()

    r("CREMA-D sanity check: ANG/HAP/NEU/SAD clips, 4 targets " + str(TARGETS))
    r(f"clips: all={len(df)}, test={int((df['split'] == 'test').sum())}; crowd-labelled (single 4-class majority): "
      f"all={int(df['crowd'].isin(TARGETS).sum())}, test={int((df['crowd'].isin(TARGETS) & (df['split'] == 'test')).sum())}")
    r(f"\nExcluded (not analysed): {excluded or 'none'}")
    r("Recognizers:")
    for n, info in infos.items():
        kind = "dimensional only" if n in dimensional else ("test actors only" if n in test_only else "all clips")
        r(f"  {n}: role={roles.get(n)}, seen_cremad={info['seen_cremad']}, seen_iemocap={info.get('seen_iemocap')}; {kind}")

    summary = {}
    scopes = {"test": (df[df["split"] == "test"], categorical), "all": (df, [n for n in categorical if n not in test_only])}
    for scope, (d, names) in scopes.items():
        r("\n" + "=" * 78 + f"\nSCOPE: {scope} split(s)" + (" (actor-restricted judges omitted)" if scope == "all" and test_only else "") + "\n" + "=" * 78)
        for ref in ("intended", "crowd"):
            m = metric_rows(d, names + ([CROWD] if ref == "intended" else []), ref)
            r.table(f"vs {ref} label", m)
            m.to_csv(out / f"metrics_{scope}_vs_{ref}.csv")
            summary[(scope, ref)] = m
            dd = d if ref == "intended" else d[d["crowd"].isin(TARGETS)]
            for n in names:
                confusion(dd[ref], dd[n], TARGETS).to_csv(out / f"confusion_{n}_{scope}_vs_{ref}.csv")
        plot_confusions(d, names, out / f"confusion_{scope}.png", f"CREMA-D {scope}")

        emo = d[d["emotion"] != "NEU"]
        lv = pd.DataFrame({n: emo.groupby("level").apply(lambda g, n=n: float(np.mean(g[n] == g["intended"])), include_groups=False) for n in names}).T
        lv.loc[CROWD] = emo.groupby("level").apply(lambda g: float(np.mean(g["crowd"] == g["intended"])), include_groups=False)
        lv = lv.reindex(columns=[c for c in ("LO", "MD", "HI", "XX") if c in lv.columns]).round(3)
        n_per = emo["level"].value_counts().reindex(lv.columns).to_dict()
        r.table(f"Accuracy vs intended by intensity level (ANG/HAP/SAD only; n per level {n_per})", lv)
        lv.to_csv(out / f"accuracy_by_level_{scope}.csv")
        if scope == "all":
            plot_levels(lv, out / "accuracy_by_level_all.png")

        raters = names + [CROWD]
        kappa = pd.DataFrame(np.eye(len(raters)), index=raters, columns=raters)
        labels = list(TARGETS) + ["tie", "other"]
        for a, b in combinations(raters, 2):
            ka = d["crowd"] if a == CROWD else d[a]
            kb = d["crowd"] if b == CROWD else d[b]
            kappa.loc[a, b] = kappa.loc[b, a] = cohen_kappa(ka, kb, labels)
        r.table("Cohen's kappa between recognizers (argmax labels; crowd ties/other kept as categories)", kappa.round(3))
        kappa.round(4).to_csv(out / f"kappa_{scope}.csv")

    # ------------------------------------------------------------------ neutral -> acted gap (test actors)
    r("\n" + "=" * 78 + "\nNEUTRAL -> ACTED GAP (test actors; same actor + sentence)\n" + "=" * 78)
    refs = pd.read_parquet(paths.data_cache / "cremad_references.parquet")
    refs = refs[refs["actor_id"].isin(set(df.loc[df["split"] == "test", "actor_id"]))]
    soft = crowd_soft_labels(meta).set_index("clip_id")
    rows = []
    series = {n: scores[n].set_index("clip_id") for n in categorical}
    for code, target in GAP_EMOTIONS:
        for n, s in series.items():
            rows.append({"recognizer": n, "emotion": target, **neutral_acted_gap(s[f"p_{target}"], refs, code)})
        rows.append({"recognizer": CROWD_VOTES, "emotion": target, **neutral_acted_gap(soft[f"q_{target}"], refs, code)})
    gap = pd.DataFrame(rows)
    gap.round(4).to_csv(out / "neutral_acted_gap_test.csv", index=False)
    wide = gap.pivot(index="recognizer", columns="emotion", values=["neutral", "acted", "gap"])
    wide = wide.reindex(columns=[(m, e) for e in ("happy", "angry", "sad") for m in ("neutral", "acted", "gap")])
    wide.columns = [f"{e}:{m}" for m, e in wide.columns]
    r.table(f"Mean p(target) on NEU clips vs their acted references (n NEU clips per emotion: "
            f"{gap.groupby('emotion')['n_neutral'].max().to_dict()})", wide.round(3))

    for n in dimensional:
        s = scores[n].set_index("clip_id")
        drows = []
        for code, target in GAP_EMOTIONS:
            for dim in ("arousal", "valence", "dominance"):
                drows.append({"emotion": target, "dimension": dim, **neutral_acted_gap(s[dim], refs, code)})
        dg = pd.DataFrame(drows)
        dg.round(4).to_csv(out / f"neutral_acted_dims_{n}_test.csv", index=False)
        r.table(f"{n}: mean predicted dimension on NEU clips vs acted references (test actors)",
                dg.set_index(["emotion", "dimension"])[["n_neutral", "neutral", "acted", "gap"]].round(3))

    # ------------------------------------------------------------------ leakage flags
    r("\n" + "=" * 78 + "\nLEAKAGE CHECKS (recognizers that should not have seen CREMA-D)\n" + "=" * 78)
    iemocap_judges = {}
    for n in categorical:
        f = paths.results / "judges" / n / "metrics.json"
        if f.is_file():
            m = json.loads(f.read_text(encoding="utf-8"))
            if "saved_model" in m:
                iemocap_judges[n] = m["saved_model"]["test_ua"]
    iemocap_ref = dict(iemocap_judges)
    im = pd.read_parquet(paths.data_cache / "iemocap_metadata.parquet").set_index("utt_id")
    for n in categorical:
        f = score_dir / f"{n}_iemocap_s5.parquet"
        if n not in iemocap_ref and f.is_file():
            s5 = pd.read_parquet(f)
            iemocap_ref[n] = ua(s5["utt_id"].map(im["label4"]), s5["pred"], TARGETS)
    checked = [n for n in categorical if infos[n]["seen_cremad"] in (False, "unknown")]
    test_int = summary[("test", "intended")]
    crowd_ua = float(test_int.loc[CROWD, "UA"])
    judge_best = max((float(test_int.loc[j, "UA"]) for j in iemocap_judges), default=float("nan"))
    checks = pd.DataFrame({
        "seen_cremad": [infos[n]["seen_cremad"] for n in checked],
        "IEMOCAP_S5_UA": [iemocap_ref.get(n, np.nan) for n in checked],
        "CREMA-D_test_UA": [float(test_int.loc[n, "UA"]) for n in checked],
    }, index=checked)
    checks["CREMA_minus_IEMOCAP"] = checks["CREMA-D_test_UA"] - checks["IEMOCAP_S5_UA"]
    checks["minus_best_iemocap_judge"] = checks["CREMA-D_test_UA"] - judge_best
    checks["minus_crowd"] = checks["CREMA-D_test_UA"] - crowd_ua
    r.table(f"UA on CREMA-D test (vs intended); crowd UA = {crowd_ua:.3f}, best IEMOCAP-only judge UA = {judge_best:.3f}",
            checks.round(3))
    checks.round(4).to_csv(out / "leakage_checks.csv")
    flags = []
    for n in checked:
        c = checks.loc[n]
        if n not in iemocap_judges and c["minus_best_iemocap_judge"] > GAP_FLAG:
            flags.append(f"{n}: CREMA-D UA exceeds the best IEMOCAP-only judge by {c['minus_best_iemocap_judge']:.2f}")
        if c["CREMA_minus_IEMOCAP"] > GAP_FLAG:
            flags.append(f"{n}: CREMA-D UA exceeds its own IEMOCAP Session 5 UA by {c['CREMA_minus_IEMOCAP']:.2f}")
        if c["minus_crowd"] > GAP_FLAG:
            flags.append(f"{n}: CREMA-D UA exceeds human audio-only raters (vs intended) by {c['minus_crowd']:.2f}")
        if n not in iemocap_judges and c["IEMOCAP_S5_UA"] > IEMOCAP_PLAUSIBLE_MAX:
            flags.append(f"{n}: IEMOCAP Session 5 UA {c['IEMOCAP_S5_UA']:.3f} > {IEMOCAP_PLAUSIBLE_MAX} is implausible for held-out data")
    r("\nFLAGS:" if flags else "\nNo leakage flags raised.")
    for f in flags:
        r(f"  - {f}")
    (out / "report.txt").write_text("\n".join(r.lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
