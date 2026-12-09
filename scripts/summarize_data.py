"""Print and save dataset summaries (run scripts/prepare_data.py first).

Writes to results/data_summary/: summary.txt (everything printed), per-table CSVs, duration_hist.png.
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from serhack.config import load_paths
from serhack.data import cremad, iemocap

QUANTILES = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: object = "") -> None:
        s = str(text)
        print(s)
        self.lines.append(s)

    def table(self, title: str, df: pd.DataFrame) -> None:
        self(f"\n{title}")
        self(df.to_string())


def duration_stats(d: pd.Series) -> pd.Series:
    q = d.quantile(QUANTILES)
    q.index = ["min", "p05", "p25", "median", "p75", "p95", "max"]
    return pd.concat([pd.Series({"n": d.size, "mean": d.mean(), "std": d.std()}), q]).round(3)


def main() -> int:
    paths = load_paths()
    cache, out = paths.data_cache, paths.results / "data_summary"
    meta_path = cache / "cremad_metadata.parquet"
    if not meta_path.is_file():
        print(f"{meta_path} not found; run scripts/prepare_data.py first", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    r = Report()

    # ---------------------------------------------------------------- CREMA-D
    meta = pd.read_parquet(meta_path)
    info = json.loads((cache / "cremad_build_info.json").read_text(encoding="utf-8"))
    split_info = json.loads((cache / "splits" / "cremad_splits.json").read_text(encoding="utf-8"))
    valid = meta[meta["is_valid"]]
    r("=" * 72)
    r("CREMA-D")
    r("=" * 72)
    r(f"clips: {len(meta)}  actors: {meta['actor_id'].nunique()}  sentences: {meta['sentence'].nunique()}")
    bad = meta.loc[~meta["is_valid"], "clip_id"].tolist()
    r(f"empty/unreadable WAVs (excluded downstream): {len(bad)} {bad}")
    r(f"sample rates: {meta['sample_rate'].value_counts().to_dict()}  channels: {meta['channels'].value_counts().to_dict()}")

    emo_level = pd.crosstab(valid["emotion"], valid["level"], margins=True, margins_name="total")
    emo_level = emo_level.reindex(columns=[*cremad.LEVELS, "total"], fill_value=0)
    r.table("Clips per emotion x level (valid clips)", emo_level)
    emo_level.to_csv(out / "cremad_emotion_level.csv")

    r(f"\nSplit: seed={split_info['seed']}, ratios={split_info['ratios']}, stratify_by={split_info['stratify_by']}")
    actors = meta.drop_duplicates("actor_id")
    by_split = pd.crosstab(actors["split"], actors["sex"], margins=True, margins_name="total") if "sex" in actors \
        else actors["split"].value_counts().to_frame("actors")
    by_split = by_split.reindex(["train", "dev", "test", "total"])
    r.table("Actors per split (by sex)", by_split)
    split_emo = pd.crosstab(valid["emotion"], valid["split"], margins=True, margins_name="total")
    split_emo = split_emo.reindex(columns=["train", "dev", "test", "total"])
    r.table("Clips per emotion x split (valid clips)", split_emo)
    split_level = pd.crosstab(valid["level"], valid["split"]).reindex(index=list(cremad.LEVELS), columns=["train", "dev", "test"], fill_value=0)
    r.table("Clips per level x split (valid clips)", split_level)
    by_split.to_csv(out / "cremad_actors_by_split.csv")
    split_emo.to_csv(out / "cremad_emotion_split.csv")
    split_level.to_csv(out / "cremad_level_split.csv")

    cov = cremad.reference_coverage(meta).merge(meta[["clip_id", "split"]], left_on="neutral_clip_id", right_on="clip_id")
    complete = cov[cov["complete"]]
    r(f"\nNEU clips with all three acted references (ANG, HAP, SAD; same actor + sentence): "
      f"{len(complete)} / {len(cov)}")
    r(f"  per split: {complete['split'].value_counts().reindex(['train', 'dev', 'test']).to_dict()}")
    missing = cov[~cov["complete"]]
    if len(missing):
        miss_cols = [c for c in cov.columns if c.startswith("n_")]
        r(f"  incomplete: {missing[['neutral_clip_id', *miss_cols]].to_dict('records')}")
    ieo = cov[cov["sentence"] == "IEO"]
    r(f"  sentence IEO has graded references (LO/MD/HI): median per emotion = "
      f"{ieo[[c for c in cov.columns if c.startswith('n_')]].median().to_dict()}")
    cov.drop(columns="clip_id").to_csv(out / "cremad_reference_coverage.csv", index=False)

    dur = pd.DataFrame({"all": duration_stats(valid["duration"])})
    for e in cremad.EMOTIONS:
        dur[e] = duration_stats(valid.loc[valid["emotion"] == e, "duration"])
    r.table("Duration (s) distribution, valid clips", dur.T)
    dur.T.to_csv(out / "cremad_duration_stats.csv")

    if "aud_n_votes" in meta:
        v = valid[valid["aud_n_votes"].notna()]
        intended = (v.apply(lambda x: x["emotion"] in str(x["aud_majority"]).split(":"), axis=1))
        r(f"\nAudio-only crowd votes ({info['votes_source']}): {len(v)} clips with votes, "
          f"median {v['aud_n_votes'].median():.0f} raters/clip, mean agreement {v['aud_agreement'].mean():.3f}, "
          f"majority includes intended emotion for {intended.mean():.1%}")
        per_emo = v.assign(intended=intended).groupby("emotion").agg(
            mean_agreement=("aud_agreement", "mean"), majority_is_intended=("intended", "mean")).round(3)
        r.table("Audio-only votes per intended emotion", per_emo)
        per_emo.to_csv(out / "cremad_votes_by_emotion.csv")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(valid["duration"], bins=60, color="#4C72B0")
    ax.set(xlabel="duration (s)", ylabel="clips", title=f"CREMA-D clip duration (n={len(valid)})")
    fig.tight_layout()
    fig.savefig(out / "duration_hist.png", dpi=150)

    # ---------------------------------------------------------------- IEMOCAP
    im_path = cache / "iemocap_metadata.parquet"
    if im_path.is_file():
        im = pd.read_parquet(im_path)
        r("\n" + "=" * 72)
        r("IEMOCAP")
        r("=" * 72)
        r(f"labelled utterances: {len(im)}  speakers: {im['speaker'].nunique()}  "
          f"missing WAVs: {int((~im['exists']).sum()) if 'exists' in im else 'n/a'}")
        r.table("All categorical labels per session", pd.crosstab(im["label"], im["session"], margins=True, margins_name="total"))
        four = iemocap.to_four_class(im)
        tab = pd.crosstab(four["label4"], four["session"], margins=True, margins_name="total")
        r.table("4-class counts per session (happy = hap + exc)", tab)
        tab.to_csv(out / "iemocap_4class_by_session.csv")
        r.table("4-class counts per split (Session 5 = test)", pd.crosstab(four["label4"], four["split"]))
        r.table("4-class counts by improvised/scripted", pd.crosstab(four["label4"], four["mode"]))
        r.table("Duration (s), 4-class set", duration_stats(four["duration"].dropna()).to_frame("4-class").T)

    (out / "summary.txt").write_text("\n".join(r.lines) + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
