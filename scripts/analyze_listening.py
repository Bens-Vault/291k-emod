"""Analyse the blind self-listening ratings (run only AFTER rating; this un-blinds the kit).

  python scripts/analyze_listening.py --ratings path/to/ratings.csv

Joins the ratings CSV with results/listening/blind/KEY_DO_NOT_OPEN.json and writes to results/listening/blind/analysis/:
  by_condition.csv   per target emotion and condition: % rated as the target (Wilson 95% CI), mean intensity, mean
                     naturalness, % artifact flagged (Wilson CI), what else it was heard as, agreement with the crowd
                     judges' argmax (mean of the two judges)
  questions.csv      RL edit vs its round trip; wide vs clean angry heard as happy; Odyssey/sad vs the sad preset
  report.md          the tables, self-consistency on the repeats (Cohen's kappa on emotion, mean absolute difference on
                     the scales), and plain answers to the three questions
Repeats are used for self-consistency only; the condition tables use each stimulus's first rating.
One rater and 4 clips per cell: intervals are wide by construction; treat this as a blinded sanity check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from serhack.config import load_paths
from serhack.listening import KEY_NAME, compare, condition_table, load_ratings, self_consistency

QUESTIONS = [
    # (question, target, condition a, condition b, heard-as)
    ("RL edit vs its round trip: heard as the target?", "angry", "rl_odyssey_clean", "roundtrip", None),
    ("RL edit vs its round trip: heard as the target?", "happy", "rl_w2v2_clean", "roundtrip", None),
    ("RL edit vs its round trip: heard as the target?", "sad", "rl_odyssey_clean", "roundtrip", None),
    ("RL edit vs unedited neutral: heard as the target?", "angry", "rl_odyssey_clean", "neutral", None),
    ("RL edit vs unedited neutral: heard as the target?", "happy", "rl_w2v2_clean", "neutral", None),
    ("RL edit vs unedited neutral: heard as the target?", "happy", "rl_odyssey_clean", "neutral", None),
    ("RL edit vs unedited neutral: heard as the target?", "sad", "rl_odyssey_clean", "neutral", None),
    ("Wide vs clean angry edit: heard as happy?", "angry", "rl_odyssey_wide", "rl_odyssey_clean", "happy"),
    ("Wide vs clean angry edit: heard as angry?", "angry", "rl_odyssey_wide", "rl_odyssey_clean", "angry"),
    ("Odyssey/sad edit vs the sad preset: heard as sad?", "sad", "rl_odyssey_clean", "preset_sad", None),
    ("Odyssey/sad edit vs acted sad: heard as sad?", "sad", "rl_odyssey_clean", "acted", None),
    ("Round trip vs unedited neutral: heard as sad? (artefact-sad bias, all emotions' round trips)", "*", "roundtrip", "neutral", "sad"),
]


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and v != v) else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(out)


def analyze(ratings: Path, key: Path, out: Path) -> dict:
    df = load_ratings(ratings, key)
    first = df[~df["is_repeat"]]
    table = condition_table(first)
    qs = []
    for q, target, a, b, heard in QUESTIONS:
        if target == "*":
            pooled = first.assign(target="*")
            qs.append({"question": q, **compare(pooled, "*", a, b, heard)})
        else:
            qs.append({"question": q, **compare(first, target, a, b, heard)})
    qs = pd.DataFrame(qs)
    cons = self_consistency(df)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "by_condition.csv", index=False, float_format="%.3f")
    qs.to_csv(out / "questions.csv", index=False, float_format="%.4f")
    show = table[["target", "condition", "n", "pct_target", "pct_target_lo", "pct_target_hi", "mean_intensity", "mean_naturalness",
                  "pct_artifact", "pct_heard_neutral", "pct_heard_happy", "pct_heard_angry", "pct_heard_sad", "pct_heard_other"]
                 + (["pct_agree_with_crowd_judges"] if "pct_agree_with_crowd_judges" in table else [])]
    lines = ["# Blind self-listening: results", "",
             f"{len(df)} rated trials ({len(first)} stimuli, {int(df['is_repeat'].sum())} repeats), one rater. Percentages have Wilson 95% intervals; "
             "with 4 clips per cell they are wide.", "", "## Per emotion and condition", "", md(show), "",
             "## Self-consistency on repeated clips", ""]
    if cons["n_pairs"]:
        lines += [f"{cons['n_pairs']} repeated clips: same emotion label on {100 * cons['emotion_agreement']:.0f}% (Cohen's kappa {cons['emotion_kappa']:.2f}); "
                  f"mean absolute difference {cons['intensity_mad']:.2f} on intensity and {cons['naturalness_mad']:.2f} on naturalness (1-5 scales); "
                  f"artifact flag agreed on {100 * cons['artifact_agreement']:.0f}%."]
    else:
        lines.append("No repeated clips were rated.")
    lines += ["", "## Questions", "", md(qs[["question", "target", "heard_as", "a", "a_pct", "a_ci", "b", "b_pct", "b_ci", "fisher_p",
                                             "a_mean_intensity", "b_mean_intensity"]]), ""]
    if "pct_agree_with_crowd_judges" in table:
        agree = float((first["heard"] == first["judge_argmax"]).mean())
        edited = first[first["condition"].str.startswith(("rl_", "preset", "roundtrip"))]
        lines += ["## Agreement with the crowd judges", "",
                  f"My label equals the crowd judges' argmax on {100 * agree:.0f}% of all stimuli and on "
                  f"{100 * float((edited['heard'] == edited['judge_argmax']).mean()):.0f}% of the processed ones (edits and round trips).", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"table": table, "questions": qs, "consistency": cons, "n": len(df)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    blind = load_paths().results / "listening" / "blind"
    ap.add_argument("--ratings", required=True, help="the CSV downloaded from rate.html")
    ap.add_argument("--key", default=str(blind / KEY_NAME))
    ap.add_argument("--out", default=str(blind / "analysis"))
    args = ap.parse_args()
    res = analyze(Path(args.ratings), Path(args.key), Path(args.out))
    print((Path(args.out) / "report.md").read_text(encoding="utf-8"))
    return 0 if res["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
