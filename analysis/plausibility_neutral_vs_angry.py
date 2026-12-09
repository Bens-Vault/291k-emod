"""How plausible is unedited neutral prosody as anger? (cached prosody table only, no model calls)

Prints the Mahalanobis distance to the acted-angry prosody Gaussian (serhack.prosody.plausibility, fit on the train
actors' acted references) for the test actors' unedited neutral clips and their acted-angry clips, plus the penalty
threshold tau (median distance of the train actors' acted-angry clips) used by the plausibility-penalty runs.

Needs data_cache/prosody/cremad_prosody.parquet and data_cache/splits/cremad_splits.json (built by
scripts/prepare_data.py and scripts/sweep_analyze.py / measure_cremad_prosody.py).

    python analysis/plausibility_neutral_vs_angry.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from serhack.config import load_paths
from serhack.prosody.plausibility import fit_plausibility


def main() -> None:
    paths = load_paths()
    pros = pd.read_parquet(paths.data_cache / "prosody" / "cremad_prosody.parquet")
    splits = json.loads((paths.data_cache / "splits" / "cremad_splits.json").read_text(encoding="utf-8"))["splits"]
    norm, gauss = fit_plausibility(pros, set(splits["train"]))
    test = pros[pros["actor_id"].isin(splits["test"])]
    d = {e: gauss.distance(norm.transform(test[test["emotion"] == e]), "angry") for e in ("NEU", "ANG")}
    for e, name in (("NEU", "unedited neutral"), ("ANG", "acted angry")):
        x = d[e]
        print(f"{name:17s} n={len(x):3d}  mean {np.nanmean(x):.2f}  median {np.nanmedian(x):.2f}  "
              f"p10-p90 {np.nanpercentile(x, 10):.2f}-{np.nanpercentile(x, 90):.2f}")
    print(f"neutral clips closer than the median acted-angry clip: {np.mean(d['NEU'] < np.nanmedian(d['ANG'])):.0%}")
    print(f"neutral clips inside the acted-angry 90th percentile:   {np.mean(d['NEU'] < np.nanpercentile(d['ANG'], 90)):.0%}")
    train_ang = pros[pros["actor_id"].isin(splits["train"]) & (pros["emotion"] == "ANG")]
    print(f"penalty threshold tau (train acted-angry median):       {np.nanmedian(gauss.distance(norm.transform(train_ang), 'angry')):.2f}")


if __name__ == "__main__":
    main()
