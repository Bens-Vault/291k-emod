"""Prosody plausibility: how far an edited clip's prosody is from real acted emotion.

Feature vector (5-d), speaker-normalised as z-scores against the same actor's neutral clips:
  f0_mean_st, f0_range_st, rate (syllables / speech second, from the known sentence text),
  intensity_mean_db, intensity_range_db
For each emotion, a Gaussian (mean, covariance) is fit on the TRAIN actors' acted references. An
item's plausibility for target emotion e is its Mahalanobis distance to that Gaussian (lower = more
like real acted e). The acted test references' own distances give the natural spread.

Actor-neutral statistics use all of the actor's NEU clips (12 sentences). Per-actor standard deviations
are floored at half the median across actors, so actors with very consistent neutral clips don't blow
up the z-scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Syllables per CREMA-D sentence (dictionary syllabification of the README texts).
SENTENCE_SYLLABLES = {"IEO": 6, "TIE": 8, "IOM": 8, "IWW": 8, "TAI": 7, "MTI": 9, "IWL": 8, "ITH": 10,
                      "DFA": 6, "ITS": 7, "TSI": 5, "WSI": 9}
FEATURES = ("f0_mean_st", "f0_range_st", "rate", "intensity_mean_db", "intensity_range_db")
EMOTIONS = ("happy", "angry", "sad")


def add_rate(df: pd.DataFrame) -> pd.DataFrame:
    """rate = syllables / speech_duration_s (needs ``sentence`` and ``speech_duration_s`` columns)."""
    syl = df["sentence"].map(SENTENCE_SYLLABLES)
    return df.assign(rate=syl / df["speech_duration_s"].where(df["speech_duration_s"] > 0))


class ActorNormalizer:
    """z-scores relative to each actor's neutral clips."""

    def __init__(self, neutral: pd.DataFrame) -> None:
        neutral = add_rate(neutral) if "rate" not in neutral else neutral
        g = neutral.groupby("actor_id")[list(FEATURES)]
        self.mean = g.mean()
        sd = g.std(ddof=1)
        floor = 0.5 * sd.median()
        self.sd = sd.clip(lower=floor, axis=1).fillna(floor)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        df = add_rate(df) if "rate" not in df else df
        mu = self.mean.reindex(df["actor_id"]).to_numpy()
        sd = self.sd.reindex(df["actor_id"]).to_numpy()
        return (df[list(FEATURES)].to_numpy(dtype=float) - mu) / sd


class EmotionGaussians:
    """Per-emotion Gaussian in normalised prosody space, fit on train-actor acted references."""

    def __init__(self, z: np.ndarray, emotions: np.ndarray, ridge: float = 1e-3) -> None:
        self.params = {}
        for e in EMOTIONS:
            x = z[(emotions == e) & np.isfinite(z).all(axis=1)]
            if len(x) < len(FEATURES) + 2:
                raise ValueError(f"too few train references for {e}: {len(x)}")
            cov = np.cov(x, rowvar=False) + ridge * np.eye(x.shape[1])
            self.params[e] = (x.mean(axis=0), np.linalg.inv(cov), len(x))

    def distance(self, z: np.ndarray, emotion: str) -> np.ndarray:
        mu, prec, _ = self.params[emotion]
        d = np.atleast_2d(z) - mu
        out = np.sqrt(np.einsum("ij,jk,ik->i", d, prec, d))
        out[~np.isfinite(np.atleast_2d(z)).all(axis=1)] = np.nan
        return out


def fit_plausibility(prosody: pd.DataFrame, train_actors: set[int]) -> tuple[ActorNormalizer, EmotionGaussians]:
    """``prosody``: one row per CREMA-D clip with actor_id, sentence, emotion (NEU/ANG/HAP/SAD) + measure() fields."""
    norm = ActorNormalizer(prosody[prosody["emotion"] == "NEU"])
    refs = prosody[prosody["emotion"].isin(["ANG", "HAP", "SAD"]) & prosody["actor_id"].isin(train_actors)]
    z = norm.transform(refs)
    emo = refs["emotion"].map({"ANG": "angry", "HAP": "happy", "SAD": "sad"}).to_numpy()
    return norm, EmotionGaussians(z, emo)
