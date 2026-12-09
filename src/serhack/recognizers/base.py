"""Common SER interface: every recognizer maps a list of 16 kHz waveforms to 4-class probabilities.

Targets are always ``TARGETS = (neutral, happy, angry, sad)``. ``Recognizer.predict`` handles length
bucketing, batching, ``torch.no_grad`` and fp16 autocast. Subclasses implement ``_predict_batch`` on
one padded batch and return per-item numpy arrays.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np
import torch

SAMPLE_RATE = 16_000
TARGETS = ("neutral", "happy", "angry", "sad")

# True/False, "unknown", or a qualified string such as "train_actors_only" or "audio_only_unlabeled".
SeenFlag = bool | str


@dataclass(frozen=True)
class RecognizerInfo:
    name: str
    backbone: str
    training_corpora: tuple[str, ...]
    native_labels: tuple[str, ...]
    seen_cremad: SeenFlag
    seen_iemocap: SeenFlag = "unknown"
    role: str = "unassigned"
    license: str = "unknown"
    notes: str = ""
    extra: dict = field(default_factory=dict)


def length_batches(lengths: list[int], batch_size: int, max_batch_samples: int | None = None) -> list[list[int]]:
    """Group indices into batches of similar length (longest first) to minimise padding.

    A batch holds at most ``batch_size`` items and, if given, at most ``max_batch_samples`` padded
    samples (items x longest item). That cap bounds memory for long utterances.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        longest = lengths[current[0]] if current else lengths[i]
        too_many = len(current) >= batch_size
        too_long = max_batch_samples is not None and (len(current) + 1) * longest > max_batch_samples
        if current and (too_many or too_long):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def pad_batch(wavs: list[np.ndarray], device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad with zeros -> (B, T) float32 tensor and (B,) lengths."""
    lengths = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    out = torch.zeros(len(wavs), int(lengths.max()), dtype=torch.float32)
    for i, w in enumerate(wavs):
        out[i, : len(w)] = torch.from_numpy(np.asarray(w, dtype=np.float32))
    return out.to(device), lengths.to(device)


def masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over time of (B, T, D) using a (B, T) boolean mask of valid frames."""
    w = valid.to(x.dtype).unsqueeze(-1)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


class ActorRestrictionError(PermissionError):
    """Raised when an actor-restricted recognizer is asked to score audio from a disallowed actor."""


def iemocap_session(source_id) -> int | None:
    """Session of an IEMOCAP speaker id ("Ses05F" -> 5); None for a CREMA-D actor id (int)."""
    if isinstance(source_id, str) and source_id.startswith("Ses"):
        return int(source_id[3:5])
    return None


class Recognizer(abc.ABC):
    """Base class. Subclasses set ``self.info`` and implement ``_predict_batch``.

    Source guards (set by the registry). Callers of a guarded recognizer must pass ``actor_ids``, one per
    waveform: a CREMA-D actor id (int) or an IEMOCAP speaker id (str, e.g. "Ses05F"). Edited audio carries
    the id of its source clip. Each guard only constrains its own corpus:
      ``allowed_actors``            CREMA-D actors it may score (judges trained on CREMA-D train actors)
      ``allowed_iemocap_sessions``  IEMOCAP sessions it may score (heads trained on Sessions 1-4 -> {5})
    """

    info: RecognizerInfo

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 32,
        max_batch_seconds: float = 160.0,
        fp16: bool = True,
        allowed_actors: set[int] | None = None,
        allowed_iemocap_sessions: set[int] | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.max_batch_samples = int(max_batch_seconds * SAMPLE_RATE) if max_batch_seconds else None
        self.fp16 = fp16 and self.device.type == "cuda"
        self.allowed_actors = frozenset(int(a) for a in allowed_actors) if allowed_actors is not None else None
        self.allowed_iemocap_sessions = (frozenset(int(a) for a in allowed_iemocap_sessions)
                                         if allowed_iemocap_sessions is not None else None)

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def requires_actor_ids(self) -> bool:
        return self.allowed_actors is not None or self.allowed_iemocap_sessions is not None

    def check_actors(self, n: int, actor_ids) -> None:
        if not self.requires_actor_ids:
            return
        if actor_ids is None:
            raise ActorRestrictionError(f"{self.name} is source-restricted: pass actor_ids for every waveform")
        actor_ids = list(actor_ids)
        if len(actor_ids) != n:
            raise ActorRestrictionError(f"{self.name}: got {len(actor_ids)} actor_ids for {n} waveforms")
        sessions = [iemocap_session(a) for a in actor_ids]
        if self.allowed_actors is not None:
            bad = sorted({int(a) for a, s in zip(actor_ids, sessions) if s is None} - self.allowed_actors)
            if bad:
                raise ActorRestrictionError(f"{self.name} may only score allowed (test-split) CREMA-D actors; got {bad[:10]}")
        if self.allowed_iemocap_sessions is not None:
            bad = sorted({a for a, s in zip(actor_ids, sessions) if s is not None and s not in self.allowed_iemocap_sessions})
            if bad:
                raise ActorRestrictionError(
                    f"{self.name} may only score IEMOCAP sessions {sorted(self.allowed_iemocap_sessions)}; got {bad[:10]}")

    @abc.abstractmethod
    def _predict_batch(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Score one batch. Return arrays with leading dim len(wavs), normally including ``probs4``."""

    def predict(self, wavs: list[np.ndarray], batch_size: int | None = None, actor_ids=None) -> dict[str, np.ndarray | None]:
        """Score 16 kHz mono waveforms.

        Returns ``probs4`` (N x 4 over TARGETS, or None for dimensional-only models), ``raw``
        (native output), plus optional keys (``arousal``, ``valence``, ``dominance``,
        ``probs4_unnorm``, ``other``, ...). Rows follow input order.
        """
        if len(wavs) == 0:
            raise ValueError("no waveforms given")
        self.check_actors(len(wavs), actor_ids)
        wavs = [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]
        if any(w.size == 0 for w in wavs):
            raise ValueError("empty waveform in input")
        batches = length_batches([w.size for w in wavs], batch_size or self.batch_size, self.max_batch_samples)
        merged: dict[str, np.ndarray] = {}
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.fp16):
            for idx in batches:
                out = self._predict_batch([wavs[i] for i in idx])
                for key, value in out.items():
                    value = np.asarray(value)
                    if key not in merged:
                        merged[key] = np.zeros((len(wavs), *value.shape[1:]), dtype=value.dtype)
                    merged[key][idx] = value
        merged.setdefault("probs4", None)
        return merged
