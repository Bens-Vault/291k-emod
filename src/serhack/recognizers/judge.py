"""Independent judges: a small head on frozen, layer-wise mean-pooled backbone features.

The head standardises each layer with training-set statistics, takes a learned softmax-weighted
sum over layers, then applies a linear layer or a one-hidden-layer MLP to the 4 targets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from serhack.recognizers.backbones import Emotion2vecBackbone, Wav2Vec2Backbone, WavLMOdysseyBackbone, requires_fp32
from serhack.recognizers.base import TARGETS, Recognizer, RecognizerInfo


class LayerWeightedHead(nn.Module):
    def __init__(self, num_layers: int, dim: int, num_classes: int = len(TARGETS), hidden: int | None = None, dropout: float = 0.2) -> None:
        super().__init__()
        self.config = {"num_layers": num_layers, "dim": dim, "num_classes": num_classes, "hidden": hidden, "dropout": dropout}
        self.register_buffer("mean", torch.zeros(num_layers, dim))
        self.register_buffer("std", torch.ones(num_layers, dim))
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        if hidden:
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        else:
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def set_normalization(self, feats: torch.Tensor) -> None:
        """feats: (N, L, D) training features."""
        self.mean.copy_(feats.mean(dim=0))
        self.std.copy_(feats.std(dim=0).clamp_min(1e-5))

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = (feats.float() - self.mean) / self.std
        x = (x * self.layer_weights()[None, :, None]).sum(dim=1)
        return self.classifier(x)

    def save(self, path: str | Path, **meta) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.state_dict(), "meta": meta}, path)

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> tuple["LayerWeightedHead", dict]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        head = cls(**ckpt["config"])
        head.load_state_dict(ckpt["state_dict"])
        return head.eval(), ckpt.get("meta", {})


def make_backbone(spec: dict, device: torch.device, training_reward_fp16: bool = False):
    """``training_reward_fp16`` only affects fp32-by-default backbones (WavLM/Odyssey): fp16 autocast for an RL training
    reward. Every other caller (evaluation, feature extraction) gets the exact fp32 default."""
    if spec["kind"] == "wav2vec2":
        return Wav2Vec2Backbone(spec["hf_id"], spec.get("revision"), device)
    if spec["kind"] == "emotion2vec":
        return Emotion2vecBackbone(spec["path"], device)
    if spec["kind"] == "wavlm_odyssey":
        return WavLMOdysseyBackbone(spec["hf_id"], spec.get("revision"), device, fp16=training_reward_fp16)
    raise ValueError(f"unknown backbone kind {spec['kind']!r}")


class HeadJudge(Recognizer):
    """Frozen backbone + trained ``LayerWeightedHead`` (native labels are exactly TARGETS)."""

    def __init__(self, name: str, backbone_spec: dict, checkpoint: str | Path, info_fields: dict | None = None,
                 training_reward_fp16: bool = False, **kwargs) -> None:
        if requires_fp32(backbone_spec):  # WavLM (Odyssey) heads: exact fp32 unless explicitly an fp16 training reward
            kwargs["fp16"] = bool(training_reward_fp16)
        super().__init__(**kwargs)
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"judge head not found: {checkpoint} (run the matching training script)")
        self.backbone = make_backbone(backbone_spec, self.device, training_reward_fp16=training_reward_fp16)
        self.precision = "fp16" if self.fp16 else "fp32"
        self.head, meta = LayerWeightedHead.load(checkpoint)
        self.head.to(self.device)
        self.info = RecognizerInfo(
            name=name,
            backbone=backbone_spec.get("description", backbone_spec["kind"]),
            native_labels=TARGETS,
            extra={"head": meta},
            **(info_fields or {"training_corpora": (), "seen_cremad": "unknown"}),
        )

    def _predict_batch(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        logits = self.head(self.backbone.layer_means(wavs)).float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return {"probs4": probs.astype(np.float32), "raw": logits.cpu().numpy().astype(np.float32)}


def combine_guards(allowed: dict[str, set | None], sessions: dict[str, set | None] | None = None) -> dict:
    """Recognizer guard kwargs for heads sharing one pass: per guard, the intersection over the heads it restricts."""
    kw = {}
    restricted = [a for a in allowed.values() if a is not None]
    if restricted:
        kw["allowed_actors"] = set.intersection(*map(set, restricted))
    restricted = [a for a in (sessions or {}).values() if a is not None]
    if restricted:
        kw["allowed_iemocap_sessions"] = set.intersection(*map(set, restricted))
    return kw


class MultiHeadJudge(Recognizer):
    """Several head judges that share one frozen backbone: one backbone pass per batch, then every head.

    Output keys are ``probs4__<judge name>``. Each source guard is the intersection over the heads it
    restricts (CREMA-D actors; IEMOCAP sessions), so every head's restriction still holds.
    """

    def __init__(self, names: list[str], backbone_spec: dict, checkpoints: dict[str, Path], allowed: dict[str, set | None],
                 sessions: dict[str, set | None] | None = None, **kwargs) -> None:
        kwargs.update(combine_guards(allowed, sessions))
        if requires_fp32(backbone_spec):  # evaluation scorer: always exact fp32 (never a training reward)
            kwargs["fp16"] = False
        super().__init__(**kwargs)
        self.backbone = make_backbone(backbone_spec, self.device)
        self.heads = {}
        for n in names:
            head, _ = LayerWeightedHead.load(checkpoints[n])
            self.heads[n] = head.to(self.device)
        self.info = RecognizerInfo(name="+".join(names), backbone=backbone_spec.get("description", backbone_spec["kind"]),
                                   training_corpora=(), native_labels=TARGETS, seen_cremad="see components")

    def _predict_batch(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        feats = self.backbone.layer_means(wavs)
        return {f"probs4__{n}": torch.softmax(h(feats).float(), dim=-1).cpu().numpy().astype(np.float32)
                for n, h in self.heads.items()}
