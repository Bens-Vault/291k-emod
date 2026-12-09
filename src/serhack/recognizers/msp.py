"""MSP-Podcast reward models, reimplemented locally from their model cards and code.

Neither wrapper executes downloaded code (no ``trust_remote_code``). Weights come from the pinned
``model.safetensors`` in the local HF cache and load strictly, so every key must match.

* AudeeringDimensional: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim. Its EmotionModel /
  RegressionHead are taken from the model card. It outputs arousal, dominance and valence (about 0-1)
  and no categorical output, so ``probs4`` is None. License CC-BY-NC-SA-4.0 (non-commercial).
* OdysseyCategorical: 3loi/SER-Odyssey-Baseline-WavLM-Categorical, the Odyssey 2024 challenge baseline.
  The architecture is reproduced from its pipeline_utils.py: WavLM-large, attentive statistics pooling,
  and a 1-hidden-layer classifier over 8 classes. The upstream constructor would download
  microsoft/wavlm-large; instead WavLM is built from a vendored copy of that model's config.json
  (assets/wavlm_large_config.json) and filled with the fine-tuned weights from this checkpoint. MIT.

Batching is exact in both: conv layers are layer-normed per frame, the transformers take the
attention mask, and pooling runs over each clip's valid frames. Odyssey additionally runs in fp32 with TF32
off (``exact=True``, the default): fp16 autocast and TF32 change its probabilities by up to ~0.036 depending
on the batch composition (50 CREMA-D clips: fp16 batch-16 vs single 3.6e-2; fp32+TF32-off 1.6e-5).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from serhack.recognizers.base import Recognizer, RecognizerInfo, masked_mean, pad_batch
from serhack.recognizers.labels import four_class_outputs

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ASSETS = Path(__file__).parent / "assets"


def _snapshot(hf_id: str, revision: str | None) -> Path:
    """Local snapshot folder. Resolved per file because only safetensors/json were downloaded, so the
    snapshot is deliberately "incomplete" (no pickle .bin) and snapshot_download refuses it offline."""
    from huggingface_hub import hf_hub_download

    for filename in ("config.json", "model.safetensors"):
        path = Path(hf_hub_download(hf_id, filename, revision=revision, local_files_only=True))
    return path.parent


def _load_safetensors(module: nn.Module, path: Path, prefix_map: dict[str, str] | None = None) -> None:
    """Strict load that also maps legacy weight-norm names (weight_g/weight_v) to parametrizations."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    expected = set(module.state_dict())
    fixed = {}
    for k, v in state.items():
        for old, new in (prefix_map or {}).items():
            if k.startswith(old):
                k = new + k[len(old):]
        if k not in expected:
            for legacy, current in ((".weight_g", ".parametrizations.weight.original0"), (".weight_v", ".parametrizations.weight.original1")):
                if k.endswith(legacy) and k[: -len(legacy)] + current in expected:
                    k = k[: -len(legacy)] + current
        fixed[k] = v
    missing, unexpected = expected - set(fixed), set(fixed) - expected
    if missing or unexpected:
        raise RuntimeError(f"{path.name}: missing {sorted(missing)[:5]}, unexpected {sorted(unexpected)[:5]}")
    module.load_state_dict(fixed, strict=True)


# ------------------------------------------------------------------------------------- audeering
class _RegressionHead(nn.Module):
    def __init__(self, hidden: int, num_labels: int, dropout: float) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden, num_labels)

    def forward(self, x):
        return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))


class _AudeeringModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        from transformers import Wav2Vec2Model

        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = _RegressionHead(config.hidden_size, config.num_labels, config.final_dropout)


class AudeeringDimensional(Recognizer):
    DIMS = ("arousal", "dominance", "valence")

    def __init__(self, name: str, hf_id: str, revision: str | None = None, info_fields: dict | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor

        snap = _snapshot(hf_id, revision)
        config = Wav2Vec2Config.from_pretrained(snap)
        fe = Wav2Vec2FeatureExtractor.from_pretrained(snap)
        self.do_normalize = bool(fe.do_normalize)
        labels = tuple(config.id2label[i] for i in range(config.num_labels))
        if labels != self.DIMS:
            raise ValueError(f"unexpected output order {labels}")
        self.model = _AudeeringModel(config)
        _load_safetensors(self.model, snap / "model.safetensors")
        self.model.eval().to(self.device)
        self.info = RecognizerInfo(name=name, backbone="wav2vec2-large-robust (pruned to 12 layers), 1024-d",
                                   native_labels=labels, **(info_fields or {"training_corpora": (), "seen_cremad": "unknown"}))

    def _predict_batch(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        if self.do_normalize:
            wavs = [(w - w.mean()) / np.sqrt(w.var() + 1e-7) for w in wavs]
        x, lengths = pad_batch(wavs, self.device)
        mask = (torch.arange(x.shape[1], device=self.device)[None] < lengths[:, None]).long()
        w2v = self.model.wav2vec2
        h = w2v(x, attention_mask=mask).last_hidden_state
        frames = w2v._get_feat_extract_output_lengths(lengths)
        valid = torch.arange(h.shape[1], device=self.device)[None] < frames[:, None]
        dims = self.model.classifier(masked_mean(h.float(), valid)).float().cpu().numpy()
        return {"raw": dims, **{d: dims[:, i] for i, d in enumerate(self.DIMS)}}


# ------------------------------------------------------------------------------------- 3loi / Odyssey
class _AttentiveStatisticsPooling(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.sap_linear = nn.Linear(dim, dim)
        self.attention = nn.Parameter(torch.zeros(dim, 1))

    def forward(self, xs: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        out = []
        for x, n in zip(xs, lengths):
            x = x[:n].unsqueeze(0).float()
            h = torch.tanh(self.sap_linear(x))
            w = F.softmax(torch.matmul(h, self.attention).squeeze(2), dim=1).unsqueeze(-1)
            mu = (x * w).sum(dim=1)
            rh = torch.sqrt((((x ** 2) * w).sum(dim=1) - mu ** 2).clamp(min=1e-5))
            out.append(torch.cat((mu, rh), 1).squeeze(0))
        return torch.stack(out)


class _EmotionClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_layers: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        layers = [nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))]
        layers += [nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
                   for _ in range(num_layers - 1)]
        self.fc = nn.ModuleList(layers)
        self.out = nn.Sequential(nn.Linear(hidden, out_dim))
        self.inp_drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.inp_drop(x)
        for fc in self.fc:
            h = fc(h)
        return self.out(h)


class _OdysseyModel(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        from transformers import WavLMConfig, WavLMModel

        wavlm_cfg = WavLMConfig(**json.loads((ASSETS / "wavlm_large_config.json").read_text(encoding="utf-8")))
        for key in ("hidden_size", "num_hidden_layers", "num_attention_heads"):
            if getattr(wavlm_cfg, key) != cfg[key]:
                raise ValueError(f"WavLM config mismatch on {key}")
        self.ssl_model = WavLMModel(wavlm_cfg)
        self.pool_model = _AttentiveStatisticsPooling(cfg["hidden_size"])
        self.ser_model = _EmotionClassifier(2 * cfg["hidden_size"], cfg["hidden_size"], cfg["classifier_hidden_layers"],
                                            cfg["num_classes"], cfg["classifier_dropout_prob"])


ODYSSEY_TO_TARGET = {"neutral": "neutral", "happy": "happy", "angry": "angry", "sad": "sad"}


class OdysseyCategorical(Recognizer):
    def __init__(self, name: str, hf_id: str, revision: str | None = None, info_fields: dict | None = None,
                 exact: bool = True, **kwargs) -> None:
        if exact:
            kwargs["fp16"] = False
        super().__init__(**kwargs)
        if exact and self.device.type == "cuda":  # process-wide; one model per process
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        snap = _snapshot(hf_id, revision)
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        self.mean, self.std = float(cfg["mean"]), float(cfg["std"])
        self.labels = tuple(cfg["id2label"][str(i)].lower() for i in range(cfg["num_classes"]))
        self.model = _OdysseyModel(cfg)
        _load_safetensors(self.model, snap / "model.safetensors")
        self.model.eval().to(self.device)
        self.info = RecognizerInfo(name=name, backbone="WavLM-large + attentive statistics pooling, 1024-d",
                                   native_labels=self.labels, **(info_fields or {"training_corpora": (), "seen_cremad": "unknown"}))

    def _predict_batch(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        wavs = [(w - self.mean) / (self.std + 1e-6) for w in wavs]
        x, lengths = pad_batch(wavs, self.device)
        mask = (torch.arange(x.shape[1], device=self.device)[None] < lengths[:, None]).long()
        ssl = self.model.ssl_model
        h = ssl(x, attention_mask=mask).last_hidden_state
        # Upstream pools over floor((len - 1) / 320) + 1 frames, which for a single unpadded clip is
        # clamped by the true conv length. Use the same min() so batched output equals per-clip output.
        upstream = torch.div(lengths - 1, 320, rounding_mode="floor") + 1
        frames = torch.minimum(upstream, ssl._get_feat_extract_output_lengths(lengths)).tolist()
        logits = self.model.ser_model(self.model.pool_model(h, frames)).float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return four_class_outputs(probs, self.labels, ODYSSEY_TO_TARGET)
