"""Frozen speech encoders with per-layer, mean-pooled outputs. Offline loading only.

All backbones take a list of 16 kHz waveforms (one length-bucketed batch) and return a
``(B, L, D)`` float32 tensor: hidden states from every layer (input embedding layer first),
mean-pooled over valid, non-padded frames.

Batching must not change any clip's output, so two padding leaks are patched:

* wav2vec2-base's first conv layer normalizes over time (GroupNorm with one group per channel),
  so zero-padding shifts the statistics for the whole clip. It is replaced by a masked
  per-clip normalization over valid frames only.
* emotion2vec's relative positional encoder stacks 5 "same"-padded convs whose biases make
  padded frames non-zero, and those values then spread into valid frames. Padded frames are
  zeroed before every conv, which reproduces the edge padding an unpadded clip sees.

The remaining layers use valid convolutions, per-frame norms or masked attention, so with the
patches a padded batch matches clip-by-clip inference to float precision (see tests).
"""

from __future__ import annotations

import os
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from serhack.recognizers.base import masked_mean, pad_batch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _expand(path: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


class Wav2Vec2Backbone:
    """HF ``Wav2Vec2Model``. Follows the checkpoint's own preprocessor config (normalisation, mask)."""

    def __init__(self, hf_id: str, revision: str | None = None, device: str | torch.device = "cuda") -> None:
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

        self.device = torch.device(device)
        fe = Wav2Vec2FeatureExtractor.from_pretrained(hf_id, revision=revision, local_files_only=True)
        self.do_normalize = bool(fe.do_normalize)
        self.use_attention_mask = bool(fe.return_attention_mask)
        self.model = Wav2Vec2Model.from_pretrained(hf_id, revision=revision, local_files_only=True)
        self.model.eval().to(self.device)
        self.num_layers = self.model.config.num_hidden_layers + 1
        self.dim = self.model.config.hidden_size
        self._lengths: torch.Tensor | None = None
        if self.model.config.feat_extract_norm == "group":
            self._patch_group_norm()

    def _patch_group_norm(self) -> None:
        layer = self.model.feature_extractor.conv_layers[0]
        gn = layer.layer_norm
        if gn.num_groups != gn.num_channels:
            raise NotImplementedError("masked GroupNorm only implemented for one group per channel")
        k, s = layer.conv.kernel_size[0], layer.conv.stride[0]
        owner = self

        def forward(self, hidden_states):
            h = self.conv(hidden_states)
            if owner._lengths is None:
                return self.activation(self.layer_norm(h))
            # Normalise each clip over its own valid frames only (exact, and avoids
            # full-width fp32 temporaries). Padded frames are zeroed; later convs are
            # "valid" convs, so they never reach a valid output frame.
            n_valid = (torch.div(owner._lengths - k, s, rounding_mode="floor") + 1).tolist()
            out = torch.zeros_like(h)
            for i, n in enumerate(n_valid):
                out[i, :, :n] = F.group_norm(h[i:i + 1, :, :n], gn.num_groups, gn.weight, gn.bias, gn.eps)[0].to(h.dtype)
            return self.activation(out)

        layer.forward = types.MethodType(forward, layer)

    def layer_means(self, wavs: list[np.ndarray]) -> torch.Tensor:
        if self.do_normalize:
            wavs = [(w - w.mean()) / np.sqrt(w.var() + 1e-7) for w in wavs]
        x, lengths = pad_batch(wavs, self.device)
        padded = bool((lengths < x.shape[1]).any())
        attn = (torch.arange(x.shape[1], device=self.device)[None] < lengths[:, None]).long()
        # Without the mask, padded frames would enter attention and the positional conv.
        use_mask = self.use_attention_mask or padded
        self._lengths = lengths if padded else None
        try:
            out = self.model(x, attention_mask=attn if use_mask else None, output_hidden_states=True)
        finally:
            self._lengths = None
        frames = self.model._get_feat_extract_output_lengths(lengths)
        valid = torch.arange(out.hidden_states[0].shape[1], device=self.device)[None] < frames[:, None]
        return torch.stack([masked_mean(h.float(), valid) for h in out.hidden_states], dim=1)


class WavLMOdysseyBackbone:
    """The fine-tuned WavLM-large encoder (``ssl_model``) of the Odyssey 2024 categorical baseline, frozen.

    Loaded exactly as ``OdysseyCategorical`` loads it (same vendored WavLM config, same strict safetensors load,
    same input normalisation ``(w - mean) / (std + 1e-6)`` from the checkpoint's config.json); only the encoder is
    kept (the pooling and classifier are dropped). ``layer_means`` returns all 25 hidden states (CNN/projection
    output, then the 24 transformer layers), each mean-pooled over the clip's valid frames.

    Precision is an explicit switch:
      fp16=False (default; every evaluation scorer and the feature extraction for head training): exact fp32. TF32 is
        switched off process-wide on construction and autocast is disabled inside ``layer_means``, so an enclosing fp16
        autocast has no effect. fp16/TF32 make Odyssey's outputs depend on batch composition (see recognizers.msp).
      fp16=True (RL / best-of-n TRAINING REWARD only, ``training_reward_fp16``): ``layer_means`` runs under fp16
        autocast with the default TF32 flags, i.e. the protocol under which the Odyssey reward of the J2 REINFORCE runs and
        the J3 best-of-n draws was computed (Recognizer default fp16=True, before msp.OdysseyCategorical(exact=True)).
    """

    def __init__(self, hf_id: str, revision: str | None = None, device: str | torch.device = "cuda", fp16: bool = False) -> None:
        import json

        from serhack.recognizers.msp import _load_safetensors, _OdysseyModel, _snapshot

        self.device = torch.device(device)
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.exact_fp32 = not self.fp16
        if self.exact_fp32 and self.device.type == "cuda":  # process-wide, as in OdysseyCategorical(exact=True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        snap = _snapshot(hf_id, revision)
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        self.mean, self.std = float(cfg["mean"]), float(cfg["std"])
        full = _OdysseyModel(cfg)
        _load_safetensors(full, snap / "model.safetensors")
        self.model = full.ssl_model.float().eval().to(self.device)
        del full
        self.num_layers = self.model.config.num_hidden_layers + 1
        self.dim = self.model.config.hidden_size

    def layer_means(self, wavs: list[np.ndarray]) -> torch.Tensor:
        wavs = [(np.asarray(w, dtype=np.float32) - self.mean) / (self.std + 1e-6) for w in wavs]
        x, lengths = pad_batch(wavs, self.device)
        mask = (torch.arange(x.shape[1], device=self.device)[None] < lengths[:, None]).long()
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.fp16):
            out = self.model(x.float(), attention_mask=mask, output_hidden_states=True)
        frames = self.model._get_feat_extract_output_lengths(lengths)
        valid = torch.arange(out.hidden_states[0].shape[1], device=self.device)[None] < frames[:, None]
        return torch.stack([masked_mean(h.float(), valid) for h in out.hidden_states], dim=1)


def requires_fp32(spec: dict) -> bool:
    """Backbones that must never run under fp16 autocast."""
    return spec.get("kind") == "wavlm_odyssey"


class Emotion2vecBackbone:
    """FunASR emotion2vec / emotion2vec+ (data2vec-2 style). Exposes the 9-way head if present.

    Matches FunASR's own inference: each waveform is layer-normalised over its full length (before
    padding), extra tokens are dropped, and utterance features are the time mean of the last block.
    """

    def __init__(self, path: str | Path, device: str | torch.device = "cuda") -> None:
        from funasr import AutoModel

        self.device = torch.device(device)
        am = AutoModel(model=str(_expand(path)), disable_update=True, device=str(self.device), log_level="ERROR")
        self.model = am.model.eval()
        tok = am.kwargs.get("tokenizer")
        self.labels = tuple(t.split("/")[-1] for t in tok.token_list) if tok is not None else ()
        self.proj = self.model.proj
        self.normalize = bool(self.model.cfg.get("normalize", True))
        encoder = self.model.modality_encoders["AUDIO"]
        self.n_extra = int(encoder.modality_cfg.num_extra_tokens)
        self.num_layers = 1 + len(self.model.blocks)
        self.dim = int(self.model.cfg.get("embed_dim"))
        self._captured: list[torch.Tensor] = []
        encoder.register_forward_hook(lambda m, i, o: self._captured.append(o["x"]))
        for blk in self.model.blocks:
            blk.register_forward_hook(lambda m, i, o: self._captured.append(o[0]))
        # Zero padded frames ahead of every positional conv (see module docstring).
        self._conv_spec = [(int(k), int(s)) for _, k, s in encoder.feature_enc_layers]
        self._frame_valid: torch.Tensor | None = None
        for mod in encoder.relative_positional_encoder.modules():
            if isinstance(mod, torch.nn.Conv1d):
                mod.register_forward_pre_hook(self._mask_conv_input)

    def _mask_conv_input(self, module, inputs):
        if self._frame_valid is None:
            return None
        x = inputs[0]  # (B, C, T)
        return (x * self._frame_valid[:, None, : x.shape[-1]].to(x.dtype),)

    def _frame_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        for k, s in self._conv_spec:
            lengths = torch.div(lengths - k, s, rounding_mode="floor") + 1
        return lengths

    def forward(self, wavs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (layer means (B, L, D), final-layer utterance embedding (B, D))."""
        if self.normalize:
            wavs = [F.layer_norm(torch.from_numpy(w), w.shape).numpy() for w in wavs]
        x, lengths = pad_batch(wavs, self.device)
        pad = torch.arange(x.shape[1], device=self.device)[None] >= lengths[:, None]
        self._captured = []
        # FunASR caches the ALiBi bias at (max batch x heads, max T, max T) and never shrinks it.
        # Long clips followed by large batches of short ones grow it to several GB, so reset it.
        self.model.alibi_biases.clear()
        if pad.any():
            n = self._frame_lengths(lengths)
            self._frame_valid = torch.arange(int(n.max()), device=self.device)[None] < n[:, None]
        try:
            res = self.model.extract_features(x, padding_mask=pad if pad.any() else None)
        finally:
            self._frame_valid = None
        frame_pad = res["padding_mask"]
        valid = ~frame_pad if frame_pad is not None else torch.ones(res["x"].shape[:2], dtype=torch.bool, device=self.device)
        layers = [masked_mean(h[:, self.n_extra:].float(), valid) for h in self._captured]
        if len(layers) != self.num_layers:
            raise RuntimeError(f"captured {len(layers)} layers, expected {self.num_layers}")
        return torch.stack(layers, dim=1), masked_mean(res["x"].float(), valid)

    def layer_means(self, wavs: list[np.ndarray]) -> torch.Tensor:
        return self.forward(wavs)[0]
