"""Build recognizers by name from configs/models.yaml.

Two guards live here:
* recognizers with ``role: excluded_contaminated`` are refused unless ``allow_excluded=True``;
* recognizers with ``restrict_to_split: <split>`` only score audio from that CREMA-D split's actors, and
  recognizers with ``restrict_iemocap_sessions: [5]`` (heads trained on IEMOCAP Sessions 1-4) only score
  IEMOCAP audio from those sessions (``Recognizer.predict`` then requires ``actor_ids``). The IEMOCAP
  restriction is lifted only with ``rl_training_reward=True``, which the RL environment passes when the
  recognizer is the training reward on Sessions 1-4 clips. It is never lifted for evaluation.
"""

from __future__ import annotations

from pathlib import Path

from serhack.config import load_paths, load_yaml, repo_root
from serhack.recognizers.backbones import requires_fp32
from serhack.recognizers.base import Recognizer

INFO_KEYS = ("training_corpora", "seen_cremad", "seen_iemocap", "role", "license", "notes")


class ExcludedRecognizerError(RuntimeError):
    pass


def load_models_config(path: str | Path | None = None) -> dict:
    return load_yaml(path or repo_root() / "configs" / "models.yaml")


def available(cfg: dict | None = None, include_excluded: bool = False) -> list[str]:
    recs = (cfg or load_models_config())["recognizers"]
    return [n for n, s in recs.items() if include_excluded or s.get("role") != "excluded_contaminated"]


def backbone_spec(name: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_models_config()
    if name not in cfg["backbones"]:
        raise KeyError(f"unknown backbone {name!r}; known: {sorted(cfg['backbones'])}")
    return dict(cfg["backbones"][name])


def info_fields(spec: dict) -> dict:
    out = {k: spec[k] for k in INFO_KEYS if k in spec}
    out["training_corpora"] = tuple(out.get("training_corpora", ()))
    out.setdefault("seen_cremad", "unknown")
    return out


def split_actors(split: str) -> set[int]:
    """Actor ids of a CREMA-D split, from data_cache/splits/cremad_splits.json."""
    from serhack.data.cremad import load_splits

    path = load_paths().data_cache / "splits" / "cremad_splits.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run scripts/prepare_data.py")
    return set(load_splits(path)[split])


def iemocap_sessions_guard(spec: dict, rl_training_reward: bool = False) -> set[int] | None:
    """IEMOCAP sessions a recognizer may score (None = unrestricted). Lifted only for the RL training reward."""
    if spec.get("restrict_iemocap_sessions") and not rl_training_reward:
        return set(spec["restrict_iemocap_sessions"])
    return None


def is_fp32_backbone_head(name: str, cfg: dict | None = None) -> bool:
    """A head judge whose backbone is exact-fp32 by default (the WavLM/Odyssey heads)."""
    cfg = cfg or load_models_config()
    spec = cfg["recognizers"].get(name)
    return bool(spec and spec.get("type") == "head_judge" and requires_fp32(backbone_spec(spec["backbone"], cfg)))


def build_multihead(names: list[str], cfg: dict | None = None, **kwargs) -> Recognizer:
    """Head judges sharing one backbone, scored in a single pass (see judge.MultiHeadJudge)."""
    from serhack.recognizers.judge import MultiHeadJudge

    cfg = cfg or load_models_config()
    specs = {n: cfg["recognizers"][n] for n in names}
    if any(s["type"] != "head_judge" for s in specs.values()):
        raise ValueError("build_multihead only takes head_judge recognizers")
    backbones = {s["backbone"] for s in specs.values()}
    if len(backbones) != 1:
        raise ValueError(f"heads use different backbones: {backbones}")
    ckpts = {n: (Path(s["checkpoint"]) if Path(s["checkpoint"]).is_absolute() else repo_root() / s["checkpoint"]) for n, s in specs.items()}
    allowed = {n: (split_actors(s["restrict_to_split"]) if s.get("restrict_to_split") else None) for n, s in specs.items()}
    sessions = {n: iemocap_sessions_guard(s) for n, s in specs.items()}
    bb = backbone_spec(next(iter(backbones)), cfg)
    if requires_fp32(bb):  # WavLM (Odyssey) heads: exact fp32 only (MultiHeadJudge enforces it too)
        kwargs["fp16"] = False
    return MultiHeadJudge(names, backbone_spec(backbones.pop(), cfg), ckpts, allowed, sessions, **kwargs)


def build(name: str, cfg: dict | None = None, allow_excluded: bool = False, rl_training_reward: bool = False,
          training_reward_fp16: bool = False, **kwargs) -> Recognizer:
    """Instantiate recognizer ``name``. ``kwargs`` go to the Recognizer (device, batch_size, fp16...).

    ``training_reward_fp16``: only for the RL / best-of-n training reward (serhack.rl.env). Head judges on an
    fp32-by-default backbone (WavLM/Odyssey) then run in fp16 autocast; without it they are exact fp32 (evaluation).
    Other recognizers ignore it."""
    cfg = cfg or load_models_config()
    if name not in cfg["recognizers"]:
        raise KeyError(f"unknown recognizer {name!r}; known: {available(cfg, include_excluded=True)}")
    spec = cfg["recognizers"][name]
    if spec.get("role") == "excluded_contaminated" and not allow_excluded:
        raise ExcludedRecognizerError(f"{name} is marked excluded_contaminated; pass allow_excluded=True to load it anyway")
    if spec.get("restrict_to_split"):
        kwargs.setdefault("allowed_actors", split_actors(spec["restrict_to_split"]))
    if iemocap_sessions_guard(spec, rl_training_reward) is not None:
        kwargs.setdefault("allowed_iemocap_sessions", iemocap_sessions_guard(spec, rl_training_reward))
    common = dict(name=name, info_fields=info_fields(spec))

    if spec["type"] == "emotion2vec":
        from serhack.recognizers.emotion2vec import Emotion2vecPlus

        return Emotion2vecPlus(path=spec["path"], **common, **kwargs)
    if spec["type"] == "head_judge":
        from serhack.recognizers.judge import HeadJudge

        ckpt = Path(spec["checkpoint"])
        ckpt = ckpt if ckpt.is_absolute() else repo_root() / ckpt
        if requires_fp32(backbone_spec(spec["backbone"], cfg)):  # WavLM (Odyssey) heads: fp32 unless a training reward
            kwargs["fp16"] = bool(training_reward_fp16)
            return HeadJudge(backbone_spec=backbone_spec(spec["backbone"], cfg), checkpoint=ckpt,
                             training_reward_fp16=training_reward_fp16, **common, **kwargs)
        return HeadJudge(backbone_spec=backbone_spec(spec["backbone"], cfg), checkpoint=ckpt, **common, **kwargs)
    if spec["type"] == "msp_dim":
        from serhack.recognizers.msp import AudeeringDimensional

        return AudeeringDimensional(hf_id=spec["hf_id"], revision=spec.get("revision"), **common, **kwargs)
    if spec["type"] == "msp_categorical":
        from serhack.recognizers.msp import OdysseyCategorical

        return OdysseyCategorical(hf_id=spec["hf_id"], revision=spec.get("revision"), **common, **kwargs)
    raise ValueError(f"unknown recognizer type {spec['type']!r}")
