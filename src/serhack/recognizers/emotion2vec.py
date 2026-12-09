"""emotion2vec+ classifier wrapper.

The native head scores 9 classes: angry, disgusted, fearful, happy, neutral, other, sad, surprised,
unknown. Four of them map onto TARGETS. ``predict`` returns two versions of probs4:

* ``probs4``: renormalised over the four mapped classes (rows sum to 1);
* ``probs4_unnorm``: the raw 9-way softmax mass on the mapped classes, with the remainder
  (disgusted + fearful + other + surprised + unknown) in ``other`` so that probs4_unnorm + other = 1.
"""

from __future__ import annotations

import numpy as np
import torch

from serhack.recognizers.backbones import Emotion2vecBackbone
from serhack.recognizers.base import Recognizer, RecognizerInfo
from serhack.recognizers.labels import four_class_outputs, map_to_targets, renormalize  # noqa: F401 (re-export)

# native label -> target label
E2V_TO_TARGET = {"neutral": "neutral", "happy": "happy", "angry": "angry", "sad": "sad"}


class Emotion2vecPlus(Recognizer):
    def __init__(self, name: str, path: str, info_fields: dict | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.backbone = Emotion2vecBackbone(path, self.device)
        if self.backbone.proj is None:
            raise ValueError(f"{path} has no emotion classification head (base emotion2vec?)")
        self.info = RecognizerInfo(
            name=name,
            backbone="emotion2vec (data2vec-2, 8 blocks, 768-d)",
            native_labels=self.backbone.labels,
            **(info_fields or {"training_corpora": (), "seen_cremad": "unknown"}),
        )

    def _predict_batch(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        _, emb = self.backbone.forward(wavs)
        logits = self.backbone.proj(emb).float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return four_class_outputs(probs, self.backbone.labels, E2V_TO_TARGET)
