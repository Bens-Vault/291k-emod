"""Speech-quality judges for edited audio: naturalness MOS, intelligibility (WER), speaker similarity.

| metric            | implementation                                            | license    |
|-------------------|-----------------------------------------------------------|------------|
| UTMOS22 strong    | vendored tarepan/SpeechMOS v1.2.0 (official weights port)  | MIT        |
| DNSMOS P.835      | microsoft/DNS-Challenge sig_bak_ovr.onnx + dnsmos_local.py | MIT (repo) |
| WER               | faster-whisper small.en (Systran/faster-whisper-small.en)  | MIT        |
| speaker similarity| speechbrain/spkrec-ecapa-voxceleb (ECAPA-TDNN)             | Apache-2.0 |

Weights live in the HF cache or data_cache/models/ and load offline. faster-whisper's CTranslate2
needs CUDA 12 cuBLAS on the GPU. Set ``cuda12_dll_dir`` in configs/paths.yaml to a folder holding
cublas64_12.dll; otherwise it falls back to CPU int8, which is about 9x slower.
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import torch

SR = 16_000


def hf_snapshot(repo_id: str, revision_prefix: str = "") -> Path:
    """Local snapshot folder of an HF-cache repo (no network). Picks the folder matching the revision prefix."""
    root = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    hits = sorted(glob.glob(str(root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / f"{revision_prefix}*")))
    if not hits:
        raise FileNotFoundError(f"{repo_id}@{revision_prefix or '*'} not in the local HF cache ({root})")
    return Path(hits[-1])


# --------------------------------------------------------------------------------------------- MOS
class UTMOS22:
    def __init__(self, weights: str | Path, device: str = "cuda") -> None:
        from serhack.metrics.utmos22.model import UTMOS22Strong

        self.device = torch.device(device)
        self.model = UTMOS22Strong()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def score(self, wav: np.ndarray) -> float:
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None].to(self.device)
        return float(self.model(x, SR)[0])

    @torch.no_grad()
    def score_many(self, wavs: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """Batch only clips of identical length (no padding, which this model can't mask)."""
        out = np.zeros(len(wavs), dtype=np.float32)
        by_len: dict[int, list[int]] = {}
        for i, w in enumerate(wavs):
            by_len.setdefault(len(w), []).append(i)
        for idx in by_len.values():
            for s in range(0, len(idx), batch_size):
                b = idx[s:s + batch_size]
                x = torch.from_numpy(np.stack([np.asarray(wavs[i], dtype=np.float32) for i in b])).to(self.device)
                out[b] = self.model(x, SR).float().cpu().numpy()
        return out


class DNSMOS:
    """DNSMOS P.835 (SIG, BAK, OVRL), following microsoft/DNS-Challenge DNSMOS/dnsmos_local.py (non-personalised)."""

    INPUT_LENGTH = 9.01
    POLY = {"ovrl": np.poly1d([-0.06766283, 1.11546468, 0.04602535]),
            "sig": np.poly1d([-0.08397278, 1.22083953, 0.0052439]),
            "bak": np.poly1d([-0.13166888, 1.60915514, -0.39604546])}

    def __init__(self, onnx_path: str | Path, threads: int = 2, device: str = "cpu") -> None:
        """``device="cuda"`` runs the same graph in PyTorch (onnx2torch) on the GPU in fp32 with TF32 off.
        That matches onnxruntime within 1e-5 (raw scores) at about 5x the 4-thread CPU speed. The model is
        small (0.29 M params) but runs full-resolution 2-D convs over 9 s spectrogram windows."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.device = device
        self.net = None
        if device != "cpu":
            import onnx
            from onnx2torch import convert

            torch.backends.cudnn.allow_tf32 = False  # TF32 convs shift raw scores by ~1e-2
            torch.backends.cuda.matmul.allow_tf32 = False
            self.net = convert(onnx.load(str(onnx_path))).eval().to(device)

    @torch.no_grad()
    def _raw(self, segs: list[np.ndarray], batch_size: int) -> np.ndarray:
        if self.net is None:
            return np.concatenate([self.session.run(None, {"input_1": np.stack(segs[k:k + batch_size])})[0]
                                   for k in range(0, len(segs), batch_size)])
        return np.concatenate([self.net(torch.from_numpy(np.stack(segs[k:k + batch_size])).to(self.device)).float().cpu().numpy()
                               for k in range(0, len(segs), batch_size)])

    def _segments(self, wav: np.ndarray) -> list[np.ndarray]:
        audio = np.asarray(wav, dtype=np.float32)
        need = int(self.INPUT_LENGTH * SR)
        while len(audio) < need:
            audio = np.append(audio, audio)
        num_hops = int(np.floor(len(audio) / SR) - self.INPUT_LENGTH) + 1
        segs = [audio[int(i * SR): int((i + self.INPUT_LENGTH) * SR)] for i in range(num_hops)]
        return [s for s in segs if len(s) >= need]

    def _finish(self, raw: np.ndarray) -> dict[str, float]:
        sig_raw, bak_raw, ovr_raw = np.mean(raw, axis=0)
        return {"dnsmos_sig": float(self.POLY["sig"](sig_raw)), "dnsmos_bak": float(self.POLY["bak"](bak_raw)),
                "dnsmos_ovrl": float(self.POLY["ovrl"](ovr_raw))}

    def score(self, wav: np.ndarray) -> dict[str, float]:
        return self._finish(self._raw(self._segments(wav), batch_size=8))

    def score_many(self, wavs: list[np.ndarray], batch_size: int = 8) -> list[dict[str, float]]:
        """Same result as ``score`` per clip; windows from many clips are batched through the model."""
        owner, segs = [], []
        for i, w in enumerate(wavs):
            for s in self._segments(w):
                owner.append(i)
                segs.append(s)
        raw = self._raw(segs, batch_size)
        owner = np.array(owner)
        return [self._finish(raw[owner == i]) for i in range(len(wavs))]


# --------------------------------------------------------------------------------------------- WER
_NUMBERS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
            "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve"}
_CONTRACTIONS = {"it's": "it is", "i'm": "i am", "i've": "i have", "we'll": "we will", "don't": "do not",
                 "that's": "that is", "what's": "what is", "i'll": "i will", "won't": "will not", "can't": "can not",
                 "o'clock": "oclock", "doctor's": "doctors", "doctors'": "doctors"}


def normalize_text(text: str) -> list[str]:
    """Lower-case, expand common contractions and 0-12 digits, drop punctuation -> word list."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"\b(\d{1,2}):00\b", r"\1 oclock", t)
    words = []
    for w in re.findall(r"[a-z0-9']+", t):
        w = w.strip("'")
        w = _CONTRACTIONS.get(w, w)
        w = _NUMBERS.get(w, w)
        words.extend(w.split())
    return words


def word_error_rate(hyp: str, ref: str) -> float:
    h, r = normalize_text(hyp), normalize_text(ref)
    if not r:
        return float(len(h) > 0)
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return float(d[len(h)] / len(r))


class WhisperASR:
    def __init__(self, model_dir: str | Path, cuda12_dll_dir: str | None = None, device: str = "cuda") -> None:
        if cuda12_dll_dir:
            os.environ["PATH"] = str(cuda12_dll_dir) + os.pathsep + os.environ["PATH"]
        from faster_whisper import WhisperModel

        try:
            self.model = WhisperModel(str(model_dir), device=device, compute_type="float16" if device == "cuda" else "int8", cpu_threads=4)
            self.model.transcribe(np.zeros(SR, np.float32), language="en")  # forces the CUDA libraries to load now
            self.device = device
        except RuntimeError:
            self.model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=4)
            self.device = "cpu"

    def transcribe(self, wav: np.ndarray) -> str:
        segments, _ = self.model.transcribe(np.asarray(wav, dtype=np.float32), language="en", beam_size=1, temperature=0.0,
                                            condition_on_previous_text=False, without_timestamps=True, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()

    def transcribe_many(self, wavs: list[np.ndarray], batch_size: int = 16) -> list[str]:
        """Batched greedy decoding that mirrors ``transcribe`` for clips under 30 s.

        Whisper pads every input to 30 s, so batching adds no padding effects. Like faster-whisper's
        sequential path, this uses the features minus the last frame padded to 3000 frames, the
        sot + no-timestamps prompt, default token suppression and max initial timestamp, and drops a
        segment when no_speech_prob > 0.6 and avg_logprob <= -1.0.
        """
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens

        m = self.model
        tok = Tokenizer(m.hf_tokenizer, m.model.is_multilingual, task="transcribe", language="en")
        prompt = list(tok.sot_sequence) + [tok.no_timestamps]
        suppress = list(get_suppressed_tokens(tok, [-1]))
        max_initial = int(round(1.0 / m.time_precision))
        texts: list[str] = []
        for s in range(0, len(wavs), batch_size):
            feats = []
            for w in wavs[s:s + batch_size]:
                if len(w) > 30 * SR:
                    raise ValueError("transcribe_many only handles clips up to 30 s")
                f = m.feature_extractor(np.asarray(w, dtype=np.float32))
                feats.append(pad_or_trim(f[:, : f.shape[-1] - 1]))
            enc = m.encode(np.stack(feats))
            results = m.model.generate(enc, [prompt] * len(feats), beam_size=1, patience=1, length_penalty=1,
                                       repetition_penalty=1, no_repeat_ngram_size=0, max_length=m.max_length,
                                       return_scores=True, return_no_speech_prob=True, suppress_blank=True,
                                       suppress_tokens=suppress, max_initial_timestamp_index=max_initial)
            for r in results:
                tokens = r.sequences_ids[0]
                avg_logprob = r.scores[0] * len(tokens) / (len(tokens) + 1)
                skip = r.no_speech_prob > 0.6 and not avg_logprob > -1.0
                texts.append("" if skip else tok.decode([t for t in tokens if t < tok.eot]).strip())
        return texts


# --------------------------------------------------------------------------------------------- speaker
class SpeakerEmbedder:
    def __init__(self, source_dir: str | Path, savedir: str | Path, device: str = "cuda") -> None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device
        # hyperparams.yaml points the pretrainer at the Hub id; aim it at the local snapshot to stay offline.
        source = Path(source_dir).as_posix()
        self.model = EncoderClassifier.from_hparams(source=source, savedir=str(savedir), run_opts={"device": device},
                                                    overrides={"pretrained_path": source}, local_strategy=LocalStrategy.COPY)
        self.model.eval()

    @torch.no_grad()
    def embed(self, wavs: list[np.ndarray]) -> np.ndarray:
        """Batched ECAPA embeddings (N, 192), padding-aware via relative lengths."""
        lengths = torch.tensor([len(w) for w in wavs], dtype=torch.float32)
        x = torch.zeros(len(wavs), int(lengths.max()))
        for i, w in enumerate(wavs):
            x[i, : len(w)] = torch.from_numpy(np.asarray(w, dtype=np.float32))
        emb = self.model.encode_batch(x.to(self.device), wav_lens=(lengths / lengths.max()).to(self.device))
        return emb.squeeze(1).float().cpu().numpy()


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
