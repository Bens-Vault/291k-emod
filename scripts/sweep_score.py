"""Score every sweep item (edits, unedited clips, acted references) with one scorer (resumable).

Scorers (one per process, run them one after another with cool-downs):
  w2v2_heads   wav2vec2_iemocap_judge + cremad_crowd_judge_wav2vec2_base (shared backbone)
  e2v_heads    emotion2vec_base_iemocap_judge + cremad_crowd_judge_emotion2vec_base
  odyssey      odyssey_wavlm_categorical (probs4 renormalised + unnormalised + other)
  audeering    audeering_msp_dim (arousal, dominance, valence)
  utmos        UTMOS22 strong (one clip at a time)
  dnsmos       DNSMOS P.835 SIG/BAK/OVRL (CPU)
  whisper      faster-whisper small.en transcript + WER vs the CREMA-D sentence text (IEMOCAP: the item's
               ref_text, its transcript with non-speech tokens removed)
  ecapa        ECAPA speaker embedding (192-d)
  hard_wavlm   wavlm_iemocap_baseline + wavlm_iemocap_hardened (Part B; shared WavLM backbone, exact fp32)
  hard_w2v2    w2v2_iemocap_baseline + w2v2_iemocap_hardened (Part B; shared wav2vec2-base backbone)
IEMOCAP manifests (corpus == "iemocap"): e2v_heads also scores iemocap_annotator_judge_emotion2vec_base, and the
IEMOCAP-trained heads' Session 5 guard applies (actor_id = speaker id).

Output: results/sweep/shards/<scorer>/shard_*.parquet keyed by item_id. Re-running skips finished
items. Every chunk logs GPU temperature and pauses if the GPU runs hot.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from serhack.config import load_paths
from serhack.data.cremad import SENTENCE_TEXT
from serhack.metrics import quality
from serhack.recognizers import registry
from serhack.recognizers.base import TARGETS
from serhack.utils.gpu import gpu_status, thermal_pause
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

log = get_logger("sweep_score")
SCORERS = ("w2v2_heads", "e2v_heads", "odyssey", "audeering", "utmos", "dnsmos", "whisper", "ecapa", "hard_wavlm", "hard_w2v2")
HARD_HEADS = {"hard_wavlm": ["wavlm_iemocap_baseline", "wavlm_iemocap_hardened"],
              "hard_w2v2": ["w2v2_iemocap_baseline", "w2v2_iemocap_hardened"]}


def make_scorer(name: str, paths, batch_size: int, max_batch_seconds: float, corpus: str = "cremad"):
    rkw = dict(batch_size=batch_size, max_batch_seconds=max_batch_seconds)
    if name in ("w2v2_heads", "e2v_heads", *HARD_HEADS):
        if name in HARD_HEADS:  # guards as for w2v2_heads: IEMOCAP Session 5 only; CREMA-D actors (ints) unrestricted
            names = list(HARD_HEADS[name])
        elif name == "w2v2_heads":
            names = ["wav2vec2_iemocap_judge", "cremad_crowd_judge_wav2vec2_base"]
        else:
            names = ["emotion2vec_base_iemocap_judge", "cremad_crowd_judge_emotion2vec_base"]
            if corpus == "iemocap":
                names.append("iemocap_annotator_judge_emotion2vec_base")
        rec = registry.build_multihead(names, **rkw)  # WavLM heads: fp16 forced off (exact fp32, TF32 off)

        def run(wavs, items):
            out = rec.predict(wavs, actor_ids=items["actor_id"].tolist())
            cols = {}
            for n in names:
                for i, t in enumerate(TARGETS):
                    cols[f"{n}__p_{t}"] = out[f"probs4__{n}"][:, i]
            return cols
        return run
    if name in ("odyssey", "audeering"):
        rec = registry.build("odyssey_wavlm_categorical" if name == "odyssey" else "audeering_msp_dim", **rkw)

        def run(wavs, items):
            out = rec.predict(wavs)
            cols = {}
            if out["probs4"] is not None:
                for i, t in enumerate(TARGETS):
                    cols[f"{rec.name}__p_{t}"] = out["probs4"][:, i]
                    cols[f"{rec.name}__pu_{t}"] = out["probs4_unnorm"][:, i]
                cols[f"{rec.name}__p_other"] = out["other"]
            for d in ("arousal", "dominance", "valence"):
                if d in out:
                    cols[f"{rec.name}__{d}"] = out[d]
            return cols
        return run
    if name == "utmos":
        m = quality.UTMOS22(paths.data_cache / "models" / "utmos22" / "utmos22_strong_step7459_v1.pt")
        # equal-length batches only (verified to match per-clip scoring within 3e-4 MOS)
        return lambda wavs, items: {"utmos": m.score_many(wavs, batch_size)}
    if name == "dnsmos":
        # GPU (onnx2torch, fp32, TF32 off): matches onnxruntime within 1e-5, ~5x faster than 4-thread CPU
        m = quality.DNSMOS(paths.data_cache / "models" / "dnsmos" / "sig_bak_ovr.onnx",
                           device="cuda" if torch.cuda.is_available() else "cpu")

        def run(wavs, items):
            rows = m.score_many(wavs, batch_size=8)
            return {k: np.array([r[k] for r in rows], dtype=np.float32) for k in rows[0]}
        return run
    if name == "whisper":
        m = quality.WhisperASR(quality.hf_snapshot("Systran/faster-whisper-small.en", "d1d751a5f8"),
                               cuda12_dll_dir=str(paths.cuda12_dll_dir) if paths.cuda12_dll_dir else None)
        log.info("whisper on %s", m.device)

        def run(wavs, items):
            # batched decoding; verified identical to per-clip transcribe() on 96 sweep items
            texts = m.transcribe_many(wavs, batch_size)
            refs = list(items["ref_text"]) if "ref_text" in items else [SENTENCE_TEXT[s] for s in items["sentence"]]
            return {"asr_text": texts, "wer": np.array([quality.word_error_rate(h, r) for h, r in zip(texts, refs)], dtype=np.float32)}
        return run
    if name == "ecapa":
        m = quality.SpeakerEmbedder(quality.hf_snapshot("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0eb"),
                                    paths.data_cache / "models" / "ecapa")

        def run(wavs, items):
            embs = []
            for i in range(0, len(wavs), batch_size):
                embs.append(m.embed(wavs[i:i + batch_size]))
            return {"spk_emb": list(np.concatenate(embs).astype(np.float32))}
        return run
    raise ValueError(f"unknown scorer {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scorer", required=True, choices=SCORERS)
    ap.add_argument("--chunk", type=int, default=512, help="items per shard")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-seconds", type=float, default=60.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="score at most this many new items (testing)")
    ap.add_argument("--skip-families", nargs="*", default=[], help="setting families to skip (e.g. factorial)")
    ap.add_argument("--manifest", default=None, help="item manifest (default: the sweep's)")
    ap.add_argument("--shards", default=None, help="shard root (default: results/sweep/shards)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    paths = load_paths()
    manifest = pd.read_parquet(args.manifest or paths.data_cache / "sweep" / "manifest.parquet")
    skip = args.skip_families
    if skip:
        manifest = manifest[~manifest["family"].isin(skip)]
        log.info("%s: skipping families %s -> %d items in scope", args.scorer, skip, len(manifest))
    store = ShardStore((Path(args.shards) if args.shards else paths.results / "sweep" / "shards") / args.scorer)
    done = store.done_keys()
    todo = manifest[~manifest["item_id"].isin(done)]
    if args.scorer == "utmos":
        # group each source clip's edits so equal-length (same-tempo) items land in the same chunk
        todo = todo.sort_values(["neutral_clip_id", "tempo", "item_id"], na_position="last")
    todo = todo.reset_index(drop=True)
    if args.limit:
        todo = todo.head(args.limit)
    log.info("%s: %d items done, %d to score", args.scorer, len(done), len(todo))
    if todo.empty:
        return
    corpus = "iemocap" if "corpus" in manifest and (manifest["corpus"] == "iemocap").all() else "cremad"
    run = make_scorer(args.scorer, paths, args.batch_size, args.max_batch_seconds, corpus)
    t0 = time.time()
    for start in range(0, len(todo), args.chunk):
        items = todo.iloc[start:start + args.chunk]
        wavs = [sf.read(p, dtype="float32")[0] for p in items["path"]]
        cols = run(wavs, items)
        store.write(pd.DataFrame({"item_id": items["item_id"].to_numpy(), **cols}))
        status = gpu_status() or {}
        log.info("%s: %d/%d (%.0f s) GPU %s C, %s MiB", args.scorer, start + len(items), len(todo), time.time() - t0,
                 status.get("temp_c", "?"), status.get("mem_mib", "?"))
        thermal_pause(log)
    log.info("%s finished in %.0f s", args.scorer, time.time() - t0)


if __name__ == "__main__":
    main()
