"""Write the IEMOCAP generalization sets and annotator soft labels (local data only, no downloads).

  data_cache/iemocap_gen/{sources,train,refs}.parquet   (see serhack.data.iemocap_gen)
  data_cache/iemocap_gen/annotator_soft_labels.parquet  (all sessions; C-E* evaluators only)
  results/generalization/data_counts.json
"""

from __future__ import annotations

import json

import pandas as pd
import soundfile as sf

from serhack.config import load_paths
from serhack.data.iemocap_gen import annotator_soft_labels, build_sets, gen_dir, transcripts


def main() -> None:
    paths = load_paths()
    meta = pd.read_parquet(paths.data_cache / "iemocap_metadata.parquet")
    texts = transcripts(paths.iemocap_root)
    sets = build_sets(meta, texts)
    out = gen_dir(paths.data_cache)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in sets.items():
        bad = [p for p in df["path_16k"] if sf.info(p).samplerate != 16000 or sf.info(p).channels != 1]
        if bad:
            raise ValueError(f"{name}: {len(bad)} files are not 16 kHz mono, e.g. {bad[:2]}")
        if (df["ref_text"] == "").any():
            raise ValueError(f"{name}: {int((df['ref_text'] == '').sum())} utterances without a transcript")
        df.to_parquet(out / f"{name}.parquet", index=False)
    soft = annotator_soft_labels(paths.iemocap_root)
    soft.to_parquet(out / "annotator_soft_labels.parquet", index=False)
    counts = {
        "duration_filter_s": [1.5, 6.0],
        "sources": {"total": len(sets["sources"]), "by_speaker": sets["sources"].groupby("actor_id").size().to_dict(),
                    "available_before_cap": int(((meta["label"] == "neu") & (meta["session"] == 5) & meta["exists"].astype(bool)
                                                 & meta["duration"].between(1.5, 6.0)).sum()),
                    "note": "utterances with non-speech-only transcripts dropped"},
        "train": {"total": len(sets["train"]), "by_session": {int(k): int(v) for k, v in sets["train"].groupby("session").size().items()}},
        "refs": {f"{s}/{t}": int(n) for (s, t), n in sets["refs"].groupby(["actor_id", "target"]).size().items()},
        "refs_note": "speaker-matched, not text-matched",
        "annotator_soft_labels": {"utterances": len(soft), "median_annotators": float(soft["n_annotators"].median())},
    }
    res = paths.results / "generalization"
    res.mkdir(parents=True, exist_ok=True)
    (res / "data_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
