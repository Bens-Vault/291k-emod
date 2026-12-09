"""IEMOCAP judges for the generalization study (cached frozen features only; no audio, no GPU).

(a) Validity of the CREMA-D crowd judges on IEMOCAP Session 5 (4-class consensus labels): UA, WA, per-class
    recall, confusion matrix. A crowd judge is a valid IEMOCAP judge only if UA >= 0.45 and happy recall >= 0.3.
(b) IEMOCAP annotator judge: per-annotator soft labels (serhack.data.iemocap_gen; C-E* evaluators, 4 classes,
    utterances with < 50% of the vote mass in those classes dropped) -> soft-CE head on frozen emotion2vec base
    features. Train: Sessions 1-4 minus the held-out speaker Ses04F (early stopping on its mean KL; head type
    picked by mean dev KL over seeds). Test: Session 5. The emotion2vec backbone saw IEMOCAP audio, without
    labels, in its self-supervised pretraining (recorded in the checkpoint metadata and models.yaml).

Outputs: checkpoints/judges/iemocap_annotator_judge_emotion2vec_base.pt
         results/generalization/judges/{judge_validation.json, confusion_<judge>.csv, annotator_judge_runs.csv}
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from serhack.config import load_paths, load_yaml, repo_root
from serhack.data.iemocap_gen import gen_dir
from serhack.metrics.classification import confusion, kl_divergence, per_class_recall, ua, wa
from serhack.recognizers.base import TARGETS
from serhack.recognizers.judge import LayerWeightedHead
from serhack.utils.log import get_logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_perception_judge import predict, train_one  # noqa: E402

log = get_logger("iemocap_judges")
CROWD = {"cremad_crowd_judge_wav2vec2_base": "wav2vec2_base", "cremad_crowd_judge_emotion2vec_base": "emotion2vec_base"}
ANNOTATOR_JUDGE = "iemocap_annotator_judge_emotion2vec_base"
MIN_UA, MIN_HAPPY_RECALL = 0.45, 0.30
DEV_SPEAKER = "Ses04F"
Q_COLS = [f"q_{t}" for t in TARGETS]


def judge_valid(ua_value: float, happy_recall: float) -> bool:
    """Validity gate for using a judge on IEMOCAP."""
    return bool(ua_value >= MIN_UA and happy_recall >= MIN_HAPPY_RECALL)


def features(backbone: str) -> tuple[np.ndarray, pd.DataFrame]:
    stem = load_paths().data_cache / "features" / f"{backbone}_iemocap4"
    return np.load(f"{stem}.npy"), pd.read_parquet(f"{stem}.parquet")


def evaluate(probs: np.ndarray, labels: pd.Series) -> dict:
    pred = pd.Series([TARGETS[i] for i in probs.argmax(1)], index=labels.index)
    rec = per_class_recall(labels, pred, TARGETS)
    u = ua(labels, pred, TARGETS)
    return {"n": int(len(labels)), "UA": u, "WA": wa(labels, pred), "per_class_recall": rec,
            "valid_for_iemocap": judge_valid(u, rec["happy"]), "confusion": confusion(labels, pred, TARGETS)}


def main() -> None:
    torch.set_num_threads(4)
    paths = load_paths()
    out = paths.results / "generalization" / "judges"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"criteria": {"min_UA": MIN_UA, "min_happy_recall": MIN_HAPPY_RECALL,
                                 "labels": "IEMOCAP Session 5, 4-class consensus (happy = happy + excited)"}}

    # ---- (a) CREMA-D crowd judges on Session 5
    for judge, backbone in CROWD.items():
        x, index = features(backbone)
        s5 = index["session"] == 5
        head, _ = LayerWeightedHead.load(repo_root() / "checkpoints" / "judges" / f"{judge}.pt")
        probs = predict(head, torch.from_numpy(x[s5.to_numpy()].astype(np.float32)))
        r = evaluate(probs, index.loc[s5, "label4"].astype(str))
        r.pop("confusion").to_csv(out / f"confusion_{judge}.csv")
        report[judge] = r
        log.info("%s on IEMOCAP S5: UA %.3f, happy recall %.2f -> %s", judge, r["UA"], r["per_class_recall"]["happy"],
                 "VALID" if r["valid_for_iemocap"] else "INVALID")

    # ---- (b) annotator judge
    cfg = load_yaml(repo_root() / "configs" / "perception_judge.yaml")
    x, index = features("emotion2vec_base")
    soft = pd.read_parquet(gen_dir(paths.data_cache) / "annotator_soft_labels.parquet").set_index("utt_id").reindex(index["utt_id"])
    keep = (soft["mass4"].fillna(0) >= cfg["min_vote_mass"]).to_numpy()
    q = torch.from_numpy(np.nan_to_num(soft[Q_COLS].to_numpy(dtype=np.float32)))
    xt = torch.from_numpy(x.astype(np.float32))
    sess, spk = index["session"].to_numpy(), index["speaker"].to_numpy()
    idx = {"train": np.flatnonzero((sess != 5) & (spk != DEV_SPEAKER) & keep), "dev": np.flatnonzero((spk == DEV_SPEAKER) & keep),
           "test": np.flatnonzero((sess == 5) & keep)}
    assert not set(spk[idx["train"]]) & set(spk[idx["test"]]) and set(sess[idx["test"]]) == {5}
    idx = {k: torch.from_numpy(v) for k, v in idx.items()}
    runs, models = [], {}
    for head_type, hp in cfg["head_types"].items():
        for seed in cfg["seeds"]:
            head, dev_kl, epoch = train_one(xt, q, idx, cfg, hp["hidden"], seed)
            test_kl = float(kl_divergence(q[idx["test"]].numpy(), predict(head, xt[idx["test"]])).mean())
            runs.append({"head": head_type, "seed": seed, "best_epoch": epoch, "dev_kl": dev_kl, "test_kl": test_kl})
            models[(head_type, seed)] = head
    runs = pd.DataFrame(runs)
    runs.to_csv(out / "annotator_judge_runs.csv", index=False)
    selected = runs.groupby("head")["dev_kl"].mean().idxmin()
    head = models[(selected, cfg["save_seed"])]
    s5 = np.flatnonzero(sess == 5)
    probs = predict(head, xt[s5])
    r = evaluate(probs, index["label4"].astype(str).iloc[s5])
    r.pop("confusion").to_csv(out / f"confusion_{ANNOTATOR_JUDGE}.csv")
    kept5 = keep[s5]
    r["mean_KL_to_annotators"] = float(kl_divergence(q[s5].numpy()[kept5], probs[kept5]).mean())
    prior = q[idx["train"]].numpy().mean(axis=0)
    r["mean_KL_train_prior_baseline"] = float(kl_divergence(q[s5].numpy()[kept5], np.tile(prior, (kept5.sum(), 1))).mean())
    r.update({"selected_head": selected, "saved_seed": cfg["save_seed"], "dev_speaker": DEV_SPEAKER,
              "split_sizes": {k: len(v) for k, v in idx.items()}})
    report[ANNOTATOR_JUDGE] = r
    ckpt = repo_root() / "checkpoints" / "judges" / f"{ANNOTATOR_JUDGE}.pt"
    head.save(ckpt, judge=ANNOTATOR_JUDGE, backbone="emotion2vec_base", head_type=selected, seed=cfg["save_seed"],
              trained_on="IEMOCAP Sessions 1-4 minus Ses04F (per-annotator soft labels, C-E* evaluators)",
              backbone_note="emotion2vec base saw IEMOCAP audio without labels during self-supervised pretraining",
              valid_sessions=[5], test_metrics={k: v for k, v in r.items()},
              layer_weights=head.layer_weights().detach().numpy().tolist())
    (out / "judge_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{'judge':42s} {'n':>5s} {'UA':>6s} {'WA':>6s}  recall neu/hap/ang/sad   IEMOCAP")
    for j in (*CROWD, ANNOTATOR_JUDGE):
        v = report[j]
        rc = v["per_class_recall"]
        print(f"{j:42s} {v['n']:5d} {v['UA']:6.3f} {v['WA']:6.3f}  {rc['neutral']:.2f}/{rc['happy']:.2f}/{rc['angry']:.2f}/{rc['sad']:.2f}"
              f"      {'valid' if v['valid_for_iemocap'] else 'INVALID'}")
    a = report[ANNOTATOR_JUDGE]
    print(f"annotator judge: head {selected}; mean KL to annotators {a['mean_KL_to_annotators']:.3f} "
          f"(train-prior baseline {a['mean_KL_train_prior_baseline']:.3f}); splits {a['split_sizes']}")
    for j in (*CROWD, ANNOTATOR_JUDGE):
        print(f"\nconfusion {j} (rows = S5 consensus label, cols = prediction):")
        print(pd.read_csv(out / f"confusion_{j}.csv", index_col=0).to_string())


if __name__ == "__main__":
    main()
