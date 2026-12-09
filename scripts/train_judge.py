"""Train an IEMOCAP 4-class judge head on cached frozen features (run extract_features.py first).

Train: Sessions 1-4 minus one held-out speaker (early stopping). Test: Session 5.
Both head types (linear, MLP) are trained for every seed. The type is picked by mean dev UA,
and the saved head is seed ``save_seed`` of that type. Test numbers are reported for every run.

Outputs: checkpoints/judges/<judge>.pt
         results/judges/<judge>/{metrics.json, runs.csv, confusion_test.csv, test_predictions.parquet}
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import copy
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from serhack.config import load_paths, load_yaml, repo_root
from serhack.metrics.classification import confusion, per_class_recall, ua, wa
from serhack.recognizers.base import TARGETS
from serhack.recognizers.judge import LayerWeightedHead
from serhack.recognizers.registry import load_models_config
from serhack.utils.log import get_logger
from serhack.utils.seed import seed_everything

log = get_logger("train_judge")
EXPECTED_UA = (0.55, 0.75)  # frozen-SSL + small head on IEMOCAP S5 is typically ~0.60-0.70


def judge_name_for(backbone: str) -> str:
    for name, spec in load_models_config()["recognizers"].items():
        if spec.get("type") == "head_judge" and spec.get("backbone") == backbone:
            return name
    raise KeyError(f"no head_judge recognizer for backbone {backbone!r} in configs/models.yaml")


def predict(head: nn.Module, x: torch.Tensor) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        return torch.softmax(head(x), dim=-1).numpy()


def train_one(x, y, splits, cfg, hidden, seed, class_weights):
    seed_everything(seed, deterministic=True)
    head = LayerWeightedHead(x.shape[1], x.shape[2], len(TARGETS), hidden=hidden, dropout=cfg["dropout"])
    tr, dv = splits["train"], splits["dev"]
    head.set_normalization(x[tr])
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    gen = torch.Generator().manual_seed(seed)
    y_dev = y[dv].numpy()
    best = (-1.0, 0, None)
    for epoch in range(1, cfg["max_epochs"] + 1):
        head.train()
        perm = tr[torch.randperm(len(tr), generator=gen)]
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss_fn(head(x[b]), y[b]).backward()
            opt.step()
        dev_ua = ua(y_dev, predict(head, x[dv]).argmax(1), labels=range(len(TARGETS)))
        if dev_ua > best[0]:
            best = (dev_ua, epoch, copy.deepcopy(head.state_dict()))
        elif epoch - best[1] >= cfg["patience"]:
            break
    head.load_state_dict(best[2])
    return head.eval(), best[0], best[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)

    paths, cfg = load_paths(), load_yaml(repo_root() / "configs" / "judge.yaml")
    judge = judge_name_for(args.backbone)
    stem = paths.data_cache / "features" / f"{args.backbone}_iemocap4"
    feats = np.load(f"{stem}.npy")
    index = pd.read_parquet(f"{stem}.parquet")
    x = torch.from_numpy(feats.astype(np.float32))
    y = torch.tensor(index["label4"].map({t: i for i, t in enumerate(TARGETS)}).to_numpy(), dtype=torch.long)

    in_train_sessions = index["session"].isin(cfg["train_sessions"])
    masks = {
        "train": in_train_sessions & (index["speaker"] != cfg["dev_speaker"]),
        "dev": in_train_sessions & (index["speaker"] == cfg["dev_speaker"]),
        "test": index["session"] == cfg["test_session"],
    }
    splits = {k: torch.from_numpy(np.flatnonzero(m.to_numpy())) for k, m in masks.items()}
    counts = {k: index.loc[m, "label4"].value_counts().reindex(TARGETS).to_dict() for k, m in masks.items()}
    log.info("%s on %s %s: %s", judge, args.backbone, tuple(feats.shape), {k: len(v) for k, v in splits.items()})
    n_c = torch.bincount(y[splits["train"]], minlength=len(TARGETS)).float()
    class_weights = n_c.sum() / (len(TARGETS) * n_c)

    y_test = y[splits["test"]].numpy()
    runs, models = [], {}
    for head_type, hp in cfg["head_types"].items():
        for seed in cfg["seeds"]:
            head, dev_ua, epoch = train_one(x, y, splits, cfg, hp["hidden"], seed, class_weights)
            pred = predict(head, x[splits["test"]]).argmax(1)
            runs.append({"head": head_type, "seed": seed, "best_epoch": epoch, "dev_ua": dev_ua,
                         "test_ua": ua(y_test, pred, labels=range(len(TARGETS))), "test_wa": wa(y_test, pred),
                         "layer_weights": head.layer_weights().detach().numpy().round(3).tolist()})
            models[(head_type, seed)] = head
            log.info("%-6s seed %d: epoch %3d dev UA %.3f | test UA %.3f WA %.3f", head_type, seed, epoch, dev_ua, runs[-1]["test_ua"], runs[-1]["test_wa"])
    runs = pd.DataFrame(runs)
    summary = runs.groupby("head")[["dev_ua", "test_ua", "test_wa"]].agg(["mean", "std"]).round(4)
    selected = summary[("dev_ua", "mean")].idxmax()
    head = models[(selected, cfg["save_seed"])]

    probs = predict(head, x[splits["test"]])
    pred = probs.argmax(1)
    y_names, p_names = [TARGETS[i] for i in y_test], [TARGETS[i] for i in pred]
    cm = confusion(y_names, p_names, TARGETS)
    test_ua, test_wa = ua(y_names, p_names, TARGETS), wa(y_names, p_names)
    flag = None if EXPECTED_UA[0] <= test_ua <= EXPECTED_UA[1] else f"test UA {test_ua:.3f} outside expected {EXPECTED_UA}"

    ckpt = repo_root() / "checkpoints" / "judges" / f"{judge}.pt"
    meta = {"judge": judge, "backbone": args.backbone, "head_type": selected, "seed": cfg["save_seed"],
            "dev_speaker": cfg["dev_speaker"], "test_ua": test_ua, "test_wa": test_wa,
            "layer_weights": head.layer_weights().detach().numpy().tolist()}
    head.save(ckpt, **meta)

    out = paths.results / "judges" / judge
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    cm.to_csv(out / "confusion_test.csv")
    pd.DataFrame({"utt_id": index.loc[masks["test"], "utt_id"].to_numpy(), "true": y_names, "pred": p_names,
                  **{f"p_{t}": probs[:, i] for i, t in enumerate(TARGETS)}}).to_parquet(out / "test_predictions.parquet", index=False)
    metrics = {
        "judge": judge, "backbone": args.backbone, "selected_head": selected, "saved_seed": cfg["save_seed"],
        "split_sizes": {k: len(v) for k, v in splits.items()}, "class_counts": counts,
        "saved_model": {"test_ua": test_ua, "test_wa": test_wa, "per_class_recall": per_class_recall(y_names, p_names, TARGETS)},
        "all_seeds": {h: {m: {"mean": float(summary.loc[h, (m, "mean")]), "std": float(summary.loc[h, (m, "std")])}
                          for m in ("dev_ua", "test_ua", "test_wa")} for h in summary.index},
        "flag": flag, "checkpoint": str(ckpt.relative_to(repo_root())),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n{judge}  (backbone {args.backbone}; dev speaker {cfg['dev_speaker']})")
    print(summary.to_string())
    print(f"\nselected head: {selected} (by mean dev UA); saved seed {cfg['save_seed']} -> {ckpt.relative_to(repo_root())}")
    print(f"Session 5 test: UA {test_ua:.4f}  WA {test_wa:.4f}")
    print(f"per-class recall: { {k: round(v, 3) for k, v in per_class_recall(y_names, p_names, TARGETS).items()} }")
    print(f"layer weights: {np.round(meta['layer_weights'], 3).tolist()}")
    print(cm.to_string())
    print(f"FLAG: {flag}" if flag else "UA within expected range.")


if __name__ == "__main__":
    main()
