"""Train a CREMA-D crowd-perception judge on cached frozen features (extract_features.py --dataset cremad4).

Targets are the rebuilt audio-only crowd vote distributions restricted to {neutral, happy, angry, sad}
and renormalised. Clips with < min_vote_mass of their votes in those classes are dropped. The loss is
soft cross-entropy, which equals KL(q || p) up to the entropy of q. Training uses train actors only,
early stopping uses mean KL on dev actors, and the head type is picked by mean dev KL over seeds.
Test actors are used for reporting only.

Outputs: checkpoints/judges/cremad_crowd_judge_<backbone>.pt
         results/judges/cremad_crowd_judge_<backbone>/{metrics.json, runs.csv, test_predictions.parquet,
                                                       confusion_test_vs_{crowd,intended}.csv}
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import copy
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from serhack.config import load_paths, load_yaml, repo_root
from serhack.data.cremad import crowd_soft_labels
from serhack.metrics.classification import confusion, ece, kl_divergence, per_class_recall, ua, wa
from serhack.recognizers.base import TARGETS
from serhack.recognizers.judge import LayerWeightedHead
from serhack.utils.log import get_logger
from serhack.utils.seed import seed_everything

log = get_logger("train_perception_judge")
CREMAD_TO_TARGET = {"NEU": "neutral", "HAP": "happy", "ANG": "angry", "SAD": "sad"}
Q_COLS = [f"q_{t}" for t in TARGETS]


def soft_ce(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return -(q * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def predict(head, x):
    head.eval()
    with torch.no_grad():
        return torch.softmax(head(x), dim=-1).numpy()


def train_one(x, q, idx, cfg, hidden, seed):
    seed_everything(seed, deterministic=True)
    head = LayerWeightedHead(x.shape[1], x.shape[2], len(TARGETS), hidden=hidden, dropout=cfg["dropout"])
    tr, dv = idx["train"], idx["dev"]
    head.set_normalization(x[tr])
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    q_dev = q[dv].numpy()
    best = (np.inf, 0, None)
    for epoch in range(1, cfg["max_epochs"] + 1):
        head.train()
        perm = tr[torch.randperm(len(tr), generator=gen)]
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            soft_ce(head(x[b]), q[b]).backward()
            opt.step()
        dev_kl = float(kl_divergence(q_dev, predict(head, x[dv])).mean())
        if dev_kl < best[0]:
            best = (dev_kl, epoch, copy.deepcopy(head.state_dict()))
        elif epoch - best[1] >= cfg["patience"]:
            break
    head.load_state_dict(best[2])
    return head.eval(), best[0], best[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)

    paths, cfg = load_paths(), load_yaml(repo_root() / "configs" / "perception_judge.yaml")
    judge = f"cremad_crowd_judge_{args.backbone}"
    stem = paths.data_cache / "features" / f"{args.backbone}_cremad4"
    feats = np.load(f"{stem}.npy")
    index = pd.read_parquet(f"{stem}.parquet")
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet").set_index("clip_id")
    soft = crowd_soft_labels(meta.reset_index(), cfg["min_vote_mass"]).set_index("clip_id").reindex(index["clip_id"])
    index = index.assign(intended=index["emotion"].map(CREMAD_TO_TARGET), keep=soft["keep"].to_numpy(),
                         mass4=soft["mass4"].to_numpy(), crowd_majority=index["clip_id"].map(meta["aud_majority"]))
    index["crowd"] = index["crowd_majority"].map(lambda m: CREMAD_TO_TARGET.get(m) if isinstance(m, str) and ":" not in m else None)

    # ---- drop accounting
    dropped = {}
    for split in ("train", "dev", "test"):
        s = index["split"] == split
        dropped[split] = {"total": int(s.sum()), "dropped": int((s & ~index["keep"]).sum()),
                          "dropped_by_intended": index.loc[s & ~index["keep"], "intended"].value_counts().reindex(TARGETS, fill_value=0).to_dict()}
    log.info("clips dropped (vote mass in 4 classes < %.2f): %s", cfg["min_vote_mass"], {k: v["dropped"] for k, v in dropped.items()})

    x = torch.from_numpy(feats.astype(np.float32))
    q = torch.from_numpy(np.nan_to_num(soft[Q_COLS].to_numpy(dtype=np.float32)))
    idx = {name: torch.from_numpy(np.flatnonzero(((index["split"] == cfg[f"{name}_split"]) & index["keep"]).to_numpy()))
           for name in ("train", "dev", "test")}
    assert not set(index.loc[idx["train"].numpy(), "actor_id"]) & set(index.loc[idx["test"].numpy(), "actor_id"])
    log.info("%s on %s %s: %s", judge, args.backbone, tuple(feats.shape), {k: len(v) for k, v in idx.items()})

    runs, models = [], {}
    for head_type, hp in cfg["head_types"].items():
        for seed in cfg["seeds"]:
            head, dev_kl, epoch = train_one(x, q, idx, cfg, hp["hidden"], seed)
            test_kl = float(kl_divergence(q[idx["test"]].numpy(), predict(head, x[idx["test"]])).mean())
            runs.append({"head": head_type, "seed": seed, "best_epoch": epoch, "dev_kl": dev_kl, "test_kl": test_kl})
            models[(head_type, seed)] = head
            log.info("%-6s seed %d: epoch %3d dev KL %.4f | test KL %.4f", head_type, seed, epoch, dev_kl, test_kl)
    runs = pd.DataFrame(runs)
    summary = runs.groupby("head")[["dev_kl", "test_kl"]].agg(["mean", "std"]).round(4)
    selected = summary[("dev_kl", "mean")].idxmin()
    head = models[(selected, cfg["save_seed"])]

    # ---- test-actor evaluation (all test clips for intended; single 4-class majority for crowd)
    test_all = np.flatnonzero((index["split"] == cfg["test_split"]).to_numpy())
    probs = predict(head, x[test_all])
    t = index.iloc[test_all].reset_index(drop=True)
    t["pred"] = [TARGETS[i] for i in probs.argmax(1)]
    for i, name in enumerate(TARGETS):
        t[f"p_{name}"] = probs[:, i]
    tq = q[test_all].numpy()
    has_crowd = t["crowd"].notna().to_numpy()
    kept = t["keep"].to_numpy()
    tidx = {name: i for i, name in enumerate(TARGETS)}

    def block(ref: str, mask: np.ndarray) -> dict:
        d = t[mask]
        return {"n": int(mask.sum()), "UA": ua(d[ref], d["pred"], TARGETS), "WA": wa(d[ref], d["pred"]),
                "per_class_recall": per_class_recall(d[ref], d["pred"], TARGETS),
                "ECE": ece(probs[mask], d[ref].map(tidx).to_numpy(), cfg["ece_bins"])}

    prior = q[idx["train"]].numpy().mean(axis=0)
    results = {
        "vs_crowd_majority": block("crowd", has_crowd),
        "vs_intended": block("intended", np.ones(len(t), dtype=bool)),
        "mean_KL_to_crowd": float(kl_divergence(tq[kept], probs[kept]).mean()),
        "mean_KL_train_prior_baseline": float(kl_divergence(tq[kept], np.tile(prior, (kept.sum(), 1))).mean()),
        "n_kept_test": int(kept.sum()),
    }

    ckpt = repo_root() / "checkpoints" / "judges" / f"{judge}.pt"
    head.save(ckpt, judge=judge, backbone=args.backbone, head_type=selected, seed=cfg["save_seed"],
              trained_on="CREMA-D train actors (crowd soft labels)", test_metrics=results,
              layer_weights=head.layer_weights().detach().numpy().tolist())
    out = paths.results / "judges" / judge
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    t.drop(columns=["crowd_majority"]).to_parquet(out / "test_predictions.parquet", index=False)
    confusion(t.loc[has_crowd, "crowd"], t.loc[has_crowd, "pred"], TARGETS).to_csv(out / "confusion_test_vs_crowd.csv")
    confusion(t["intended"], t["pred"], TARGETS).to_csv(out / "confusion_test_vs_intended.csv")
    metrics = {"judge": judge, "backbone": args.backbone, "selected_head": selected, "saved_seed": cfg["save_seed"],
               "min_vote_mass": cfg["min_vote_mass"], "dropped": dropped,
               "split_sizes_kept": {k: len(v) for k, v in idx.items()},
               "all_seeds": {h: {m: {"mean": float(summary.loc[h, (m, "mean")]), "std": float(summary.loc[h, (m, "std")])}
                                 for m in ("dev_kl", "test_kl")} for h in summary.index},
               "test": results, "checkpoint": str(ckpt.relative_to(repo_root()))}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n{judge}")
    print(f"dropped clips (vote mass < {cfg['min_vote_mass']}): " + ", ".join(f"{k} {v['dropped']}/{v['total']}" for k, v in dropped.items()))
    print(summary.to_string())
    print(f"selected head: {selected} (by mean dev KL); saved seed {cfg['save_seed']}")
    for ref in ("vs_crowd_majority", "vs_intended"):
        r = results[ref]
        print(f"  {ref:18s} n={r['n']:4d} UA {r['UA']:.3f} WA {r['WA']:.3f} ECE {r['ECE']:.3f} recall "
              + " ".join(f"{k[:3]} {v:.2f}" for k, v in r["per_class_recall"].items()))
    print(f"  mean KL to crowd (kept test clips, n={results['n_kept_test']}): {results['mean_KL_to_crowd']:.4f} "
          f"(train-prior baseline {results['mean_KL_train_prior_baseline']:.4f})")


if __name__ == "__main__":
    main()
