"""Part B hardening: augmentation renders, feature caches, baseline/hardened heads, CREMA-D test scoring, clean-accuracy table.

  aug       render K=2 label-preserving augmentations per IEMOCAP Session 1-4 utterance (CPU, resumable, 4 workers)
            -> data_cache/hardening/aug/<dialog>/<utt>__k<k>.wav, data_cache/hardening/aug/index.parquet
            (--estimate N: render N random items first and print the projected total time)
  extract   layer-mean features for one backbone: --set clean (IEMOCAP 4-class, all sessions; Session 5 = test only) or
            --set aug -> data_cache/hardening/features/<backbone>_<set>.{npy,parquet} (resumable; --estimate prints a
            projection from a timed random sample first)
  train     baseline and hardened LINEAR heads, seeds 0-2, for one backbone -> checkpoints/judges/<head>.pt (the seed with
            the best Ses04F criterion) + results/hardening/judges/<head>/{runs.csv, metrics.json, s5_predictions.parquet}
  cremad    manifest of the 698 CREMA-D test-actor NEU/HAP/ANG/SAD clips for scoring with the hard_wavlm / hard_w2v2
            scorers (sweep_score.py) into results/hardening/cremad/shards
  table     results/final/v3/hardening_clean_accuracy.{md,csv}
  eval-subset  data_cache/hardening/eval_subset.parquet: the RL eval-store items referenced by mode == "mean" rows of
            every run's eval_map.parquet and by every best-of-n map (for the hard_* scorers in the queue)

Leakage: every training file (clean and augmented) and every augmentation source/destination passes
serhack.hardening.check_training_source; the training loader refuses anything else.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import soundfile as sf

from serhack import hardening as H
from serhack.config import load_paths, load_yaml, repo_root, rl_work_dir
from serhack.utils.log import get_logger
from serhack.utils.shards import ShardStore

log = get_logger("hardening")
K_VERSIONS = 2
HEADS = {"wavlm_odyssey": "wavlm_iemocap", "wav2vec2_base": "w2v2_iemocap"}
INDEX_COLS = ["utt_id", "session", "speaker", "gender", "mode", "dialog", "label4", "duration", "path"]


def hdir(paths=None) -> Path:
    return (paths or load_paths()).data_cache / "hardening"


def iemocap4(paths) -> pd.DataFrame:
    from serhack.data import iemocap

    meta = iemocap.to_four_class(pd.read_parquet(paths.data_cache / "iemocap_metadata.parquet"))
    meta["label4"] = meta["label4"].astype(str)
    return meta


# ------------------------------------------------------------------------------------------------ aug
def _render_aug(task: tuple) -> dict:
    item_id, utt, session, src, dst, a, iemocap_root, aug_dir = task
    info = {"item_id": item_id}
    try:
        H.check_training_source(src, utt, session, iemocap_root, aug_dir)
        H.check_training_source(dst, utt, session, iemocap_root, aug_dir)
        x, sr = sf.read(src, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16_000:
            raise ValueError(f"expected 16 kHz IEMOCAP audio, got {sr}")
        t0 = time.time()
        y, extra = H.apply_aug(x, a, sr)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst + ".tmp.wav", y, sr, subtype="PCM_16")
        os.replace(dst + ".tmp.wav", dst)
        info.update(extra)
        info.update(render_s=time.time() - t0, duration_src=len(x) / sr, duration_aug=len(y) / sr,
                    level_change_db=H.rms_db(y) - H.rms_db(x), peak_aug=float(np.max(np.abs(y))) if len(y) else 0.0)
    except Exception as e:  # noqa: BLE001 - record and continue
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def aug_tasks(paths) -> tuple[pd.DataFrame, list[tuple]]:
    meta = iemocap4(paths)
    meta = meta[meta["session"].isin(H.ALLOWED_SESSIONS)].reset_index(drop=True)
    root, aug_dir = str(paths.iemocap_root), str(hdir(paths) / "aug")
    rows, tasks = [], []
    for r in meta.itertuples():
        for k in range(K_VERSIONS):
            a = H.sample_aug(r.utt_id, k)
            dst = str(H.aug_path(aug_dir, r.utt_id, k).resolve())
            item_id = f"{r.utt_id}__k{k}"
            rows.append({"item_id": item_id, "utt_id": r.utt_id, "k": k, "session": int(r.session), "speaker": r.speaker,
                         "gender": r.gender, "mode": r.mode, "dialog": r.dialog, "label4": r.label4, "source_path": r.path,
                         "path": dst, "duration": float(r.duration), **a})
            tasks.append((item_id, r.utt_id, int(r.session), r.path, dst, a, root, aug_dir))
    return pd.DataFrame(rows), tasks


def cmd_aug(args) -> None:
    paths = load_paths()
    index, tasks = aug_tasks(paths)
    store = ShardStore(hdir(paths) / "aug" / "_render_shards")
    done = store.done_keys()
    dur = dict(zip(index["item_id"], index["duration"]))
    todo = [t for t in tasks if t[0] not in done]
    total_audio = sum(dur[t[0]] for t in tasks)
    log.info("%d augmented items (%d S1-4 utterances x K=%d, %.2f h of source audio); %d to render with %d workers",
             len(tasks), len(tasks) // K_VERSIONS, K_VERSIONS, total_audio / 3600, len(todo), args.workers)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.estimate and todo:
            rng = np.random.default_rng(0)
            sample = [todo[i] for i in rng.choice(len(todo), size=min(args.estimate, len(todo)), replace=False)]
            t0 = time.time()
            res = list(pool.map(_render_aug, sample, chunksize=1))
            wall = time.time() - t0
            store.write(pd.DataFrame(res))
            audio = sum(dur[t[0]] for t in sample)
            rest = sum(dur[t[0]] for t in todo) - audio
            print(f"ESTIMATE: {len(sample)} items ({audio:.0f} s audio) in {wall:.1f} s with {args.workers} workers -> "
                  f"{audio / wall:.1f} s audio per s; remaining {rest / 3600:.2f} h audio -> ~{rest / (audio / wall) / 60:.0f} min", flush=True)
            done = store.done_keys()
            todo = [t for t in tasks if t[0] not in done]
            if args.estimate_only:
                return
        t0 = time.time()
        for s in range(0, len(todo), 400):
            store.write(pd.DataFrame(list(pool.map(_render_aug, todo[s:s + 400], chunksize=4))))
            log.info("rendered %d/%d (%.0f s)", min(s + 400, len(todo)), len(todo), time.time() - t0)
    info = store.read()
    out = index.merge(info, on="item_id", how="left")
    if "error" in out and out["error"].notna().any():
        log.error("%d render errors, e.g. %s", int(out["error"].notna().sum()), out["error"].dropna().iloc[0])
    out.to_parquet(hdir(paths) / "aug" / "index.parquet", index=False)
    log.info("wrote %s (%d rows)", hdir(paths) / "aug" / "index.parquet", len(out))


# ------------------------------------------------------------------------------------------------ extract
def feature_stem(paths, backbone: str, which: str) -> Path:
    return hdir(paths) / "features" / f"{backbone}_{which}"


def cmd_extract(args) -> None:
    import torch

    from serhack.recognizers.backbones import requires_fp32
    from serhack.recognizers.base import SAMPLE_RATE, length_batches
    from serhack.recognizers.judge import make_backbone
    from serhack.recognizers.registry import backbone_spec
    from serhack.utils.audio import load_audio
    from serhack.utils.gpu import gpu_status, thermal_pause

    torch.set_num_threads(args.threads)
    paths = load_paths()
    if args.set == "clean":
        index = iemocap4(paths)[INDEX_COLS].copy()
    else:
        aug = pd.read_parquet(hdir(paths) / "aug" / "index.parquet")
        if "error" in aug and aug["error"].notna().any():
            raise SystemExit("augmentation index has render errors; re-run `aug` first")
        for r in aug.itertuples():
            H.check_training_source(r.path, r.utt_id, r.session)
        index = aug[["item_id", "utt_id", "k", "session", "speaker", "gender", "mode", "dialog", "label4", "duration_aug", "path"]].rename(
            columns={"duration_aug": "duration"})
    index = index.reset_index(drop=True)
    stem = feature_stem(paths, args.backbone, args.set)
    stem.parent.mkdir(parents=True, exist_ok=True)
    spec = backbone_spec(args.backbone)
    fp16 = not requires_fp32(spec)  # wav2vec2: fp16 autocast, the path HeadJudge uses at inference (and extract_features.py)
    device = torch.device("cuda")
    bb = make_backbone(spec, device)
    lengths = (index["duration"].to_numpy() * SAMPLE_RATE).round().astype(int).tolist()
    batches = length_batches(lengths, args.batch_size, int(args.max_batch_seconds * SAMPLE_RATE))
    log.info("%s / %s: %d clips, %.2f h audio, %d batches, %s", args.backbone, args.set, len(index), sum(lengths) / SAMPLE_RATE / 3600,
             len(batches), "fp16 autocast" if fp16 else "fp32, TF32 off")

    def run(idx):
        wavs = [load_audio(index.at[i, "path"])[0] for i in idx]
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
            return bb.layer_means(wavs).float().cpu().numpy()

    if args.estimate:
        rng = np.random.default_rng(0)
        pick = rng.choice(len(batches), size=min(args.estimate, len(batches)), replace=False)
        run(batches[pick[0]])  # warm-up
        t0 = time.time()
        sec = 0.0
        for b in pick:
            run(batches[b])
            sec += sum(lengths[i] for i in batches[b]) / SAMPLE_RATE
        wall = time.time() - t0
        total = sum(lengths) / SAMPLE_RATE
        print(f"ESTIMATE {args.backbone}/{args.set}: {len(pick)} random batches ({sec:.0f} s audio) in {wall:.1f} s -> "
              f"{sec / wall:.0f} s audio per s; all {total / 3600:.2f} h -> ~{total / (sec / wall) / 60:.1f} min (+ thermal pauses)", flush=True)
        if args.estimate_only:
            return

    # Resumable chunks: every ~args.chunk utterances the finished rows go to <stem>.chunks/chunk_*.npz (atomic write);
    # a crash loses at most one chunk. GPU temperature is logged per chunk, with a thermal pause (80 C -> 70 C).
    shape = (len(index), bb.num_layers, bb.dim)
    cdir = Path(f"{stem}.chunks")
    cdir.mkdir(parents=True, exist_ok=True)
    feats = np.zeros(shape, dtype=np.float16)
    done = np.zeros(len(index), dtype=bool)
    for f in sorted(cdir.glob("chunk_*.npz")):
        z = np.load(f)
        if z["feats"].shape[1:] != shape[1:]:
            raise SystemExit(f"chunk {f} has the wrong shape; delete {cdir}")
        feats[z["idx"]] = z["feats"]
        done[z["idx"]] = True
    t0 = time.time()
    todo = [b for b in batches if not done[b].all()]
    log.info("%d batches to run (%d clips already in %d chunks)", len(todo), int(done.sum()), len(list(cdir.glob("chunk_*.npz"))))
    pending: list[int] = []
    n_chunk = len(list(cdir.glob("chunk_*.npz")))

    def write_chunk() -> None:
        nonlocal pending, n_chunk
        if not pending:
            return
        idx = np.array(pending)
        tmp = cdir / f"tmp_chunk_{n_chunk:05d}.npz"
        np.savez(tmp, idx=idx, feats=feats[idx])
        os.replace(tmp, cdir / f"chunk_{n_chunk:05d}.npz")
        n_chunk += 1
        pending = []
        s = gpu_status() or {}
        log.info("chunk %d: %d/%d clips (%.0f s) GPU %s C %s MiB", n_chunk, int(done.sum()), len(index), time.time() - t0,
                 s.get("temp_c"), s.get("mem_mib"))
        thermal_pause(log, max_c=80.0, resume_c=70.0)

    for idx in todo:
        out = run(idx)
        if not np.isfinite(out).all():
            raise RuntimeError("non-finite features")
        feats[idx] = out.astype(np.float16)
        done[idx] = True
        pending += list(idx)
        thermal_pause(log, max_c=80.0, resume_c=70.0)  # per batch as well (cheap nvidia-smi query)
        if len(pending) >= args.chunk:
            write_chunk()
    write_chunk()
    if not done.all():
        raise RuntimeError("not every clip was extracted")
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite features (fp16 overflow?)")
    np.save(f"{stem}.npy", feats)
    index.to_parquet(f"{stem}.parquet", index=False)
    for f in cdir.glob("chunk_*.npz"):
        f.unlink()
    cdir.rmdir()
    log.info("saved %s.npy %s in %.0f s", stem, shape, time.time() - t0)


# ------------------------------------------------------------------------------------------------ train
def load_training(paths, backbone: str, cfg: dict):
    """Clean + augmented features with every training/dev file checked by the leakage guard."""
    import torch

    from serhack.recognizers.base import TARGETS

    c_stem, a_stem = feature_stem(paths, backbone, "clean"), feature_stem(paths, backbone, "aug")
    index = pd.read_parquet(f"{c_stem}.parquet")
    aidx = pd.read_parquet(f"{a_stem}.parquet")
    in_train = index["session"].isin(cfg["train_sessions"])
    masks = {"train": in_train & (index["speaker"] != cfg["dev_speaker"]), "dev": in_train & (index["speaker"] == cfg["dev_speaker"]),
             "test": index["session"] == cfg["test_session"]}
    for r in index[in_train].itertuples():  # every clean training / dev file
        H.check_training_source(r.path, r.utt_id, r.session)
    for r in aidx.itertuples():  # every augmented file
        H.check_training_source(r.path, r.utt_id, r.session)
    if set(cfg["train_sessions"]) - set(H.ALLOWED_SESSIONS):
        raise H.LeakageError(f"train_sessions {cfg['train_sessions']} include a session outside 1-4")
    x = torch.from_numpy(np.load(f"{c_stem}.npy").astype(np.float32))
    x_aug = torch.from_numpy(np.load(f"{a_stem}.npy").astype(np.float32))
    cls = {t: i for i, t in enumerate(TARGETS)}
    y = torch.tensor(index["label4"].map(cls).to_numpy(), dtype=torch.long)
    row = {u: i for i, u in enumerate(index["utt_id"])}
    aug_of = torch.full((len(index), K_VERSIONS), -1, dtype=torch.long)
    for j, (u, k, lab) in enumerate(zip(aidx["utt_id"], aidx["k"], aidx["label4"])):
        i = row[u]
        if index.at[i, "label4"] != lab:
            raise ValueError(f"augmented {u} k{k} label {lab} != source label")
        aug_of[i, int(k)] = j
    splits = {k: torch.from_numpy(np.flatnonzero(m.to_numpy())) for k, m in masks.items()}
    if (aug_of[splits["train"]] < 0).any() or (aug_of[splits["dev"]] < 0).any():
        raise ValueError("some Session 1-4 clip has no augmented version")
    dev_rows = splits["dev"]
    dev_aug = (aug_of[dev_rows].reshape(-1), dev_rows.repeat_interleave(K_VERSIONS))
    return H.TrainData(x=x, y=y, x_aug=x_aug, aug_of=aug_of, splits=splits), index, dev_aug


def cmd_train(args) -> None:
    import torch

    from serhack.metrics.classification import per_class_recall, ua, wa
    from serhack.recognizers.base import TARGETS

    torch.set_num_threads(args.threads)
    paths, cfg = load_paths(), load_yaml(repo_root() / "configs" / "judge.yaml")
    cfg = {**cfg, "batch_size": cfg["batch_size"]}
    data, index, dev_aug = load_training(paths, args.backbone, cfg)
    tr = data.splits["train"]
    n_c = torch.bincount(data.y[tr], minlength=len(TARGETS)).float()
    class_weights = n_c.sum() / (len(TARGETS) * n_c)
    test = data.splits["test"]
    y_test = [TARGETS[i] for i in data.y[test].numpy()]
    out_root = paths.results / "hardening" / "judges"
    runs, preds, models = [], [], {}
    seeds = args.seeds
    for variant in ("baseline", "hardened"):
        name = f"{HEADS[args.backbone]}_{variant}"
        for seed in seeds:
            head, info = H.train_head(data, cfg, seed, variant == "hardened", class_weights, dev_aug, log=log, hidden=None)
            with torch.no_grad():
                probs = torch.softmax(head(data.x[test]), dim=-1).numpy()
            pred = [TARGETS[i] for i in probs.argmax(1)]
            rec = per_class_recall(y_test, pred, TARGETS)
            runs.append({"head": name, "variant": variant, "seed": seed, **{k: v for k, v in info.items() if k != "history"},
                         "s5_ua": ua(y_test, pred, TARGETS), "s5_wa": wa(y_test, pred), **{f"s5_recall_{t}": rec[t] for t in TARGETS},
                         "layer_weights": head.layer_weights().detach().numpy().round(3).tolist()})
            preds.append(pd.DataFrame({"head": name, "seed": seed, "utt_id": index.loc[test.numpy(), "utt_id"].to_numpy(), "true": y_test,
                                       "pred": pred, **{f"p_{t}": probs[:, i] for i, t in enumerate(TARGETS)}}))
            (out_root / name).mkdir(parents=True, exist_ok=True)
            pd.DataFrame(info["history"], columns=["epoch", "dev_clean_ua", "dev_aug_ua", "criterion"]).to_csv(
                out_root / name / f"history_s{seed}.csv", index=False)
            models[(name, seed)] = head
            head.save(out_root / name / f"head_s{seed}.pt", head=name, seed=seed, backbone=args.backbone, **{k: v for k, v in info.items() if k != "history"})
    runs = pd.DataFrame(runs)
    preds = pd.concat(preds, ignore_index=True)
    for name, g in runs.groupby("head", sort=False):
        best = g.sort_values(["dev_criterion", "seed"], ascending=[False, True]).iloc[0]
        seed = int(best["seed"])
        runs.loc[g.index, "selected"] = runs.loc[g.index, "seed"] == seed
        ckpt = repo_root() / "checkpoints" / "judges" / f"{name}.pt"
        head = models[(name, seed)]
        meta = {"judge": name, "backbone": args.backbone, "head_type": "linear", "seed": seed, "dev_speaker": cfg["dev_speaker"],
                "selection": "best seed by mean(clean dev UA, augmented dev UA) on Ses04F",
                "variant": "hardened" if name.endswith("hardened") else "baseline",
                "mix": "50% clean / 50% augmented per batch (32 of 64)" if name.endswith("hardened") else "100% clean",
                "dev_clean_ua": float(best["dev_clean_ua"]), "dev_aug_ua": float(best["dev_aug_ua"]),
                "test_ua": float(best["s5_ua"]), "test_wa": float(best["s5_wa"]),
                "layer_weights": head.layer_weights().detach().numpy().tolist()}
        head.save(ckpt, **meta)
        d = out_root / name
        g2 = runs[runs["head"] == name]
        g2.to_csv(d / "runs.csv", index=False)
        preds[preds["head"] == name].to_parquet(d / "s5_predictions.parquet", index=False)
        (d / "metrics.json").write_text(json.dumps({**meta, "checkpoint": str(ckpt.relative_to(repo_root())),
                                                    "all_seeds": g2.drop(columns=["layer_weights"]).to_dict("records")}, indent=2, default=float),
                                        encoding="utf-8")
        log.info("%s: kept seed %d -> %s", name, seed, ckpt.relative_to(repo_root()))
    show = ["head", "seed", "selected", "best_epoch", "epochs_run", "steps_total", "aug_fraction", "dev_clean_ua", "dev_aug_ua",
            "dev_criterion", "s5_ua", "s5_wa", *[f"s5_recall_{t}" for t in TARGETS]]
    print(runs[show].round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------ CREMA-D test manifest
def cremad_manifest(paths) -> pd.DataFrame:
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    m = meta[(meta["split"] == "test") & meta["is_valid"] & meta["emotion"].isin(["NEU", "HAP", "ANG", "SAD"])].copy()
    return pd.DataFrame({"item_id": m["clip_id"], "kind": "clip", "setting_id": "cremad_test", "family": "cremad_test",
                         "clip_id": m["clip_id"], "neutral_clip_id": m["clip_id"], "actor_id": m["actor_id"].astype(int),
                         "sentence": m["sentence"], "emotion": m["emotion"], "level": m["level"], "path": m["path_16k"]}).reset_index(drop=True)


def cmd_cremad(args) -> None:
    paths = load_paths()
    man = cremad_manifest(paths)
    out = hdir(paths) / "cremad_test_manifest.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    man.to_parquet(out, index=False)
    print(f"wrote {out}: {len(man)} clips {man['emotion'].value_counts().to_dict()}")


# ------------------------------------------------------------------------------------------------ eval subset
def eval_subset(paths) -> pd.DataFrame:
    """RL eval-store items referenced by mode == "mean" rows of every run's eval_map and by every best-of-n map."""
    man = pd.read_parquet(rl_work_dir(paths) / "eval" / "manifest.parquet")
    ids = set()
    for root in {paths.results, repo_root() / "results"}:
        for p in (root / "rl" / "runs").glob("*/eval_map.parquet"):
            e = pd.read_parquet(p, columns=["item_id", "mode"])
            ids |= set(e.loc[e["mode"] == "mean", "item_id"])
        for p in (root / "rl" / "bon").glob("*/bon_map.parquet"):
            ids |= set(pd.read_parquet(p, columns=["item_id"])["item_id"])
    return man[man["item_id"].isin(ids)].reset_index(drop=True)


def cmd_eval_subset(args) -> None:
    paths = load_paths()
    sub = eval_subset(paths)
    out = hdir(paths) / "eval_subset.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out.with_suffix(".tmp"), index=False)
    os.replace(out.with_suffix(".tmp"), out)
    print(f"wrote {out}: {len(sub)} items")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aug")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--estimate", type=int, default=0, help="time this many random items first and print a projection")
    a.add_argument("--estimate-only", action="store_true")
    e = sub.add_parser("extract")
    e.add_argument("--backbone", required=True, choices=sorted(HEADS))
    e.add_argument("--set", required=True, choices=["clean", "aug"])
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--max-batch-seconds", type=float, default=30.0, help="padded audio cap per batch (a longer clip runs alone)")
    e.add_argument("--chunk", type=int, default=200, help="utterances per resumable chunk")
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--estimate", type=int, default=0, help="time this many random batches first and print a projection")
    e.add_argument("--estimate-only", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--backbone", required=True, choices=sorted(HEADS))
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--threads", type=int, default=4)
    sub.add_parser("cremad")
    sub.add_parser("eval-subset")
    tb = sub.add_parser("table")
    tb.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    if args.cmd == "table":
        from hardening_table import main as table_main  # noqa: PLC0415  (scripts/ is on sys.path when run as a script)

        return table_main(args.n_boot)
    {"aug": cmd_aug, "extract": cmd_extract, "train": cmd_train, "cremad": cmd_cremad, "eval-subset": cmd_eval_subset}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
