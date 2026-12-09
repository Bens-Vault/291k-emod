# ser-hack: reward hacking speech emotion recognizers with RL prosody edits

Final project for CMPSC 291K (Intro to Robot Learning), UCSB.

A REINFORCE policy edits only the prosody of neutral speech: pitch shift, pitch range, tempo, gain and energy
contour, rendered with PSOLA. Its reward is one speech emotion recognizer's score for a target emotion. Each episode
is one step, so the problem is a contextual bandit with a learned per-clip baseline. We then audit the edited speech
with judges that were not optimised: other recognizers, two CREMA-D crowd-label judges, quality metrics (UTMOS, DNSMOS,
WER, speaker similarity) and a small blind listening check. The goal is to separate real emotional change from
shortcuts the reward model can be pushed into. The audit covers several checks:
- artefact-only PSOLA round trips;
- a validity table of which recognizers can detect each emotion;
- wide vs clean action bounds, best-of-n random search and a plausibility penalty;
- re-rendering with the WORLD vocoder;
- zero-shot transfer to IEMOCAP Session 5;
- reward heads hardened with augmentation.

Experiments use CREMA-D and IEMOCAP. Neither dataset is redistributed here.

## Repository layout

```
src/serhack/      library: data, prosody editing/measurement, recognizers, RL (env, policy, REINFORCE/PPO), statistics
scripts/          pipeline: data prep, feature extraction, judge training, sweeps, RL training/evaluation, analyses
analysis/         report figure scripts and a small plausibility check (read the outputs of the pipeline)
configs/          data, model, judge and experiment-queue configuration (paths.example.yaml -> paths.yaml)
```

This repository holds code and configuration only. Datasets, audio, model weights, checkpoints, caches, results and
figures are not included. Running the code writes outputs to `results/` (summary tables in `results/final/`),
`data_cache/` and `figs/`, all git-ignored.

## Setup

Tested with **Python 3.11** on Windows 11 with an NVIDIA RTX 4050 Laptop GPU (6 GB). Package versions are pinned in
`requirements.txt`. That list is every third-party package the code imports, at the versions installed in the
environment the experiments ran in.

```bash
python -m venv .venv                          # Python 3.11 (or: conda create -n ser-hack python=3.11)
# activate it: .venv\Scripts\activate (Windows) or source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                              # installs src/serhack

cp configs/paths.example.yaml configs/paths.yaml   # then set the dataset roots
python scripts/check_env.py
```

`torch`/`torchaudio` come from the PyTorch CUDA 13.0 wheel index. For another CUDA version or CPU-only, install
torch 2.11 from the matching index first.

Pretrained recognizers download from Hugging Face / ModelScope on first use. `configs/models.yaml` lists each one,
where it comes from and why it is used or excluded. emotion2vec+ is excluded because of possible training-data
contamination (the reasoning is in the comments of `configs/models.yaml`; `scripts/sanity_report.py` reproduces the
check).

## Data

| Dataset | Where to get it | Put it at |
|---|---|---|
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D (audio in `AudioWAV/`, plus `VideoDemographics.csv` and `finishedResponses.csv` / `finishedEmoResponses.csv`; ODbL) | the `cremad_root` in `configs/paths.yaml` |
| IEMOCAP | https://sail.usc.edu/iemocap/ (request form; USC license) | the `iemocap_root` in `configs/paths.yaml` |

Then build the metadata, the speaker-disjoint splits (CREMA-D: 64/14/13 actors stratified by sex, seed 0; IEMOCAP:
Session 5 held out) and the 16 kHz cache:

```bash
python scripts/prepare_data.py           # -> data_cache/ (metadata, splits, 16 kHz audio)
python scripts/summarize_data.py         # -> results/data_summary/ (counts and splits)
python scripts/prepare_iemocap_gen.py    # IEMOCAP Session 5 neutral sources (233 clips, 1.5-6 s) -> results/generalization/data_counts.json
```

**CREMA-D crowd votes.** If `processedResults/` is missing, the audio-only vote distributions are rebuilt from
`finishedResponses.csv` with the official tabulation rules:
- questions whose first click took more than 10 s are dropped;
- only voice-only responses count;
- agreement is the majority share.

If `processedResults/tabulatedVotes.csv` exists, it is used instead.

## Prerequisites for the experiments (features, judges, rule sweep)

```bash
python scripts/extract_features.py --backbone wav2vec2_base --dataset iemocap4     # also: --dataset cremad4,
python scripts/extract_features.py --backbone emotion2vec_base --dataset iemocap4  #   for both backbones
python scripts/train_judge.py --backbone wav2vec2_base               # IEMOCAP 4-class judges (one also a reward model)
python scripts/train_perception_judge.py --backbone wav2vec2_base    # CREMA-D crowd-label judges (also emotion2vec_base)
python scripts/iemocap_judges.py                                     # IEMOCAP annotator judge (IEMOCAP zero-shot study)
python scripts/score_cremad.py --recognizer <name>                   # each recognizer in configs/models.yaml
python scripts/sanity_report.py
python scripts/sweep_render.py && python scripts/sweep_score_all.py && python scripts/sweep_analyze.py   # rule sweep
python scripts/measure_cremad_prosody.py                             # prosody table used by plausibility and features
python scripts/rescore_odyssey.py                                    # exact fp32 Odyssey scores used in all tables
```

Each script documents its options under `--help`. Every long step is resumable.

## Experiments: one command each

The experiments run as resumable job queues. A job's commands are listed in the YAML file, and
`scripts/run_queue.py` runs a queue unattended. It writes `results/queue_status.json` with the wall time and peak
GPU memory of every job, and skips finished jobs on restart.

| Experiment | Command | Produces |
|---|---|---|
| **RL training** (REINFORCE, clean bounds, 6 reward/target settings × 3 seeds), checkpoint evaluation, **best-of-n random search**, plausibility penalty, **round trips** (J1) | `python scripts/run_queue.py --queue configs/queue.yaml` | `results/rl/runs/<run>/` and `results/rl/bon/`, then `scripts/aggregate.py` → `results/final/` |
| One RL run on its own | `python scripts/rl_train.py --reward-model odyssey_wavlm_categorical --target angry --seed 0 --bounds clean` then `python scripts/rl_eval.py --runs odyssey_wavlm_categorical__angry__global__reinforce__s0__clean` | `results/rl/runs/<run>/{config.json, log.csv, checkpoints/, eval_map.parquet}` |
| Best-of-n on its own | `python scripts/bon.py --reward-model odyssey_wavlm_categorical --target angry --bounds clean --ns 1 4 16 64` | `results/rl/bon/...` → `results/final/best_of_n.csv` |
| Round trips on their own | `python scripts/roundtrip_control.py render`, score with `sweep_score_all.py`, then `... analyze` (see the script docstring) | `results/final/roundtrip_table.csv`, `residual_prosody.csv` |
| **Main results table** (reward and judges, neutral → final, acted references) | `python scripts/aggregate.py` | `results/final/overoptimization_clean.csv`, `details.txt`, `summary.md` |
| Loudness-matched round trips (F1), wide-bound runs (F2) | `python scripts/run_queue.py --queue configs/queue_followup.yaml` | `results/final/roundtrip_matched_*.csv`, `bounds_clean_vs_wide.csv` |
| **Validity table**, clustered-bootstrap intervals, artefact-corrected judges, transfer, tempo, ensemble re-ranking | `python scripts/reanalysis_v2.py` | `results/final/v2/validity_table.csv`, `headline_clustered.csv`, `roundtrip_corrected.csv`, `tempo_summary.txt`, `ensemble_comparison.csv`, `claims.md` |
| Judge stress test (judges on round-tripped acted clips) | `python scripts/judge_stress.py render`, `... score`, `... analyze` | `results/final/v2/judge_stress_*.csv` |
| **IEMOCAP zero-shot** and **WORLD re-rendering** | `python scripts/run_queue.py --queue configs/queue_generalization.yaml` (jobs G0/G1 and W1-W3; G2/G3 are marked cancelled and are skipped) | `results/final/v2/generalization/`, `results/final/v2/world/` |
| WORLD on its own | `python scripts/world_render.py render`, score, `... analyze` | `results/final/v2/world/*.csv`, `summary.md` |
| Arousal-valence analysis | `python scripts/arousal_valence.py` | `results/final/v3/arousal_valence*.md`, `av_*.csv` |
| **Hardening** (augmented reward heads): build heads, then re-optimise against them | `python scripts/hardening.py aug`, `... extract --backbone {wavlm_odyssey,wav2vec2_base} --set {clean,aug}`, `... train --backbone ...`, `... table`, then `python scripts/run_queue.py --queue configs/queue_hardening.yaml` and `python scripts/hardening_analysis.py` | `results/final/v3/hardening_*.{md,csv}`; summary in `hardening_summary.md` |
| wav2vec2 precision and input-normalisation checks | `python scripts/w2v2_fp32_consistency.py`, `python scripts/w2v2_input_norm_gain.py` | `results/final/v3/w2v2_*.md` |
| Blind listening check | `python scripts/make_listening_kit.py`, rate in `results/listening/blind/rate.html`, then `python scripts/analyze_listening.py --ratings <ratings.csv>` | `results/listening/blind/analysis/report.md` |
| Plausibility of neutral vs acted-angry prosody | `python analysis/plausibility_neutral_vs_angry.py` | printed table |
| **Figures** (from saved results, no training) | `python analysis/plot_fig_training.py` and `python analysis/plot_fig_overopt.py` (after `aggregate.py` and `arousal_valence.py`) | `figs/fig_training.pdf`, `figs/fig_overopt.pdf` |

Everything needs the datasets and the cached audio and scores produced by the steps above. The figure scripts only
read `results/final/` (`checkpoints_all.csv`, `v3/av_trajectories.csv`, `v3/arousal_valence_tables.md`).

### RL settings (all runs)

Global Gaussian policy over 5 pre-squash action dimensions:
- σ0 = 0.5, log σ clamped to [−3, 1];
- Adam, learning rate 0.05;
- 32 clips × 4 samples per iteration, 160 iterations;
- entropy bonus 0, checkpoint every 16 iterations;
- evaluation uses the mean action on the 155 neutral test clips.

The baseline is an MLP with an input LayerNorm and one hidden layer of 64 tanh units. Its input is 773-d (mean-pooled
wav2vec2-base layer 6, plus 5 speaker-normalised prosody z-scores). It is fit with 4 Adam steps at learning rate 1e-3
per iteration. See `scripts/rl_train.py`, `src/serhack/rl/`.

## Hardware and compute

- One NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), Windows 11, Python 3.11, CUDA 13.x driver.
- One RL run (160 iterations, one seed) takes 10–15 minutes.
- The logged experiment queues total about 20 GPU-hours over 88 jobs (`scripts/run_queue.py` writes the per-job
  times to `results/queue_status.json`). Feature extraction, judge training and scoring outside the queues add roughly
  another 10 hours.

## License

Code: MIT (see `LICENSE`). `src/serhack/metrics/utmos22/` keeps its own license. CREMA-D is under ODbL/DbCL and
IEMOCAP under USC's license; get both from their original sources.
