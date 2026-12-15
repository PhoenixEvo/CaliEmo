# CaliEmo: Calibrated Heterogeneous Distillation with Presence-Masked Visual-Lexical Emoji Fusion

Official reference implementation for **CaliEmo**, a two-stage framework pairing zero-leakage calibrated heterogeneous knowledge distillation with presence-masked visual-lexical emoji fusion (**PRAGMO-2d**) for compact, calibrated fine-grained emotion recognition.

## Overview

CaliEmo decouples offline multi-family teacher capacity from fast, memory-efficient online inference:

1. **Stage 1 (Offline, Training Split Only):** Trains two heterogeneous teacher families -- a large bidirectional encoder (CafeBERT 560M for Vietnamese; RoBERTa-large 355M for English) and a rank-16 LoRA causal LLM (Qwen2.5-7B-Instruct) -- via rare-label-first stratified K-fold cross-validation strictly inside `D_train`. Each fold is temperature-calibrated on a 10% inner validation subset and aggregated under one of two leakage-free regimes:
   - **CaliEmo (50/50):** Equal-weight calibrated fusion targeting peak threshold-independent ranking and rare-class Macro-F1.
   - **CaliEmo-PA:** Out-of-fold per-class Platt prior alignment followed by convex simplex NLL stacking targeting calibrated probabilities and disaggregated human-disagreement alignment.
2. **Stage 2 (Online Compact Student + PRAGMO-2d):** Trains a compact deployable encoder (ViSoBERT 97.6M or RoBERTa-base 125M) with dual-target distillation loss (`alpha = 0.55`, `T_d = 1.5`), optionally paired with **PRAGMO-2d** (+3.15M trainable parameters): a frozen CLIP ViT-B/32 cache over rendered Twemoji glyphs and Unicode/ASCII glosses (100% zero-OOV lexical coverage) gated by a binary symbol presence mask `m_i in {0, 1}` guaranteeing exact zero perturbation (`h'_i == h_{t,i}`) on plain-text comments. Multi-label outputs are decoded via nested 5-fold cross-validated Empirical-Bayes (EB) threshold shrinkage fit strictly on validation logits.

## Key Benchmark Results (Compact 97.6M--128M Students)

| Benchmark | Language / Task | Classes | Matched Hard Baseline (MF1) | Best Compact CaliEmo Student (MF1) | Macro-AP |
|---|---|---:|---:|---:|---:|
| ViGoEmotions (canonical) | VI / Multi-label | 28 | 0.6256 | **0.6467** (CaliEmo + PRAGMO-2d, 100.7M) | **0.7056** |
| UIT-VSMEC | VI / Single-label | 7 | 0.6679 | **0.6970** (CaliEmo + PRAGMO-2d, 100.7M) | **0.7633** |
| SemEval-2018 Task 1 E-c | EN / Multi-label | 11 | 0.6033 | **0.6128** (CaliEmo, 125M) | **0.6480** |
| GoEmotions (simplified) | EN / Multi-label | 28 | 0.5171 | **0.5384** (CaliEmo + PRAGMO-2d, 128M) | **0.5414** |

- **Human Disagreement Alignment (GoEmotions Raw, 211,225 human ratings):** CaliEmo-PA halves raw student Macro-ECE (`0.1131 -> 0.0563`), cuts raw SoftBCE by 33.5%, and compact 128M `CaliEmo-PA + PRAGMO-2d` achieves lower post-Platt SoftBrier (`0.01188`, `p_Holm = 0.047`) and SoftJSD (`0.01228`, `p_Holm = 0.040`) on 4,620 disagreement comments than both the matched baseline and a 355M 3-fold RoBERTa-large teacher.
- **Deployment Efficiency (NVIDIA A100-SXM4-80GB, batch size 32, sequence length 160):** `3,001.2` comments/s (`0.333 ms/sample`, `673.7 MB` peak VRAM) for CaliEmo and `2,788.2` comments/s (`0.359 ms/sample`, `1,069.8 MB` VRAM) with PRAGMO-2d -- delivering `32.0x` speedup over single Qwen2.5-7B LoRA inference and `107.5x` over the full K-fold teacher ensemble.

## Repository Structure

```text
CaliEmo/
|-- src/
|   |-- core/                    # Shared pooling, losses, canonical split audit, text helpers
|   `-- q2/                      # CaliEmo core modules (distillation, PRAGMO-2d, EB eval, taxonomy, cache)
|-- scripts/
|   |-- q2_train_oof_fold.py     # Stage 1: leakage-free K-fold OOF encoder & LoRA LLM teachers
|   |-- q2_train_ched_student.py # Stage 2: compact student distillation (+ optional PRAGMO-2d)
|   |-- q2_train_hage.py         # Negative-control label-graph falsification baselines
|   |-- q2_train_pragmo.py       # Hard-label emoji fusion control ablations
|   |-- q2_analyze_mve.py        # Paired bootstrap + Holm-Bonferroni + EB threshold analysis
|   |-- q2_analyze_goemotions_human_soft.py # GoEmotions Raw 211K disagreement evaluation
|   |-- q2_ipm_deep_diagnostics.py          # Stratified symbol & case-study diagnostics
|   |-- q2_benchmark_latency.py  # GPU inference latency, throughput, and peak VRAM benchmark
|   |-- q2_build_master_ssot.py  # Master result aggregation
|   `-- q2_generate_paper_figures.py        # Reproducible publication figure generator
|-- docs/                        # Static emoji/emoticon glosses and label metadata
|-- outputs/q2_master_ssot/      # Aggregated JSON summaries for exact table & figure verification
|-- tests/                       # Standalone unit test suite (pytest)
|-- modal_q2_app.py              # Cloud GPU orchestration entrypoint (Modal)
|-- requirements.txt
`-- LICENSE
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verify the installation with the standalone unit test suite:

```bash
pytest -q
```

## Datasets

All four evaluation benchmarks are public and should be obtained from their respective official sources:

1. **ViGoEmotions (canonical split):** Place official `train.csv`, `val.csv`, and `test.csv` under `data/vigoemotions/`.
2. **UIT-VSMEC, SemEval-2018 Task 1 E-c, and GoEmotions (simplified + raw):** Loaded automatically via Hugging Face `datasets` in `src/q2/datasets.py`.

## Reproduction Guide

### Stage 1: Offline Calibrated Heterogeneous OOF Teachers

```bash
# Bidirectional encoder teacher (fold f of K)
python scripts/q2_train_oof_fold.py --teacher-type encoder --dataset vigoemotions --model-name uitnlp/CafeBERT --num-folds 5 --fold-idx 0 --output-dir outputs/oof_cafe/fold_0

# Causal LLM LoRA teacher (fold f of K)
python scripts/q2_train_oof_fold.py --teacher-type llm_lora --dataset vigoemotions --model-name Qwen/Qwen2.5-7B-Instruct --num-folds 3 --fold-idx 0 --output-dir outputs/oof_qwen/fold_0
```

### Stage 2: Compact Student Distillation and Evaluation

```bash
python scripts/q2_train_ched_student.py \
  --dataset vigoemotions \
  --data-dir data/vigoemotions \
  --docs-dir docs \
  --model-name uitnlp/visobert \
  --soft-targets-path outputs/oof_teachers/cal_hetero_oof.npy \
  --alpha 0.55 \
  --distill-temperature 1.5 \
  --seed 42 \
  --output-dir outputs/students/caliemo_s42
```

Add `--symbol-cache-dir <cache_dir>` to enable the frozen CLIP Twemoji+gloss PRAGMO-2d branch.

### Cloud GPU Orchestration (Modal)

Full multi-seed campaigns, prior-aligned GoEmotions stacking, and hyperparameter sensitivity sweeps can be launched via `modal_q2_app.py`:

```bash
modal run modal_q2_app.py::run_ched_vigo_full
modal run modal_q2_app.py::run_phase5b_goemotions
modal run modal_q2_app.py::run_phase5b_goemotions_pa_opt
modal run modal_q2_app.py::run_vigo_sensitivity_sweep
```

### Reproducing Figures from Master SSOT JSON

```bash
python scripts/q2_generate_paper_figures.py
```

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.
