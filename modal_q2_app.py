"""Modal A100 entrypoint for Q2 HAGE-ML and PRAGMO-HAGE experiments.

Design guarantees:
1. Strictly mounts ONLY the three canonical ViGoEmotions CSVs (train/val/test) and verifies
   their LF-normalized SHA-256 hashes at runtime; ``data/vigoemotions_extended`` is never
   uploaded or mounted.
2. Pre-warms Hugging Face weights and the Zero-OOV CLIP+Twemoji visual-lexical symbol cache
   once in a single container before parallel fan-out (zero volume write races).
3. Persists every completed seed immediately to Volume ``emovis-q2-runs`` with resume-safe
   idempotency so interrupted campaigns never lose finished seeds.

Usage:
    modal run modal_q2_app.py::run_mve_vigo
    modal run modal_q2_app.py::run_suite --suite pragmo_mve_semeval2018
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

APP_NAME = "emovis-q2-research"
RUNS_VOLUME_NAME = "emovis-q2-runs"
HF_CACHE_VOLUME_NAME = "emovis-q2-hf-cache"

ROOT = Path(__file__).resolve().parent


def _local_vigo_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for fname in ("train.csv", "val.csv", "test.csv"):
        path = ROOT / "data" / "vigoemotions" / fname
        if path.is_file():
            hashes[fname] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return hashes


EXPECTED_VIGO_HASHES = _local_vigo_hashes()

_base_pip_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "transformers==4.52.4",
        "tokenizers>=0.19.0",
        "sentencepiece>=0.2.0",
        "protobuf>=3.20.0",
        "datasets>=2.18.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "emoji==2.15.0",
        "pillow>=10.0.0",
    )
    .env(
        {
            "USE_TF": "0",
            "USE_FLAX": "0",
            "TRANSFORMERS_NO_TF": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": "/root/.cache/huggingface",
            "PYTHONPATH": "/root",
        }
    )
    .workdir("/root")
)


def _attach_project_files(img: modal.Image) -> modal.Image:
    return (
        img.add_local_dir(str(ROOT / "src"), remote_path="/root/src")
        .add_local_dir(str(ROOT / "scripts"), remote_path="/root/scripts")
        .add_local_dir(str(ROOT / "docs"), remote_path="/root/docs")
        .add_local_file(
            str(ROOT / "data" / "vigoemotions" / "train.csv"),
            remote_path="/root/data/vigoemotions/train.csv",
        )
        .add_local_file(
            str(ROOT / "data" / "vigoemotions" / "val.csv"),
            remote_path="/root/data/vigoemotions/val.csv",
        )
        .add_local_file(
            str(ROOT / "data" / "vigoemotions" / "test.csv"),
            remote_path="/root/data/vigoemotions/test.csv",
        )
    )


image = _attach_project_files(_base_pip_image)
llm_image = _attach_project_files(_base_pip_image.pip_install("peft>=0.12.0", "accelerate>=0.34.0"))

app = modal.App(APP_NAME, image=image)
runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)
hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

_hf_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


def _verify_canonical_vigo(data_dir: Path) -> None:
    if "extended" in str(data_dir).lower():
        raise RuntimeError(f"Refusing extended path: {data_dir}")
    for fname, expected in EXPECTED_VIGO_HASHES.items():
        fpath = data_dir / fname
        actual = hashlib.sha256(fpath.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Canonical SHA-256 mismatch for {fname}: {actual} != {expected}")


@app.function(
    gpu="A100",
    volumes={
        "/runs": runs_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[_hf_secret],
    timeout=60 * 30,
)
def prepare_assets(
    dataset: str,
    model_name: str,
    revision: str | None = None,
    build_symbol_cache: bool = True,
    clip_model_name: str = "openai/clip-vit-base-patch32",
) -> dict[str, Any]:
    """Warm HF weights and build shared Zero-OOV CLIP+Twemoji symbol cache once."""
    from transformers import AutoModel, AutoTokenizer

    from src.q2.datasets import load_q2_dataset
    from src.q2.emoji_cache import (
        SymbolEmbeddingLookup,
        build_clip_visual_lexical_cache,
        extract_affective_symbols,
    )

    if dataset == "vigoemotions":
        _verify_canonical_vigo(Path("/root/data/vigoemotions"))

    # Warm backbone & tokenizer cache once so parallel workers do not race on HF downloads.
    kwargs: dict[str, Any] = {}
    if revision:
        kwargs["revision"] = revision
    use_fast = not any(k in model_name.lower() for k in ("visobert", "cafebert"))
    AutoTokenizer.from_pretrained(model_name, use_fast=use_fast, **kwargs)
    AutoModel.from_pretrained(model_name, **kwargs)

    cache_stats: dict[str, Any] = {}
    if build_symbol_cache:
        cache_dir = Path("/runs/_shared_symbol_cache") / dataset
        if (cache_dir / "symbol_vocab.json").is_file() and (cache_dir / "symbol_embeddings.npz").is_file():
            lookup = SymbolEmbeddingLookup.load(cache_dir)
            cache_stats = {"reused": True, "num_symbols": len(lookup.symbol_to_index), "dim": lookup.dim}
        else:
            bundle = load_q2_dataset(
                dataset,
                data_dir="/root/data/vigoemotions",
                docs_dir="/root/docs",
            )
            all_raw = (
                list(bundle.train.raw_texts)
                + list(bundle.validation.raw_texts)
                + list(bundle.test.raw_texts)
            )
            unique_syms = sorted(
                {
                    sym.canonical_unicode
                    for txt in all_raw
                    for sym in extract_affective_symbols(txt, include_emoticons=True)
                }
            )
            lookup, cache_stats = build_clip_visual_lexical_cache(
                unique_syms,
                docs_dir="/root/docs",
                clip_model_name=clip_model_name,
                fetch_visual_pngs=True,
            )
            lookup.save(cache_dir, extra_metadata=cache_stats)

    hf_cache_vol.commit()
    runs_vol.commit()
    print("Prepared assets:", json.dumps(cache_stats, indent=2))
    return cache_stats


@app.function(
    gpu="A100",
    max_containers=6,
    volumes={
        "/runs": runs_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[_hf_secret],
    timeout=60 * 60 * 2,
)
def run_single_job(
    suite_name: str,
    job: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute one Q2 training/evaluation seed on an A100 and commit outputs immediately."""
    runs_vol.reload()
    hf_cache_vol.reload()

    name = str(job["name"])
    dataset = str(job.get("dataset", "vigoemotions"))
    script_rel = str(job.get("script", "scripts/q2_train_hage.py"))
    out_dir = Path("/runs") / suite_name / name

    if dataset == "vigoemotions":
        _verify_canonical_vigo(Path("/root/data/vigoemotions"))

    metrics_file = out_dir / "metrics.json"
    if (
        not overwrite
        and metrics_file.is_file()
        and (out_dir / "val_probs.npy").is_file()
        and (out_dir / "test_probs.npy").is_file()
    ):
        print(f"[SKIP] Already completed: {suite_name}/{name}")
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        f"/root/{script_rel}",
        "--output-dir",
        str(out_dir),
        "--docs-dir",
        "/root/docs",
    ]
    if dataset == "vigoemotions":
        cmd.extend(["--data-dir", "/root/data/vigoemotions"])
    if "q2_train_pragmo.py" in script_rel:
        cmd.extend(["--symbol-cache-dir", f"/runs/_shared_symbol_cache/{dataset}"])

    for flag, val in job.get("args", {}).items():
        if isinstance(val, bool):
            if val:
                cmd.append(f"--{flag}")
        elif val is not None:
            cmd.extend([f"--{flag}", str(val)])

    print(f"[RUN] {suite_name}/{name} -> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    runs_vol.commit()

    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    ev = data.get("evaluation", {})
    if "shrunk_eb" in ev:
        print(
            f"[DONE] {name} | MF1(shrunk)={ev['shrunk_eb']['test_macro_f1']:.4f} "
            f"| mAP={ev['greedy']['test_macro_ap']:.4f} "
            f"| SemF1={ev['shrunk_eb']['test_sem_f1_hier']:.4f} "
            f"| gap={ev['shrunk_eb']['val_minus_test_gap']:+.4f}"
        )
    else:
        print(f"[DONE] {name} | test_macro_f1={ev.get('test_macro_f1')}")
    return data


@app.local_entrypoint()
def run_suite(
    suite: str = "hage_mve_vigo",
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Run one named Q2 suite in parallel on Modal A100 GPUs."""
    from scripts.q2_kaggle_push import build_suite_jobs

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    jobs, _ = build_suite_jobs(suite, seeds=seed_list)
    first_args = jobs[0]["args"]
    dataset = str(jobs[0].get("dataset", "vigoemotions"))
    needs_cache = any("q2_train_pragmo.py" in str(j.get("script", "")) for j in jobs)

    print(f"[modal_q2] Preparing assets for suite={suite} ({len(jobs)} jobs, seeds={seed_list})...")
    prepare_assets.remote(
        dataset=dataset,
        model_name=str(first_args["model-name"]),
        revision=first_args.get("revision"),
        build_symbol_cache=needs_cache,
    )

    print(f"[modal_q2] Fanning out {len(jobs)} A100 jobs (max_containers=6)...")
    results = list(
        run_single_job.starmap([(suite, job, overwrite) for job in jobs])
    )
    print(f"[modal_q2] Suite {suite} finished ({len(results)}/{len(jobs)} jobs).")


@app.local_entrypoint()
def run_mve_vigo(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Run all 18 canonical ViGoEmotions MVE jobs (HAGE-ML + PRAGMO-HAGE) in parallel."""
    from scripts.q2_kaggle_push import build_suite_jobs

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    hage_jobs, _ = build_suite_jobs("hage_mve_vigo", seeds=seed_list)
    pragmo_jobs, _ = build_suite_jobs("pragmo_mve_vigo", seeds=seed_list)

    print("[modal_q2] Step 1/2: Warming ViSoBERT + building shared Zero-OOV CLIP+Twemoji cache...")
    cache_stats = prepare_assets.remote(
        dataset="vigoemotions",
        model_name="uitnlp/visobert",
        revision="196a62afad9cbe4f52a54aabad828b13f0eec59a",
        build_symbol_cache=True,
    )
    print("[modal_q2] Cache stats:", json.dumps(cache_stats))

    work_items = [("hage_mve_vigo", j, overwrite) for j in hage_jobs] + [
        ("pragmo_mve_vigo", j, overwrite) for j in pragmo_jobs
    ]
    print(f"[modal_q2] Step 2/2: Fanning out {len(work_items)} A100 jobs (max_containers=6)...")
    results = list(run_single_job.starmap(work_items))
    print(f"[modal_q2] All {len(results)}/{len(work_items)} MVE jobs completed cleanly!")


@app.function(
    image=llm_image,
    gpu="A100-80GB",
    volumes={
        "/runs": runs_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[_hf_secret],
    timeout=60 * 60 * 2,
)
def run_llm_lora_job(
    suite_name: str,
    job: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run one LoRA 7B LLM fine-tuning & evaluation job on an A100-80GB."""
    runs_vol.reload()
    hf_cache_vol.reload()
    _verify_canonical_vigo(Path("/root/data/vigoemotions"))

    name = str(job["name"])
    out_dir = Path("/runs") / suite_name / name
    metrics_file = out_dir / "metrics.json"
    if (
        not overwrite
        and metrics_file.is_file()
        and (out_dir / "val_probs.npy").is_file()
        and (out_dir / "test_probs.npy").is_file()
    ):
        print(f"[SKIP] Already completed LLM job: {suite_name}/{name}")
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "/root/scripts/q2_train_llm_lora.py",
        "--output-dir",
        str(out_dir),
        "--data-dir",
        "/root/data/vigoemotions",
        "--docs-dir",
        "/root/docs",
    ]
    for flag, val in job.get("args", {}).items():
        if isinstance(val, bool):
            if val:
                cmd.append(f"--{flag}")
        elif val is not None:
            cmd.extend([f"--{flag}", str(val)])

    print(f"[RUN LLM] {suite_name}/{name} -> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    hf_cache_vol.commit()
    runs_vol.commit()
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    ev = data.get("evaluation", {})
    print(
        f"[DONE LLM] {name} | MF1(shrunk)={ev['shrunk_eb']['test_macro_f1']:.4f} "
        f"| mAP={ev['greedy']['test_macro_ap']:.4f} "
        f"| SemF1={ev['shrunk_eb']['test_sem_f1_hier']:.4f} "
        f"| gap={ev['shrunk_eb']['val_minus_test_gap']:+.4f}"
    )
    return data


@app.local_entrypoint()
def run_ceiling_diagnostic(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Decisive Case-A vs Case-B diagnostic on canonical ViGoEmotions.

    Runs in parallel on Modal A100:
    1. uitnlp/CafeBERT (560M, 3 seeds, WBCE, lr=2e-5, bs=16)
    2. ViSoBERT + R-Drop(0.5) + PRAGMO-2d concat_only (97M, 3 seeds, WBCE)
    3. Qwen/Qwen2.5-7B-Instruct LoRA multi-label (7B out-of-family LLM, seed 42 canary)
    """
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    suite = "ceiling_diag_vigo"

    print("[modal_q2] Warming CafeBERT tokenizer/weights once...")
    prepare_assets.remote(
        dataset="vigoemotions",
        model_name="uitnlp/CafeBERT",
        revision=None,
        build_symbol_cache=False,
    )

    encoder_jobs: list[tuple[str, dict[str, Any], bool]] = []
    for seed in seed_list:
        encoder_jobs.append(
            (
                suite,
                {
                    "name": f"vigo_cafebert_wbce_s{seed}",
                    "dataset": "vigoemotions",
                    "script": "scripts/q2_train_hage.py",
                    "args": {
                        "dataset": "vigoemotions",
                        "text-policy": "preserve_emoji",
                        "model-name": "uitnlp/CafeBERT",
                        "primary-loss": "wbce",
                        "no-label-attention": True,
                        "graph-mode": "none",
                        "ad-con-weight": 0.0,
                        "batch-size": 16,
                        "eval-batch-size": 32,
                        "learning-rate": 2e-5,
                        "head-lr-multiplier": 2.0,
                        "epochs": 10,
                        "patience": 3,
                        "fp16": True,
                        "seed": seed,
                    },
                },
                overwrite,
            )
        )
    for seed in seed_list:
        encoder_jobs.append(
            (
                suite,
                {
                    "name": f"vigo_visobert_rdrop_pragmo2d_s{seed}",
                    "dataset": "vigoemotions",
                    "script": "scripts/q2_train_pragmo.py",
                    "args": {
                        "dataset": "vigoemotions",
                        "text-policy": "preserve_emoji",
                        "model-name": "uitnlp/visobert",
                        "revision": "196a62afad9cbe4f52a54aabad828b13f0eec59a",
                        "fusion-mode": "concat_only",
                        "graph-mode": "none",
                        "no-label-attention": True,
                        "primary-loss": "wbce",
                        "ad-con-weight": 0.0,
                        "cf-weight": 0.0,
                        "rdrop-alpha": 0.5,
                        "batch-size": 32,
                        "eval-batch-size": 64,
                        "learning-rate": 5e-5,
                        "head-lr-multiplier": 2.0,
                        "epochs": 12,
                        "patience": 3,
                        "fp16": True,
                        "seed": seed,
                    },
                },
                overwrite,
            )
        )

    llm_job = {
        "name": "vigo_qwen25_7b_lora_s42",
        "args": {
            "dataset": "vigoemotions",
            "text-policy": "raw",
            "model-name": "Qwen/Qwen2.5-7B-Instruct",
            "pooling": "mean",
            "lora-r": 16,
            "lora-alpha": 32,
            "batch-size": 16,
            "grad-accum": 2,
            "eval-batch-size": 64,
            "learning-rate": 2e-4,
            "epochs": 5,
            "patience": 2,
            "seed": 42,
        },
    }

    print("[modal_q2] Spawning Qwen2.5-7B LoRA canary on A100-80GB in parallel with 6 encoder A100 runs...")
    llm_call = run_llm_lora_job.spawn(suite, llm_job, overwrite)
    enc_results = list(run_single_job.starmap(encoder_jobs))
    llm_result = llm_call.get()
    print(f"[modal_q2] Ceiling diagnostic complete: {len(enc_results)} encoder runs + 1 Qwen2.5-7B LoRA run!")


@app.function(
    gpu="A100",
    max_containers=5,
    volumes={
        "/runs": runs_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[_hf_secret],
    timeout=60 * 60,
)
def run_oof_encoder_fold(
    suite_name: str,
    model_name: str,
    num_folds: int,
    fold_idx: int,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run one strictly leakage-free OOF fold for CafeBERT (560M) on A100."""
    runs_vol.reload()
    hf_cache_vol.reload()
    _verify_canonical_vigo(Path("/root/data/vigoemotions"))

    out_dir = Path("/runs") / suite_name / "oof_cafebert" / f"fold_{fold_idx}"
    meta_file = out_dir / "fold_meta.json"
    if not overwrite and meta_file.is_file() and (out_dir / "oof_probs_cal.npy").is_file():
        print(f"[SKIP] CafeBERT OOF fold {fold_idx}")
        return json.loads(meta_file.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "/root/scripts/q2_train_oof_fold.py",
        "--teacher-type", "encoder",
        "--dataset", "vigoemotions",
        "--data-dir", "/root/data/vigoemotions",
        "--docs-dir", "/root/docs",
        "--text-policy", "preserve_emoji",
        "--model-name", model_name,
        "--num-folds", str(num_folds),
        "--fold-idx", str(fold_idx),
        "--batch-size", "16",
        "--eval-batch-size", "64",
        "--learning-rate", "2e-5",
        "--epochs", "10",
        "--patience", "3",
        "--output-dir", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    runs_vol.commit()
    return json.loads(meta_file.read_text(encoding="utf-8"))


@app.function(
    image=llm_image,
    gpu="A100-80GB",
    max_containers=3,
    volumes={
        "/runs": runs_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[_hf_secret],
    timeout=60 * 60 * 2,
)
def run_oof_llm_fold(
    suite_name: str,
    model_name: str,
    num_folds: int,
    fold_idx: int,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run one strictly leakage-free OOF fold for Qwen2.5-7B LoRA on A100-80GB."""
    runs_vol.reload()
    hf_cache_vol.reload()
    _verify_canonical_vigo(Path("/root/data/vigoemotions"))

    out_dir = Path("/runs") / suite_name / "oof_qwen25_7b" / f"fold_{fold_idx}"
    meta_file = out_dir / "fold_meta.json"
    if not overwrite and meta_file.is_file() and (out_dir / "oof_probs_cal.npy").is_file():
        print(f"[SKIP] Qwen2.5-7B OOF fold {fold_idx}")
        return json.loads(meta_file.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "/root/scripts/q2_train_oof_fold.py",
        "--teacher-type", "llm_lora",
        "--dataset", "vigoemotions",
        "--data-dir", "/root/data/vigoemotions",
        "--docs-dir", "/root/docs",
        "--text-policy", "raw",
        "--model-name", model_name,
        "--num-folds", str(num_folds),
        "--fold-idx", str(fold_idx),
        "--batch-size", "16",
        "--grad-accum", "2",
        "--eval-batch-size", "64",
        "--learning-rate", "2e-4",
        "--epochs", "5",
        "--patience", "2",
        "--output-dir", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    hf_cache_vol.commit()
    runs_vol.commit()
    return json.loads(meta_file.read_text(encoding="utf-8"))


@app.function(
    volumes={"/runs": runs_vol},
    timeout=60 * 10,
)
def merge_oof_teachers(
    suite_name: str,
    cafe_folds: int = 5,
    qwen_folds: int = 3,
) -> dict[str, Any]:
    """Assemble full-train leakage-free OOF teacher soft targets and teacher test ensembles."""
    import numpy as np

    from src.core.data_audit import load_split
    from src.q2.evaluation import compute_calibration_metrics, compute_exact_metrics

    runs_vol.reload()
    train_split = load_split("/root/data/vigoemotions/train.csv", "train")
    n_train, n_labels = train_split.targets.shape
    base = Path("/runs") / suite_name

    def _assemble(subdir: str, k_folds: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        oof_raw = np.zeros((n_train, n_labels), dtype=np.float32)
        oof_cal = np.zeros((n_train, n_labels), dtype=np.float32)
        covered = np.zeros((n_train,), dtype=bool)
        val_raw_list, val_cal_list, test_raw_list, test_cal_list = [], [], [], []
        for f in range(k_folds):
            fdir = base / subdir / f"fold_{f}"
            idx = np.load(fdir / "oof_indices.npy")
            if covered[idx].any():
                raise RuntimeError(f"Overlapping OOF indices in {subdir} fold {f}")
            covered[idx] = True
            oof_raw[idx] = np.load(fdir / "oof_probs_raw.npy")
            oof_cal[idx] = np.load(fdir / "oof_probs_cal.npy")
            val_raw_list.append(np.load(fdir / "val_probs_raw.npy"))
            val_cal_list.append(np.load(fdir / "val_probs_cal.npy"))
            test_raw_list.append(np.load(fdir / "test_probs_raw.npy"))
            test_cal_list.append(np.load(fdir / "test_probs_cal.npy"))
        if not covered.all():
            raise RuntimeError(f"Incomplete OOF coverage in {subdir}: {covered.sum()}/{n_train}")
        return (
            oof_raw,
            oof_cal,
            np.mean(val_raw_list, axis=0).astype(np.float32),
            np.mean(val_cal_list, axis=0).astype(np.float32),
            np.mean(test_raw_list, axis=0).astype(np.float32),
            np.mean(test_cal_list, axis=0).astype(np.float32),
        )

    c_raw, c_cal, c_vr, c_vc, c_tr, c_tc = _assemble("oof_cafebert", cafe_folds)
    q_raw, q_cal, q_vr, q_vc, q_tr, q_tc = _assemble("oof_qwen25_7b", qwen_folds)

    uncal_oof = (0.5 * c_raw + 0.5 * q_raw).astype(np.float32)
    cal_oof = (0.5 * c_cal + 0.5 * q_cal).astype(np.float32)

    out_dir = base / "oof_teachers"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "cafe_oof_raw.npy", c_raw)
    np.save(out_dir / "cafe_oof_cal.npy", c_cal)
    np.save(out_dir / "qwen_oof_raw.npy", q_raw)
    np.save(out_dir / "qwen_oof_cal.npy", q_cal)
    np.save(out_dir / "uncal_hetero_oof.npy", uncal_oof)
    np.save(out_dir / "cal_hetero_oof.npy", cal_oof)

    # Also save K-fold teacher ensembles in standard analyzer layout for direct comparison.
    val_targets = np.load(base / "oof_cafebert" / "fold_0" / "val_targets.npy")
    test_targets = np.load(base / "oof_cafebert" / "fold_0" / "test_targets.npy")
    for name, vp, tp in (
        ("teacher_cafebert_5fold_s0", c_vc, c_tc),
        ("teacher_qwen25_7b_3fold_s0", q_vc, q_tc),
        ("teacher_uncal_hetero_s0", 0.5 * c_vr + 0.5 * q_vr, 0.5 * c_tr + 0.5 * q_tr),
        ("teacher_cal_hetero_s0", 0.5 * c_vc + 0.5 * q_vc, 0.5 * c_tc + 0.5 * q_tc),
    ):
        tdir = base / "teacher_ensembles" / name
        tdir.mkdir(parents=True, exist_ok=True)
        np.save(tdir / "val_probs.npy", vp.astype(np.float32))
        np.save(tdir / "test_probs.npy", tp.astype(np.float32))
        np.save(tdir / "val_targets.npy", val_targets)
        np.save(tdir / "test_targets.npy", test_targets)

    summary = {}
    for label, arr in (
        ("cafe_raw", c_raw),
        ("cafe_cal", c_cal),
        ("qwen_raw", q_raw),
        ("qwen_cal", q_cal),
        ("uncal_hetero", uncal_oof),
        ("cal_hetero", cal_oof),
    ):
        em, _, _ = compute_exact_metrics(train_split.targets, arr, 0.5)
        cm = compute_calibration_metrics(train_split.targets, arr)
        summary[label] = {
            "oof_macro_ap": round(float(em["macro_ap"]), 5),
            "oof_nll": round(float(cm["nll_soft_bce"]), 5),
            "oof_macro_ece": round(float(cm["macro_ece"]), 5),
        }
    (out_dir / "oof_merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    runs_vol.commit()
    print("Merged OOF Teachers Summary:", json.dumps(summary, indent=2))
    return summary


@app.function(
    gpu="A100",
    max_containers=6,
    volumes={
        "/runs": runs_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[_hf_secret],
    timeout=60 * 60,
)
def run_ched_student_job(
    suite_name: str,
    run_name: str,
    soft_filename: str,
    seed: int,
    use_pragmo2d: bool = False,
    alpha: float = 0.55,
    distill_temperature: float = 1.5,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train one compact 97M ViSoBERT CHeD-Emo student seed on A100."""
    runs_vol.reload()
    hf_cache_vol.reload()
    _verify_canonical_vigo(Path("/root/data/vigoemotions"))

    out_dir = Path("/runs") / suite_name / "students" / run_name
    metrics_file = out_dir / "metrics.json"
    if not overwrite and metrics_file.is_file() and (out_dir / "test_probs.npy").is_file():
        print(f"[SKIP] Student {run_name}")
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    soft_path = Path("/runs") / suite_name / "oof_teachers" / soft_filename
    cmd = [
        sys.executable,
        "/root/scripts/q2_train_ched_student.py",
        "--dataset", "vigoemotions",
        "--data-dir", "/root/data/vigoemotions",
        "--docs-dir", "/root/docs",
        "--text-policy", "preserve_emoji",
        "--model-name", "uitnlp/visobert",
        "--revision", "196a62afad9cbe4f52a54aabad828b13f0eec59a",
        "--soft-targets-path", str(soft_path),
        "--alpha", str(alpha),
        "--distill-temperature", str(distill_temperature),
        "--batch-size", "32",
        "--eval-batch-size", "64",
        "--learning-rate", "5e-5",
        "--epochs", "12",
        "--patience", "3",
        "--fp16",
        "--seed", str(seed),
        "--output-dir", str(out_dir),
    ]
    if use_pragmo2d:
        cmd.extend(["--symbol-cache-dir", "/runs/_shared_symbol_cache/vigoemotions"])

    print(f"[RUN STUDENT] {run_name} -> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    runs_vol.commit()
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    ev = data["evaluation"]
    print(
        f"[DONE STUDENT] {run_name} | MF1(shrunk)={ev['shrunk_eb']['test_macro_f1']:.4f} "
        f"| mAP={ev['greedy']['test_macro_ap']:.4f} | SemF1={ev['shrunk_eb']['test_sem_f1_hier']:.4f} "
        f"| ECE={ev['calibration']['raw']['macro_ece']:.4f}->{ev['calibration']['scaled']['macro_ece']:.4f}"
    )
    return data


@app.local_entrypoint()
def run_ched_vigo_full(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Execute full Phase 4A (OOF CafeBERT + Qwen2.5-7B) + Phase 4B (15 ViSoBERT 97M student runs)."""
    suite = "ched_vigo"
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    print("[CHeD-Emo] Phase 4A: Launching 5-fold OOF CafeBERT + 3-fold OOF Qwen2.5-7B LoRA in parallel...")
    cafe_calls = [
        run_oof_encoder_fold.spawn(suite, "uitnlp/CafeBERT", 5, f, overwrite)
        for f in range(5)
    ]
    qwen_calls = [
        run_oof_llm_fold.spawn(suite, "Qwen/Qwen2.5-7B-Instruct", 3, f, overwrite)
        for f in range(3)
    ]
    cafe_metas = [c.get() for c in cafe_calls]
    qwen_metas = [q.get() for q in qwen_calls]
    print(f"[CHeD-Emo] OOF Teachers finished: {len(cafe_metas)} CafeBERT folds + {len(qwen_metas)} Qwen2.5-7B folds.")

    oof_summary = merge_oof_teachers.remote(suite, 5, 3)
    print("[CHeD-Emo] Merged OOF quality:", json.dumps(oof_summary, indent=2))

    student_specs = [
        ("ched_cafe_only", "cafe_oof_cal.npy", False),
        ("ched_qwen_only", "qwen_oof_cal.npy", False),
        ("ched_uncal_hetero", "uncal_hetero_oof.npy", False),
        ("ched_cal_hetero", "cal_hetero_oof.npy", False),
        ("ched_cal_hetero_pragmo2d", "cal_hetero_oof.npy", True),
    ]
    work = [
        (suite, f"{prefix}_s{seed}", soft_file, seed, use_p2d, 0.55, 1.5, overwrite)
        for prefix, soft_file, use_p2d in student_specs
        for seed in seed_list
    ]
    print(f"[CHeD-Emo] Phase 4B: Launching {len(work)} compact 97M ViSoBERT student runs (max_containers=6)...")
    student_results = list(run_ched_student_job.starmap(work))
    print(f"[CHeD-Emo] Phase 4A + 4B COMPLETE! ({len(student_results)}/{len(work)} student runs finished)")


@app.local_entrypoint()
def run_ched_students_only(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Resume Phase 4B only on any Modal profile using already-uploaded oof_teachers/."""
    suite = "ched_vigo"
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    print("[CHeD-Emo] Warming ViSoBERT weights once on this profile...")
    prepare_assets.remote(
        dataset="vigoemotions",
        model_name="uitnlp/visobert",
        revision="196a62afad9cbe4f52a54aabad828b13f0eec59a",
        build_symbol_cache=False,
    )

    student_specs = [
        ("ched_cafe_only", "cafe_oof_cal.npy", False),
        ("ched_qwen_only", "qwen_oof_cal.npy", False),
        ("ched_uncal_hetero", "uncal_hetero_oof.npy", False),
        ("ched_cal_hetero", "cal_hetero_oof.npy", False),
        ("ched_cal_hetero_pragmo2d", "cal_hetero_oof.npy", True),
    ]
    work = [
        (suite, f"{prefix}_s{seed}", soft_file, seed, use_p2d, 0.55, 1.5, overwrite)
        for prefix, soft_file, use_p2d in student_specs
        for seed in seed_list
    ]
    print(f"[CHeD-Emo] Launching {len(work)} compact 97M ViSoBERT student runs (max_containers=6)...")
    student_results = list(run_ched_student_job.starmap(work))
    print(f"[CHeD-Emo] Phase 4B COMPLETE! ({len(student_results)}/{len(work)} student runs finished)")


@app.function(
    gpu="A100",
    max_containers=5,
    volumes={"/runs": runs_vol, "/root/.cache/huggingface": hf_cache_vol},
    secrets=[_hf_secret],
    timeout=60 * 60,
)
def run_oof_encoder_fold_generic(
    suite_name: str,
    dataset: str,
    model_name: str,
    text_policy: str,
    num_folds: int,
    fold_idx: int,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    epochs: int = 10,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generic strictly leakage-free OOF encoder fold for UIT-VSMEC, SemEval-2018, GoEmotions."""
    runs_vol.reload()
    hf_cache_vol.reload()
    out_dir = Path("/runs") / suite_name / "oof_encoder" / f"fold_{fold_idx}"
    meta_file = out_dir / "fold_meta.json"
    if not overwrite and meta_file.is_file() and (out_dir / "oof_probs_cal.npy").is_file():
        print(f"[SKIP] {dataset} encoder OOF fold {fold_idx}")
        return json.loads(meta_file.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "/root/scripts/q2_train_oof_fold.py",
        "--teacher-type", "encoder",
        "--dataset", dataset,
        "--data-dir", "/root/data/vigoemotions",
        "--docs-dir", "/root/docs",
        "--text-policy", text_policy,
        "--model-name", model_name,
        "--num-folds", str(num_folds),
        "--fold-idx", str(fold_idx),
        "--batch-size", str(batch_size),
        "--eval-batch-size", "64",
        "--learning-rate", str(learning_rate),
        "--epochs", str(epochs),
        "--patience", "3",
        "--output-dir", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    hf_cache_vol.commit()
    runs_vol.commit()
    return json.loads(meta_file.read_text(encoding="utf-8"))


@app.function(
    image=llm_image,
    gpu="A100-80GB",
    max_containers=3,
    volumes={"/runs": runs_vol, "/root/.cache/huggingface": hf_cache_vol},
    secrets=[_hf_secret],
    timeout=60 * 60 * 2,
)
def run_oof_llm_fold_generic(
    suite_name: str,
    dataset: str,
    model_name: str,
    num_folds: int,
    fold_idx: int,
    epochs: int = 5,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generic strictly leakage-free OOF Qwen2.5-7B LoRA fold for external benchmarks."""
    runs_vol.reload()
    hf_cache_vol.reload()
    out_dir = Path("/runs") / suite_name / "oof_llm" / f"fold_{fold_idx}"
    meta_file = out_dir / "fold_meta.json"
    if not overwrite and meta_file.is_file() and (out_dir / "oof_probs_cal.npy").is_file():
        print(f"[SKIP] {dataset} LLM OOF fold {fold_idx}")
        return json.loads(meta_file.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "/root/scripts/q2_train_oof_fold.py",
        "--teacher-type", "llm_lora",
        "--dataset", dataset,
        "--data-dir", "/root/data/vigoemotions",
        "--docs-dir", "/root/docs",
        "--text-policy", "raw",
        "--model-name", model_name,
        "--num-folds", str(num_folds),
        "--fold-idx", str(fold_idx),
        "--batch-size", "16",
        "--grad-accum", "2",
        "--eval-batch-size", "64",
        "--learning-rate", "2e-4",
        "--epochs", str(epochs),
        "--patience", "2",
        "--output-dir", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    hf_cache_vol.commit()
    runs_vol.commit()
    return json.loads(meta_file.read_text(encoding="utf-8"))


@app.function(
    volumes={"/runs": runs_vol, "/root/.cache/huggingface": hf_cache_vol},
    secrets=[_hf_secret],
    timeout=60 * 10,
)
def merge_oof_teachers_generic(
    suite_name: str,
    dataset: str,
    enc_folds: int = 3,
    llm_folds: int = 3,
) -> dict[str, Any]:
    """Merge OOF encoder + LLM folds for any of the four public benchmarks."""
    import numpy as np

    from src.q2.datasets import load_q2_dataset
    from src.q2.evaluation import compute_calibration_metrics, compute_exact_metrics

    runs_vol.reload()
    bundle = load_q2_dataset(dataset, data_dir="/root/data/vigoemotions", docs_dir="/root/docs")
    n_train, n_labels = bundle.train.targets.shape
    base = Path("/runs") / suite_name

    def _assemble(subdir: str, k_folds: int):
        oof_raw = np.zeros((n_train, n_labels), dtype=np.float32)
        oof_cal = np.zeros((n_train, n_labels), dtype=np.float32)
        covered = np.zeros((n_train,), dtype=bool)
        vr, vc, tr, tc = [], [], [], []
        for f in range(k_folds):
            fdir = base / subdir / f"fold_{f}"
            idx = np.load(fdir / "oof_indices.npy")
            if covered[idx].any():
                raise RuntimeError(f"Overlapping OOF indices in {subdir} fold {f}")
            covered[idx] = True
            oof_raw[idx] = np.load(fdir / "oof_probs_raw.npy")
            oof_cal[idx] = np.load(fdir / "oof_probs_cal.npy")
            vr.append(np.load(fdir / "val_probs_raw.npy"))
            vc.append(np.load(fdir / "val_probs_cal.npy"))
            tr.append(np.load(fdir / "test_probs_raw.npy"))
            tc.append(np.load(fdir / "test_probs_cal.npy"))
        if not covered.all():
            raise RuntimeError(f"Incomplete OOF coverage in {subdir}: {covered.sum()}/{n_train}")
        return (
            oof_raw,
            oof_cal,
            np.mean(vr, axis=0).astype(np.float32),
            np.mean(vc, axis=0).astype(np.float32),
            np.mean(tr, axis=0).astype(np.float32),
            np.mean(tc, axis=0).astype(np.float32),
        )

    e_raw, e_cal, e_vr, e_vc, e_tr, e_tc = _assemble("oof_encoder", enc_folds)
    l_raw, l_cal, l_vr, l_vc, l_tr, l_tc = _assemble("oof_llm", llm_folds)

    uncal_oof = (0.5 * e_raw + 0.5 * l_raw).astype(np.float32)
    cal_oof = (0.5 * e_cal + 0.5 * l_cal).astype(np.float32)

    out_dir = base / "oof_teachers"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "enc_oof_cal.npy", e_cal)
    np.save(out_dir / "llm_oof_cal.npy", l_cal)
    np.save(out_dir / "uncal_hetero_oof.npy", uncal_oof)
    np.save(out_dir / "cal_hetero_oof.npy", cal_oof)

    val_targets = np.load(base / "oof_encoder" / "fold_0" / "val_targets.npy")
    test_targets = np.load(base / "oof_encoder" / "fold_0" / "test_targets.npy")
    for name, vp, tp in (
        ("teacher_encoder_s0", e_vc, e_tc),
        ("teacher_llm_s0", l_vc, l_tc),
        ("teacher_uncal_hetero_s0", 0.5 * e_vr + 0.5 * l_vr, 0.5 * e_tr + 0.5 * l_tr),
        ("teacher_cal_hetero_s0", 0.5 * e_vc + 0.5 * l_vc, 0.5 * e_tc + 0.5 * l_tc),
    ):
        tdir = base / "teacher_ensembles" / name
        tdir.mkdir(parents=True, exist_ok=True)
        np.save(tdir / "val_probs.npy", vp.astype(np.float32))
        np.save(tdir / "test_probs.npy", tp.astype(np.float32))
        np.save(tdir / "val_targets.npy", val_targets)
        np.save(tdir / "test_targets.npy", test_targets)

    summary = {}
    for label, arr in (("enc_cal", e_cal), ("llm_cal", l_cal), ("uncal_hetero", uncal_oof), ("cal_hetero", cal_oof)):
        em, _, _ = compute_exact_metrics(bundle.train.targets, arr, 0.5)
        cm = compute_calibration_metrics(bundle.train.targets, arr)
        summary[label] = {"oof_macro_ap": round(float(em["macro_ap"]), 5), "oof_nll": round(float(cm["nll_soft_bce"]), 5)}
    (out_dir / "oof_merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    runs_vol.commit()
    print(f"[{dataset}] Merged OOF Summary:", json.dumps(summary, indent=2))
    return summary


@app.function(
    gpu="A100",
    max_containers=6,
    volumes={"/runs": runs_vol, "/root/.cache/huggingface": hf_cache_vol},
    secrets=[_hf_secret],
    timeout=60 * 60,
)
def run_ched_student_generic(
    suite_name: str,
    dataset: str,
    run_name: str,
    student_model_name: str,
    text_policy: str,
    soft_filename: str | None,
    seed: int,
    alpha: float = 0.55,
    use_pragmo2d: bool = False,
    learning_rate: float = 5e-5,
    revision: str | None = None,
    overwrite: bool = False,
    epochs: int = 12,
    patience: int = 3,
) -> dict[str, Any]:
    """Train one compact student seed (either hard-label baseline alpha=0 or CHeD-Emo distilled)."""
    runs_vol.reload()
    hf_cache_vol.reload()
    out_dir = Path("/runs") / suite_name / "students" / run_name
    metrics_file = out_dir / "metrics.json"
    if not overwrite and metrics_file.is_file() and (out_dir / "test_probs.npy").is_file():
        print(f"[SKIP] {dataset}/{run_name}")
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    # For hard-label baseline (soft_filename is None), pass cal_hetero_oof.npy with alpha=0.0 so
    # student code path, scheduler, early-stopping metric, and evaluator match 100% identically!
    soft_path = Path("/runs") / suite_name / "oof_teachers" / (soft_filename or "cal_hetero_oof.npy")
    eff_alpha = 0.0 if soft_filename is None else alpha

    cmd = [
        sys.executable,
        "/root/scripts/q2_train_ched_student.py",
        "--dataset", dataset,
        "--data-dir", "/root/data/vigoemotions",
        "--docs-dir", "/root/docs",
        "--text-policy", text_policy,
        "--model-name", student_model_name,
        "--soft-targets-path", str(soft_path),
        "--alpha", str(eff_alpha),
        "--distill-temperature", "1.5",
        "--batch-size", "32",
        "--eval-batch-size", "64",
        "--learning-rate", str(learning_rate),
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--fp16",
        "--seed", str(seed),
        "--output-dir", str(out_dir),
    ]
    if revision:
        cmd.extend(["--revision", revision])
    if use_pragmo2d:
        cmd.extend(["--symbol-cache-dir", f"/runs/_shared_symbol_cache/{dataset}"])

    print(f"[RUN] {dataset}/{run_name}")
    subprocess.run(cmd, check=True)
    hf_cache_vol.commit()
    runs_vol.commit()
    return json.loads(metrics_file.read_text(encoding="utf-8"))


@app.function(
    image=llm_image,
    gpu="A100-80GB",
    volumes={"/runs": runs_vol, "/root/.cache/huggingface": hf_cache_vol},
    secrets=[_hf_secret],
    timeout=60 * 20,
)
def run_latency_benchmark() -> dict[str, Any]:
    """Measure exact A100 latency, throughput, params, and VRAM Pareto table."""
    runs_vol.reload()
    hf_cache_vol.reload()
    out_path = Path("/runs/benchmarks/latency_pareto.json")
    subprocess.run(
        [sys.executable, "/root/scripts/q2_benchmark_latency.py", "--output-path", str(out_path)],
        check=True,
    )
    hf_cache_vol.commit()
    runs_vol.commit()
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.local_entrypoint()
def run_phase5a_multicorpus(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Phase 5A: UIT-VSMEC (100% human VI) + SemEval-2018 E-c (100% human EN Twitter) + Latency Pareto."""
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    # 1. Warm symbol caches + encoder backbones sequentially, then run A100 Latency/VRAM benchmark
    #    (which also warms Qwen/Qwen2.5-7B-Instruct once onto hf_cache_vol before 6-way LLM fan-out).
    print("[Phase 5A] Preparing symbol caches & warming backbones (zero HF volume races)...")
    prepare_assets.remote("uit_vsmec", "uitnlp/CafeBERT", None, True)
    prepare_assets.remote("semeval2018", "FacebookAI/roberta-large", None, True)
    prepare_assets.remote("semeval2018", "FacebookAI/roberta-base", None, False)
    print("[Phase 5A] Running A100 Latency/VRAM Pareto benchmark & warming Qwen2.5-7B cache...")
    lat_res = run_latency_benchmark.remote()
    print("[Phase 5A] Latency benchmark done! Speedup vs single Qwen:", lat_res.get("speedup_vs_single_qwen"))

    # 2. Launch 3-fold OOF Teachers for BOTH UIT-VSMEC and SemEval-2018 in parallel!
    print("[Phase 5A] Launching 3-fold OOF Teachers (Encoder + Qwen2.5-7B LoRA) for UIT-VSMEC & SemEval-2018...")
    vsmec_enc = [run_oof_encoder_fold_generic.spawn("ched_vsmec", "uit_vsmec", "uitnlp/CafeBERT", "preserve_emoji", 3, f, 2e-5, 16, 12, overwrite) for f in range(3)]
    vsmec_llm = [run_oof_llm_fold_generic.spawn("ched_vsmec", "uit_vsmec", "Qwen/Qwen2.5-7B-Instruct", 3, f, 5, overwrite) for f in range(3)]

    semeval_enc = [run_oof_encoder_fold_generic.spawn("ched_semeval2018", "semeval2018", "FacebookAI/roberta-large", "raw", 3, f, 2e-5, 16, 12, overwrite) for f in range(3)]
    semeval_llm = [run_oof_llm_fold_generic.spawn("ched_semeval2018", "semeval2018", "Qwen/Qwen2.5-7B-Instruct", 3, f, 5, overwrite) for f in range(3)]

    for c in (*vsmec_enc, *vsmec_llm, *semeval_enc, *semeval_llm):
        c.get()

    print("[Phase 5A] Merging OOF teachers for UIT-VSMEC and SemEval-2018...")
    merge_oof_teachers_generic.remote("ched_vsmec", "uit_vsmec", 3, 3)
    merge_oof_teachers_generic.remote("ched_semeval2018", "semeval2018", 3, 3)

    # 3. Train matched Baseline vs Uncalibrated Hetero vs CHeD-Emo vs CHeD-Emo+PRAGMO2d students (3 seeds each)!
    student_work = []
    specs = [
        ("baseline_hard", None, False),
        ("ched_uncal_hetero", "uncal_hetero_oof.npy", False),
        ("ched_cal_hetero", "cal_hetero_oof.npy", False),
        ("ched_cal_hetero_pragmo2d", "cal_hetero_oof.npy", True),
    ]
    for prefix, soft_file, use_p2d in specs:
        for seed in seed_list:
            student_work.append((
                "ched_vsmec", "uit_vsmec", f"vsmec_{prefix}_s{seed}",
                "uitnlp/visobert", "preserve_emoji", soft_file, seed, 0.55, use_p2d, 5e-5,
                "196a62afad9cbe4f52a54aabad828b13f0eec59a", overwrite,
            ))
            student_work.append((
                "ched_semeval2018", "semeval2018", f"semeval_{prefix}_s{seed}",
                "FacebookAI/roberta-base", "raw", soft_file, seed, 0.55, use_p2d, 3e-5,
                None, overwrite,
            ))

    print(f"[Phase 5A] Launching {len(student_work)} compact student runs across UIT-VSMEC & SemEval-2018...")
    list(run_ched_student_generic.starmap(student_work))
    print("[Phase 5A] COMPLETE! Latency speedup vs single Qwen:", lat_res.get("speedup_vs_single_qwen"))


@app.local_entrypoint()
def run_phase5b_goemotions(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Phase 5B: GoEmotions 28-class English (43.4K train) for 4th benchmark + True Human Soft-Label Alignment."""
    suite = "ched_goemotions"
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    # 1. Build GoEmotions CLIP+Twemoji visual-lexical symbol cache once (backbones already cached on HF vol).
    print("[Phase 5B] Preparing GoEmotions symbol cache & verifying RoBERTa-base/large...")
    prepare_assets.remote("goemotions", "FacebookAI/roberta-base", None, True)
    prepare_assets.remote("goemotions", "FacebookAI/roberta-large", None, False)

    # 2. Launch 3-fold OOF RoBERTa-large (355M) + 3-fold OOF Qwen2.5-7B LoRA in parallel!
    print("[Phase 5B] Launching 3-fold OOF RoBERTa-large + 3-fold OOF Qwen2.5-7B LoRA on GoEmotions...")
    enc_calls = [
        run_oof_encoder_fold_generic.spawn(
            suite, "goemotions", "FacebookAI/roberta-large", "raw", 3, f, 2e-5, 32, 6, overwrite
        )
        for f in range(3)
    ]
    llm_calls = [
        run_oof_llm_fold_generic.spawn(
            suite, "goemotions", "Qwen/Qwen2.5-7B-Instruct", 3, f, 3, overwrite
        )
        for f in range(3)
    ]
    for c in (*enc_calls, *llm_calls):
        c.get()

    print("[Phase 5B] Merging GoEmotions OOF teachers...")
    oof_summary = merge_oof_teachers_generic.remote(suite, "goemotions", 3, 3)
    print("[Phase 5B] Merged GoEmotions OOF summary:", json.dumps(oof_summary, indent=2))

    # 3. Train 12 compact 125M RoBERTa-base student runs (4 configs x 3 seeds).
    specs = [
        ("baseline_hard", None, False),
        ("ched_uncal_hetero", "uncal_hetero_oof.npy", False),
        ("ched_cal_hetero", "cal_hetero_oof.npy", False),
        ("ched_cal_hetero_pragmo2d", "cal_hetero_oof.npy", True),
    ]
    student_work = [
        (
            suite,
            "goemotions",
            f"goemo_{prefix}_s{seed}",
            "FacebookAI/roberta-base",
            "raw",
            soft_file,
            seed,
            0.55,
            use_p2d,
            3e-5,
            None,
            overwrite,
            8,
            2,
        )
        for prefix, soft_file, use_p2d in specs
        for seed in seed_list
    ]
    print(f"[Phase 5B] Launching {len(student_work)} compact 125M RoBERTa-base student runs on GoEmotions...")
    list(run_ched_student_generic.starmap(student_work))
    print("[Phase 5B] GoEmotions COMPLETE!")


@app.local_entrypoint()
def run_phase5b_goemotions_pa_opt(
    seeds: str = "42,1,7",
    overwrite: bool = False,
) -> None:
    """Single-wave (6 parallel A100s) GoEmotions students using Prior-Aligned Convex OOF soft targets."""
    suite = "ched_goemotions"
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    specs = [
        ("ched_pa_opt", "cal_hetero_pa_opt_oof.npy", False),
        ("ched_pa_opt_pragmo2d", "cal_hetero_pa_opt_oof.npy", True),
    ]
    student_work = [
        (
            suite,
            "goemotions",
            f"goemo_{prefix}_s{seed}",
            "FacebookAI/roberta-base",
            "raw",
            soft_file,
            seed,
            0.55,
            use_p2d,
            3e-5,
            None,
            overwrite,
            8,
            2,
        )
        for prefix, soft_file, use_p2d in specs
        for seed in seed_list
    ]
    print(f"[Phase 5B PA-Opt] Launching {len(student_work)} parallel 125-128M student runs on GoEmotions...")
    list(run_ched_student_generic.starmap(student_work))
    print("[Phase 5B PA-Opt] COMPLETE!")


@app.local_entrypoint()
def run_vigo_sensitivity_sweep(
    seed: int = 42,
    overwrite: bool = False,
) -> None:
    """Single-seed hyperparameter sensitivity sweep on canonical ViGoEmotions (alpha and T_d)."""
    suite = "ched_vigo_sens"
    print("[Sensitivity] Warming ViSoBERT weights once on this profile...")
    prepare_assets.remote(
        dataset="vigoemotions",
        model_name="uitnlp/visobert",
        revision="196a62afad9cbe4f52a54aabad828b13f0eec59a",
        build_symbol_cache=False,
    )
    grid = [
        ("sens_a000_t15", 0.00, 1.5),
        ("sens_a025_t15", 0.25, 1.5),
        ("sens_a055_t15", 0.55, 1.5),
        ("sens_a075_t15", 0.75, 1.5),
        ("sens_a100_t15", 1.00, 1.5),
        ("sens_a055_t10", 0.55, 1.0),
        ("sens_a055_t20", 0.55, 2.0),
        ("sens_a055_t30", 0.55, 3.0),
    ]
    work = [
        (suite, f"{name}_s{seed}", "cal_hetero_oof.npy", seed, False, alpha, temp, overwrite)
        for name, alpha, temp in grid
    ]
    print(f"[Sensitivity] Launching {len(work)} ViSoBERT 97.6M sensitivity runs on ViGoEmotions...")
    results = list(run_ched_student_job.starmap(work))
    print(f"[Sensitivity] COMPLETE! ({len(results)}/{len(work)} runs finished)")
