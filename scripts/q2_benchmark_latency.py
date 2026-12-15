"""Hardware latency, throughput, parameter count, and peak VRAM benchmark for Q1/Q2 Pareto table."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.q2_train_ched_student import CHeDStudentModel
from scripts.q2_train_llm_lora import LoRAMultiLabelLLM


@torch.no_grad()
def _measure_model(
    name: str,
    model: nn.Module,
    *,
    device: torch.device,
    seq_len: int = 160,
    batch_sizes: tuple[int, ...] = (1, 32),
    use_symbols: bool = False,
    symbol_dim: int = 1024,
    dtype: torch.dtype = torch.float16,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, Any]:
    model = model.to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    results: dict[str, Any] = {
        "model": name,
        "params_millions": round(total_params / 1e6, 2),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "batches": {},
    }

    for bs in batch_sizes:
        input_ids = torch.randint(10, 1000, (bs, seq_len), device=device)
        attention_mask = torch.ones((bs, seq_len), dtype=torch.long, device=device)
        extra: dict[str, Any] = {}
        if use_symbols:
            extra["symbol_embs"] = torch.randn((bs, 8, symbol_dim), device=device)
            extra["symbol_mask"] = torch.ones((bs, 8), device=device)
            extra["symbol_presence"] = torch.ones((bs,), device=device)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        for _ in range(warmup):
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                _ = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                _ = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        ms_per_batch = 1000.0 * elapsed / iters
        ms_per_sample = ms_per_batch / bs
        throughput = (bs * iters) / elapsed
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
        results["batches"][f"bs_{bs}"] = {
            "ms_per_batch": round(ms_per_batch, 3),
            "ms_per_sample": round(ms_per_sample, 3),
            "samples_per_sec": round(throughput, 1),
            "peak_vram_mb": round(peak_mb, 1),
        }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main() -> None:
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    parser = argparse.ArgumentParser(description="Measure latency, throughput, and VRAM Pareto table.")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records: list[dict[str, Any]] = []

    # 1. ViSoBERT 97M (CHeD-Emo Student)
    m_viso = CHeDStudentModel("uitnlp/visobert", 28, revision="196a62afad9cbe4f52a54aabad828b13f0eec59a")
    records.append(_measure_model("ViSoBERT-97M (CHeD-Emo)", m_viso, device=device, dtype=torch.float16))

    # 2. ViSoBERT + PRAGMO-2d 99M
    m_pragmo = CHeDStudentModel(
        "uitnlp/visobert", 28, revision="196a62afad9cbe4f52a54aabad828b13f0eec59a", symbol_dim=1024
    )
    records.append(
        _measure_model(
            "ViSoBERT-99M (CHeD-Emo + PRAGMO-2d)",
            m_pragmo,
            device=device,
            use_symbols=True,
            symbol_dim=1024,
            dtype=torch.float16,
        )
    )

    # 3. CafeBERT 560M Teacher
    m_cafe = CHeDStudentModel("uitnlp/CafeBERT", 28)
    records.append(_measure_model("CafeBERT-560M (Teacher)", m_cafe, device=device, dtype=torch.float16))

    # 4. Qwen2.5-7B-Instruct LoRA Teacher (bf16)
    base_qwen = AutoModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.bfloat16)
    m_qwen = LoRAMultiLabelLLM(base_qwen, int(base_qwen.config.hidden_size), 28, pooling="mean")
    records.append(
        _measure_model(
            "Qwen2.5-7B-Instruct LoRA (Teacher)",
            m_qwen,
            device=device,
            dtype=torch.bfloat16,
            warmup=5,
            iters=20,
        )
    )

    # Compute combined Heterogeneous Teacher (CafeBERT 5-fold + Qwen2.5-7B 3-fold sequential serving cost)
    cafe_bs1 = records[2]["batches"]["bs_1"]["ms_per_sample"]
    qwen_bs1 = records[3]["batches"]["bs_1"]["ms_per_sample"]
    viso_bs1 = records[0]["batches"]["bs_1"]["ms_per_sample"]
    cafe_bs32 = records[2]["batches"]["bs_32"]["ms_per_sample"]
    qwen_bs32 = records[3]["batches"]["bs_32"]["ms_per_sample"]
    viso_bs32 = records[0]["batches"]["bs_32"]["ms_per_sample"]

    summary = {
        "models": records,
        "speedup_vs_single_qwen": {
            "bs_1": round(qwen_bs1 / max(viso_bs1, 1e-6), 2),
            "bs_32": round(qwen_bs32 / max(viso_bs32, 1e-6), 2),
        },
        "speedup_vs_hetero_teacher_pair_1x1": {
            "bs_1": round((cafe_bs1 + qwen_bs1) / max(viso_bs1, 1e-6), 2),
            "bs_32": round((cafe_bs32 + qwen_bs32) / max(viso_bs32, 1e-6), 2),
        },
        "speedup_vs_full_kfold_teacher_5cafe_3qwen": {
            "bs_1": round((5 * cafe_bs1 + 3 * qwen_bs1) / max(viso_bs1, 1e-6), 2),
            "bs_32": round((5 * cafe_bs32 + 3 * qwen_bs32) / max(viso_bs32, 1e-6), 2),
        },
    }

    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
