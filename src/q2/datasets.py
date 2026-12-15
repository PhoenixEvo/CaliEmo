"""Unified leakage-safe dataset loaders for the four public Q2 benchmarks.

Supported datasets:
1. ``vigoemotions``: Canonical local ViGoEmotions splits (16,531 / 2,066 / 2,067; 28 multi-label).
   Explicitly refuses any path pointing to ``vigoemotions_extended``.
2. ``goemotions``: Public English GoEmotions (simplified 28 multi-label via Hugging Face).
3. ``semeval2018``: Public SemEval-2018 Task 1 E-c English Twitter (11 multi-label via HF).
4. ``uit_vsmec``: Public Vietnamese UIT-VSMEC (7 single-label human-annotated via HF).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.core.data_audit import EXPECTED as VIGO_EXPECTED
from src.core.data_audit import load_split as load_vigo_split
from src.core.preprocessing import ImmutablePreprocessor
from src.q2.taxonomy import (
    GOEMOTIONS_LABELS,
    SEMEVAL2018_LABELS,
    UIT_VSMEC_LABELS,
    VIGO_LABELS,
)


@dataclass(frozen=True)
class Q2SplitData:
    """In-memory split container preserving both raw and preprocessed text."""

    split_name: str
    ids: tuple[str, ...]
    raw_texts: tuple[str, ...]
    model_texts: tuple[str, ...]
    targets: np.ndarray  # shape (N, K), int8 binary multi-hot (or one-hot for single_label)


@dataclass(frozen=True)
class Q2DatasetBundle:
    """Complete train/validation/test bundle for one public Q2 benchmark."""

    name: str
    task_type: str  # "multi_label" or "single_label"
    label_names: tuple[str, ...]
    neutral_label: str | None
    train: Q2SplitData
    validation: Q2SplitData
    test: Q2SplitData
    metadata: dict[str, Any]


def _apply_vigo_emoji_to_text(
    texts: Sequence[str],
    docs_dir: Path,
) -> list[str]:
    """Replicate canonical AMI 2027 emoji-to-text Vietnamese normalization."""
    base_pre = ImmutablePreprocessor.from_docs(docs_dir)
    emojis_path = docs_dir / "emojis.json"
    emoji_map: Mapping[str, str] = {}
    if emojis_path.is_file():
        with emojis_path.open("r", encoding="utf-8") as handle:
            emoji_map = json.load(handle)

    out: list[str] = []
    for raw in texts:
        cleaned = base_pre(raw)
        if emoji_map:
            for sym, desc in emoji_map.items():
                if sym in cleaned:
                    cleaned = cleaned.replace(sym, f" {desc} ")
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
        out.append(cleaned)
    return out


def _apply_vigo_preserve_emoji(
    texts: Sequence[str],
    docs_dir: Path,
) -> list[str]:
    """Preserve raw Unicode emoji after teencode/pattern normalization (EACL 2026 policy)."""
    base_pre = ImmutablePreprocessor.from_docs(docs_dir)
    return [base_pre(raw) for raw in texts]


def load_vigoemotions_bundle(
    data_dir: str | Path,
    docs_dir: str | Path,
    *,
    text_policy: str = "preserve_emoji",
) -> Q2DatasetBundle:
    """Load canonical ViGoEmotions splits (strictly excluding extended splits)."""
    data_path = Path(data_dir).resolve()
    if "extended" in str(data_path).lower():
        raise ValueError(
            "Refusing to load extended ViGoEmotions directory; "
            f"canonical split required, got {data_path}"
        )
    docs_path = Path(docs_dir).resolve()
    if text_policy not in {"preserve_emoji", "emoji_to_text", "raw"}:
        raise ValueError(f"Unsupported text_policy: {text_policy!r}")

    split_files = {
        "train": data_path / "train.csv",
        "validation": data_path / "val.csv",
        "test": data_path / "test.csv",
    }
    loaded: dict[str, Q2SplitData] = {}
    for split_name, csv_path in split_files.items():
        audited = load_vigo_split(csv_path, split_name)
        expected_rows = VIGO_EXPECTED[split_name]["rows"]
        if len(audited.frame) != expected_rows:
            raise ValueError(
                f"Canonical ViGoEmotions {split_name} expects {expected_rows} rows, "
                f"got {len(audited.frame)}"
            )
        raw_texts = tuple(audited.frame["text"].astype(str).tolist())
        if text_policy == "preserve_emoji":
            model_texts = tuple(_apply_vigo_preserve_emoji(raw_texts, docs_path))
        elif text_policy == "emoji_to_text":
            model_texts = tuple(_apply_vigo_emoji_to_text(raw_texts, docs_path))
        else:
            model_texts = raw_texts
        loaded[split_name] = Q2SplitData(
            split_name=split_name,
            ids=tuple(audited.frame["id"].astype(str).tolist()),
            raw_texts=raw_texts,
            model_texts=model_texts,
            targets=audited.targets.astype(np.int8),
        )

    return Q2DatasetBundle(
        name="vigoemotions",
        task_type="multi_label",
        label_names=VIGO_LABELS,
        neutral_label="neutral",
        train=loaded["train"],
        validation=loaded["validation"],
        test=loaded["test"],
        metadata={"text_policy": text_policy, "data_dir": str(data_path)},
    )


def load_goemotions_bundle(
    *,
    align_to_vigo_order: bool = False,
) -> Q2DatasetBundle:
    """Load English GoEmotions (simplified 28 multi-label) from Hugging Face."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    target_labels = VIGO_LABELS if align_to_vigo_order else GOEMOTIONS_LABELS
    go_to_target = [target_labels.index(name) for name in GOEMOTIONS_LABELS]
    num_labels = len(target_labels)

    loaded: dict[str, Q2SplitData] = {}
    for split_name in ("train", "validation", "test"):
        part = ds[split_name]
        raw_texts = tuple(str(t) for t in part["text"])
        ids = tuple(str(i) for i in part["id"])
        targets = np.zeros((len(part), num_labels), dtype=np.int8)
        for row_idx, label_list in enumerate(part["labels"]):
            for orig_id in label_list:
                targets[row_idx, go_to_target[int(orig_id)]] = 1
        loaded[split_name] = Q2SplitData(
            split_name=split_name,
            ids=ids,
            raw_texts=raw_texts,
            model_texts=raw_texts,
            targets=targets,
        )

    return Q2DatasetBundle(
        name="goemotions",
        task_type="multi_label",
        label_names=target_labels,
        neutral_label="neutral",
        train=loaded["train"],
        validation=loaded["validation"],
        test=loaded["test"],
        metadata={"align_to_vigo_order": align_to_vigo_order},
    )


def load_semeval2018_bundle() -> Q2DatasetBundle:
    """Load SemEval-2018 Task 1 E-c (English Twitter, 11 multi-label emotions) via Parquet."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    loaded: dict[str, Q2SplitData] = {}
    for split_name in ("train", "validation", "test"):
        parquet_path = hf_hub_download(
            repo_id="SemEvalWorkshop/sem_eval_2018_task_1",
            filename=f"subtask5.english/{split_name}/0000.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        part = pd.read_parquet(parquet_path)
        raw_texts = tuple(str(t) for t in part["Tweet"].tolist())
        ids = tuple(str(i) for i in part["ID"].tolist())
        targets = np.zeros((len(part), len(SEMEVAL2018_LABELS)), dtype=np.int8)
        for col_idx, label_name in enumerate(SEMEVAL2018_LABELS):
            targets[:, col_idx] = np.asarray([int(bool(v)) for v in part[label_name].tolist()], dtype=np.int8)
        loaded[split_name] = Q2SplitData(
            split_name=split_name,
            ids=ids,
            raw_texts=raw_texts,
            model_texts=raw_texts,
            targets=targets,
        )

    return Q2DatasetBundle(
        name="semeval2018",
        task_type="multi_label",
        label_names=SEMEVAL2018_LABELS,
        neutral_label=None,
        train=loaded["train"],
        validation=loaded["validation"],
        test=loaded["test"],
        metadata={"source": "SemEvalWorkshop/sem_eval_2018_task_1@refs/convert/parquet/subtask5.english"},
    )


def load_uit_vsmec_bundle(
    docs_dir: str | Path | None = None,
    *,
    text_policy: str = "preserve_emoji",
) -> Q2DatasetBundle:
    """Load Vietnamese UIT-VSMEC (7 single-label human-annotated Facebook comments)."""
    from datasets import load_dataset

    ds = None
    last_exc: Exception | None = None
    for repo_id in ("tridm/UIT-VSMEC", "SEACrowd/uit_vsmec"):
        try:
            ds = load_dataset(repo_id)
            break
        except Exception as exc:  # pragma: no cover - network dependent
            last_exc = exc
    if ds is None:
        raise RuntimeError(f"Failed to load UIT-VSMEC: {last_exc}")

    label_to_idx = {name: i for i, name in enumerate(UIT_VSMEC_LABELS)}
    docs_path = Path(docs_dir).resolve() if docs_dir is not None else None

    loaded: dict[str, Q2SplitData] = {}
    split_aliases = {"train": ("train",), "validation": ("validation", "valid", "dev"), "test": ("test",)}
    for canonical_split, candidates in split_aliases.items():
        part = None
        for key in candidates:
            if key in ds:
                part = ds[key]
                break
        if part is None:
            raise KeyError(f"Missing {canonical_split} split in UIT-VSMEC dataset")

        text_col = "Sentence" if "Sentence" in part.column_names else "text"
        label_col = "Emotion" if "Emotion" in part.column_names else "label"
        raw_texts = tuple(str(t) for t in part[text_col])
        ids = tuple(f"vsmec_{canonical_split}_{i}" for i in range(len(raw_texts)))

        if docs_path is not None and text_policy == "preserve_emoji":
            model_texts = tuple(_apply_vigo_preserve_emoji(raw_texts, docs_path))
        elif docs_path is not None and text_policy == "emoji_to_text":
            model_texts = tuple(_apply_vigo_emoji_to_text(raw_texts, docs_path))
        else:
            model_texts = raw_texts

        targets = np.zeros((len(raw_texts), len(UIT_VSMEC_LABELS)), dtype=np.int8)
        label_feature = part.features.get(label_col)
        for row_idx, val in enumerate(part[label_col]):
            if isinstance(val, int) and hasattr(label_feature, "int2str"):
                name = str(label_feature.int2str(val)).strip().lower()
            else:
                name = str(val).strip().lower()
            if name not in label_to_idx:
                raise KeyError(f"Unexpected UIT-VSMEC label {name!r}")
            targets[row_idx, label_to_idx[name]] = 1

        loaded[canonical_split] = Q2SplitData(
            split_name=canonical_split,
            ids=ids,
            raw_texts=raw_texts,
            model_texts=model_texts,
            targets=targets,
        )

    return Q2DatasetBundle(
        name="uit_vsmec",
        task_type="single_label",
        label_names=UIT_VSMEC_LABELS,
        neutral_label="other",
        train=loaded["train"],
        validation=loaded["validation"],
        test=loaded["test"],
        metadata={"text_policy": text_policy},
    )


def load_q2_dataset(
    dataset_name: str,
    *,
    data_dir: str | Path = "data/vigoemotions",
    docs_dir: str | Path = "docs",
    text_policy: str = "preserve_emoji",
    align_goemotions_to_vigo: bool = False,
) -> Q2DatasetBundle:
    """Unified factory for all four public Q2 datasets."""
    key = dataset_name.strip().lower()
    if key == "vigoemotions":
        return load_vigoemotions_bundle(data_dir, docs_dir, text_policy=text_policy)
    if key == "goemotions":
        return load_goemotions_bundle(align_to_vigo_order=align_goemotions_to_vigo)
    if key == "semeval2018":
        return load_semeval2018_bundle()
    if key == "uit_vsmec":
        return load_uit_vsmec_bundle(docs_dir=docs_dir, text_policy=text_policy)
    raise ValueError(
        f"Unknown Q2 dataset {dataset_name!r}; expected one of "
        "{'vigoemotions', 'goemotions', 'semeval2018', 'uit_vsmec'}"
    )


class Q2TextDataset(Dataset):
    """PyTorch Dataset wrapping a Q2SplitData with on-the-fly or cached tokenization."""

    def __init__(
        self,
        split: Q2SplitData,
        tokenizer: Any,
        *,
        max_length: int = 160,
    ) -> None:
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.split.model_texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        encoded = self.tokenizer(
            self.split.model_texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "targets": torch.tensor(self.split.targets[idx], dtype=torch.float32),
            "raw_text": self.split.raw_texts[idx],
            "sample_id": self.split.ids[idx],
        }
