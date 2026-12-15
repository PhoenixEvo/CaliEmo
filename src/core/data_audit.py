"""Canonical ViGoEmotions CSV loader and integrity checks."""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NUM_LABELS = 28
LABEL_NAMES = [
    "amusement", "excitement", "joy", "love", "desire", "optimism",
    "caring", "pride", "admiration", "gratitude", "relief", "approval",
    "realization", "surprise", "curiosity", "confusion", "fear",
    "nervousness", "remorse", "embarrassment", "disappointment", "sadness",
    "grief", "disgust", "anger", "annoyance", "disapproval", "neutral",
]
EXPECTED = {
    "train": {"rows": 16531, "positive_label_assignments": 31545},
    "validation": {"rows": 2066, "positive_label_assignments": 3958},
    "test": {"rows": 2067, "positive_label_assignments": 3942},
}
FILE_BY_SPLIT = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}


@dataclass(frozen=True)
class AuditedSplit:
    name: str
    path: Path
    frame: pd.DataFrame
    label_ids: tuple[tuple[int, ...], ...]
    targets: np.ndarray
    sha256: str
    id_order_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _id_order_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def parse_label_cell(cell: object, *, row_index: int, split: str) -> tuple[int, ...]:
    """Parse one stringified label list using ast.literal_eval."""
    try:
        parsed = ast.literal_eval(str(cell))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{split} row {row_index}: invalid label literal {cell!r}") from exc
    if not isinstance(parsed, (list, tuple)):
        raise TypeError(f"{split} row {row_index}: labels must be a list or tuple")
    values: list[int] = []
    for value in parsed:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{split} row {row_index}: label {value!r} is not an integer")
        if not 0 <= value < NUM_LABELS:
            raise ValueError(f"{split} row {row_index}: label {value} is outside [0, 27]")
        values.append(value)
    return tuple(values)


def labels_to_targets(labels: tuple[tuple[int, ...], ...]) -> np.ndarray:
    targets = np.zeros((len(labels), NUM_LABELS), dtype=np.int8)
    for row_index, row_labels in enumerate(labels):
        for label_id in row_labels:
            targets[row_index, label_id] = 1
    return targets


def load_split(path: str | Path, split: str) -> AuditedSplit:
    path = Path(path)
    frame = pd.read_csv(
        path,
        dtype={"id": str, "text": str, "labels": str},
        keep_default_na=False,
    )
    required = ["id", "text", "labels"]
    if frame.columns.tolist() != required:
        raise ValueError(f"{path}: expected columns {required}, got {frame.columns.tolist()}")
    label_ids = tuple(
        parse_label_cell(cell, row_index=i, split=split)
        for i, cell in enumerate(frame["labels"].tolist())
    )
    targets = labels_to_targets(label_ids)
    return AuditedSplit(
        name=split,
        path=path,
        frame=frame,
        label_ids=label_ids,
        targets=targets,
        sha256=_sha256(path),
        id_order_sha256=_id_order_hash(frame["id"].astype(str).tolist()),
    )


__all__ = [
    "AuditedSplit",
    "EXPECTED",
    "FILE_BY_SPLIT",
    "LABEL_NAMES",
    "NUM_LABELS",
    "labels_to_targets",
    "load_split",
    "parse_label_cell",
]
