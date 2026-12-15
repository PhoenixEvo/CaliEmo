"""CPU-only Step 3 coverage audit comparing AMI 2027 Emoji2Vec vs Zero-OOV PRAGMO-EMO."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.data_audit import load_split
from src.q2.emoji_cache import audit_symbol_coverage


def main() -> None:
    data_dir = REPO_ROOT / "data" / "vigoemotions"
    docs_dir = REPO_ROOT / "docs"
    report = {}
    for split_name, fname in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        split = load_split(data_dir / fname, split_name)
        report[split_name] = audit_symbol_coverage(
            split.frame["text"].astype(str).tolist(),
            docs_dir=docs_dir,
            include_emoticons=True,
        )

    out_dir = REPO_ROOT / "outputs" / "q2_step3_emoji_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "coverage_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Step 3 Zero-OOV coverage audit to {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
