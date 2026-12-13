"""Tải và chuẩn hóa ViWikiFC về format VietVerify."""

import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "viwikifc_normalized.csv"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    dataset = load_dataset("High-Will/ViWikiFC")
    mapping = {
        "Supports": "real",
        "Refutes": "fake",
        "Not_Enough_Information": "need_verification",
    }
    rows = []
    for split, items in dataset.items():
        for item in items:
            claim = " ".join(str(item.get("claim") or "").split())
            if len(claim) < 20:
                continue
            rows.append({
                "title": str(item.get("title") or ""),
                "text": claim,
                "label": mapping.get(item.get("gold_label"), "need_verification"),
                "evidence_text": " ".join(str(item.get("evidence") or "").split()),
                "source_url": str(item.get("link") or ""),
                "source_domain": "vi.wikipedia.org",
                "date_publish": "",
                "dataset_source": "ViWikiFC",
                "split_source": split,
            })
    frame = pd.DataFrame(rows).drop_duplicates(subset=["text", "label"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Đã ghi {len(frame)} dòng vào {OUT}")
    print(frame["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
