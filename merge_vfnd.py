"""Chuẩn hóa VFND và gộp vào dataset của VietVerify.

Đầu ra chuẩn:
  data/dataset_merged.csv

Các cột gồm text, label và metadata để truy vết nguồn dữ liệu.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
VFND_ROOT = ROOT / "data" / "VFND-VFND-vietnamese-fake-news-datasets-a52319a"
OUTPUT = ROOT / "data" / "dataset_merged.csv"


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split()).strip()


def read_vfnd() -> pd.DataFrame:
    rows = []
    base = VFND_ROOT / "Fake_Real_Dataset"
    for source_label, label in (("Fake", "fake"), ("Real", "real")):
        for path in (base / source_label / "Article_Contents").glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            text = clean_text(data.get("text") or data.get("description"))
            title = clean_text(data.get("title") or data.get("title_page") or data.get("title_rss"))
            language = clean_text(data.get("language"))
            if len(text) < 20 or (language and language.lower() not in {"vi", "vietnamese"}):
                continue
            rows.append({
                "title": title,
                "text": text,
                "label": label,
                "source_url": clean_text(data.get("url")),
                "source_domain": clean_text(data.get("source_domain")),
                "date_publish": clean_text(data.get("date_publish")),
                "dataset_source": "VFND",
            })
    return pd.DataFrame(rows)


def read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "text" not in frame.columns and "content" in frame.columns:
        frame = frame.rename(columns={"content": "text"})
    if "text" not in frame.columns or "label" not in frame.columns:
        raise ValueError(f"Dataset không có đủ cột text/label: {path}")
    for column in ["title", "evidence_text", "source_url", "source_domain", "date_publish", "dataset_source", "split_source"]:
        if column not in frame.columns:
            frame[column] = ""
    frame["dataset_source"] = frame["dataset_source"].replace("", "admin")
    frame["label"] = frame["label"].map({0: "real", 1: "fake", "0": "real", "1": "fake"}).fillna(frame["label"])
    return frame[["title", "text", "label", "evidence_text", "source_url", "source_domain", "date_publish", "dataset_source", "split_source"]]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing", default="data/dataset.csv")
    parser.add_argument("--output", default="data/dataset_merged.csv")
    args = parser.parse_args()

    existing_path = ROOT / args.existing
    if existing_path.exists():
        existing = read_existing(existing_path)
    else:
        legacy_paths = [ROOT / "data" / "train_data.csv", ROOT / "data" / "val_data.csv"]
        legacy_frames = [read_existing(path) for path in legacy_paths if path.exists()]
        existing = pd.concat(legacy_frames, ignore_index=True) if legacy_frames else pd.DataFrame()
    vfnd = read_vfnd()
    viwikifc_path = ROOT / "data" / "viwikifc_normalized.csv"
    viwikifc = read_existing(viwikifc_path) if viwikifc_path.exists() else pd.DataFrame()
    merged = pd.concat([existing, vfnd, viwikifc], ignore_index=True)
    merged["text"] = merged["text"].map(clean_text)
    merged["label"] = merged["label"].astype(str).str.strip().str.lower()
    merged = merged[merged["text"].str.len() >= 20]
    merged = merged[merged["label"].isin(["real", "fake", "need_verification"])]
    merged = merged.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"Đã ghi {len(merged)} dòng vào {output}")
    print("Theo nhãn:", merged["label"].value_counts().to_dict())
    print("Theo nguồn:", merged["dataset_source"].value_counts().to_dict())
    print(f"VFND hợp lệ: {len(vfnd)} dòng")


if __name__ == "__main__":
    main()
