import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
load_dotenv(ROOT / '.env')


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"text", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {', '.join(sorted(missing))}")
    frame = frame[["text", "label"]].dropna()
    frame["text"] = frame["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame = frame[frame["text"].str.len() >= 20]
    frame = frame[frame["label"].isin(["real", "fake"])]
    if frame["label"].nunique() < 2:
        raise ValueError("Dataset phải có ít nhất 2 nhãn khác nhau.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset_merged.csv")
    parser.add_argument("--sync-url", default=os.getenv("VIETVERIFY_BACKEND_URL"), help="Backend URL")
    parser.add_argument("--sync-key", default=os.getenv("ML_DATASET_API_KEY"), help="ML dataset key")
    args = parser.parse_args()
    if args.sync_url and args.sync_key:
        import subprocess
        subprocess.run([sys.executable, "sync_dataset.py", "--url", args.sync_url, "--key", args.sync_key or ""], cwd=ROOT, check=True)
    data = load_dataset(ROOT / args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=sorted(data["label"].unique())))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "tfidf_logistic.joblib")
    metadata = {"labels": sorted(data["label"].unique()), "excluded_labels": ["need_verification"], "train_rows": len(x_train), "test_rows": len(x_test), "data": args.data}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu model vào {MODEL_DIR / 'tfidf_logistic.joblib'}")


if __name__ == "__main__":
    main()
