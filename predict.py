import argparse
import os
from urllib.request import urlopen
from pathlib import Path

import joblib


MODEL_PATH = Path(__file__).resolve().parent / "models" / "tfidf_logistic.joblib"
MODEL_URL = os.getenv("MODEL_URL", "https://github.com/giacatdat2k5/VietVerify-ml/releases/download/v0.1.0/tfidf_logistic.joblib")


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(MODEL_URL, timeout=60) as response:
            MODEL_PATH.write_bytes(response.read())
    except Exception as error:
        raise FileNotFoundError(f"Không thể tải model từ MODEL_URL: {MODEL_URL}") from error


def predict(text: str) -> dict:
    ensure_model()
    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    scores = {label: round(float(score), 6) for label, score in zip(classes, probabilities)}
    label = max(scores, key=scores.get)
    return {"label": label, "probabilities": scores, "model": "tfidf_logistic"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    print(predict(args.text))
