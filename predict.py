import argparse
from pathlib import Path

import joblib


MODEL_PATH = Path(__file__).resolve().parent / "models" / "tfidf_logistic.joblib"


def predict(text: str) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Chưa có model. Hãy chạy train.py trước.")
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
