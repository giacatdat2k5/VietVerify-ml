import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/test.csv")
    args = parser.parse_args()
    frame = pd.read_csv(ROOT / args.data).dropna(subset=["text", "label"])
    model = joblib.load(ROOT / "models" / "tfidf_logistic.joblib")
    predictions = model.predict(frame["text"].astype(str))
    print(classification_report(frame["label"], predictions, zero_division=0))
    print(confusion_matrix(frame["label"], predictions))


if __name__ == "__main__":
    main()
