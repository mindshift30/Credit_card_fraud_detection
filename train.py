"""Train and evaluate the synthetic transaction fraud model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, RAW_COLUMNS, build_features


ROOT = Path(__file__).resolve().parent
MAX_TRAIN_ROWS = 300_000
CHUNK_SIZE = 200_000
RANDOM_STATE = 42


def load_training_sample(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(RANDOM_STATE)
    fraud_parts: list[pd.DataFrame] = []
    nonfraud_parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=lambda name: name in {*RAW_COLUMNS, "is_fraud"},
        chunksize=CHUNK_SIZE,
    ):
        labels = pd.to_numeric(chunk["is_fraud"], errors="raise").astype(int)
        fraud_parts.append(chunk.loc[labels == 1])
        nonfraud = chunk.loc[labels == 0]
        keep = rng.random(len(nonfraud)) < 0.25
        nonfraud_parts.append(nonfraud.loc[keep])

    fraud_rows = pd.concat(fraud_parts, ignore_index=True)
    if len(fraud_rows) >= MAX_TRAIN_ROWS:
        raise ValueError("Fraud rows alone exceed the 300,000-row training sample limit.")
    nonfraud_rows = pd.concat(nonfraud_parts, ignore_index=True)
    nonfraud_limit = MAX_TRAIN_ROWS - len(fraud_rows)
    if len(nonfraud_rows) > nonfraud_limit:
        nonfraud_rows = nonfraud_rows.sample(n=nonfraud_limit, random_state=RANDOM_STATE)

    sample = pd.concat([fraud_rows, nonfraud_rows], ignore_index=True)
    sample = sample.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    labels = sample.pop("is_fraud").astype(int)
    return build_features(sample), labels


def build_pipeline() -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocessing), ("classifier", classifier)])


def evaluate_in_chunks(pipeline: Pipeline, path: Path) -> np.ndarray:
    totals = np.zeros((2, 2), dtype=np.int64)
    for chunk in pd.read_csv(
        path,
        usecols=lambda name: name in {*RAW_COLUMNS, "is_fraud"},
        chunksize=CHUNK_SIZE,
    ):
        truth = pd.to_numeric(chunk.pop("is_fraud"), errors="raise").astype(int)
        predicted = pipeline.predict(build_features(chunk))
        totals += confusion_matrix(truth, predicted, labels=[0, 1])
    return totals


def main() -> None:
    train_path = ROOT / "fraudTrain.csv"
    test_path = ROOT / "fraudTest.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Place fraudTrain.csv and fraudTest.csv beside train.py.")

    features, labels = load_training_sample(train_path)
    print(f"Training on {len(features):,} rows, including {int(labels.sum()):,} fraud rows.")
    pipeline = build_pipeline()
    pipeline.fit(features, labels)

    matrix = evaluate_in_chunks(pipeline, test_path)
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print("Fraud class metrics on fraudTest.csv")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(matrix)

    output_path = ROOT / "fraud_pipeline.pkl"
    joblib.dump(pipeline, output_path)
    print(f"Saved model to {output_path.name}")


if __name__ == "__main__":
    main()