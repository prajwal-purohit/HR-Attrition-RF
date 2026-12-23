"""Reproduce the supplied notebook's holdout split with the saved model."""
from functools import lru_cache

import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split

from src.model import ROOT, FEATURES, load_bundle


@lru_cache(maxsize=1)
def read_dataset():
    return pd.read_csv(ROOT / "data" / "HR.csv")


@lru_cache(maxsize=1)
def evaluate():
    data = read_dataset()
    y = data["Attrition"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unknown attrition labels in dataset.")
    _, x_test, _, y_test = train_test_split(data[FEATURES], y, test_size=0.2, random_state=42)
    preprocessor, model, _ = load_bundle()
    prediction = model.predict(preprocessor.transform(x_test))
    cm = confusion_matrix(y_test, prediction, labels=[0, 1])
    return {
        "rows": len(data), "features": len(FEATURES), "test_rows": len(y_test),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
        "recall": float(recall_score(y_test, prediction, zero_division=0)),
        "precision": float(precision_score(y_test, prediction, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, zero_division=0)),
        "baseline": float((y_test == 0).mean()),
        "actual_leave": int((y_test == 1).sum()),
        "true_leave": int(cm[1, 1]), "matrix": cm,
    }
