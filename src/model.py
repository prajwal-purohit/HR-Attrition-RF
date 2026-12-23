"""Load the original, trusted project artifacts and validate inputs."""
from __future__ import annotations

import json
import pickle
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SCHEMA = json.loads((MODELS / "schema.json").read_text(encoding="utf-8"))
FIELDS = SCHEMA["fields"]
FEATURES = list(FIELDS)
TRAINING_VERSION = SCHEMA["training_sklearn_version"]


@lru_cache(maxsize=1)
def load_bundle():
    """Only load the trusted, bundled pickles; never accept uploaded pickles."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        with (MODELS / "preprocessor_tree.pkl").open("rb") as f:
            preprocessor = pickle.load(f)
        with (MODELS / "random_forest_model.pkl").open("rb") as f:
            model = pickle.load(f)
    if list(preprocessor.feature_names_in_) != FEATURES:
        raise ValueError("Preprocessor feature schema does not match the project schema.")
    if set(model.classes_) != {0, 1}:
        raise ValueError("Unexpected target classes in trained model.")
    # The original notebook uses LabelEncoder: No=0, Yes=1.
    if len(preprocessor.get_feature_names_out()) != model.n_features_in_:
        raise ValueError("Transformed feature count does not match the trained model.")
    mismatch = sklearn.__version__ != TRAINING_VERSION or any(
        issubclass(w.category, InconsistentVersionWarning) for w in caught
    )
    return preprocessor, model, mismatch


def default_profile():
    """An illustrative profile based on marginal medians/modes, not a real record."""
    return {name: spec["default"] for name, spec in FIELDS.items()}


def validate_profile(profile):
    missing = set(FEATURES) - set(profile)
    extra = set(profile) - set(FEATURES)
    if missing or extra:
        raise ValueError(f"Missing features: {sorted(missing)}; unexpected: {sorted(extra)}")
    clean = {}
    for name, spec in FIELDS.items():
        value = profile[name]
        if spec["type"] == "category":
            if value not in spec["options"]:
                raise ValueError(f"{name}: choose a category observed in the supplied dataset.")
            clean[name] = value
        else:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, float, np.floating)):
                raise ValueError(f"{name}: enter a whole number.")
            if not np.isfinite(value) or int(value) != value or not spec["min"] <= value <= spec["max"]:
                raise ValueError(f"{name}: enter an integer from {spec['min']} to {spec['max']}.")
            clean[name] = int(value)
    if clean["YearsAtCompany"] > clean["TotalWorkingYears"]:
        raise ValueError("Years at company cannot exceed total working years.")
    for name in ("YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"):
        if clean[name] > clean["YearsAtCompany"]:
            raise ValueError(f"{name} cannot exceed years at company.")
    return clean


def predict(profile):
    cleaned = validate_profile(profile)
    preprocessor, model, _ = load_bundle()
    frame = pd.DataFrame([cleaned], columns=FEATURES)
    transformed = preprocessor.transform(frame)
    probabilities = model.predict_proba(transformed)[0]
    scores = {int(label): float(score) for label, score in zip(model.classes_, probabilities)}
    label = int(model.predict(transformed)[0])
    return {"label": SCHEMA["target"][str(label)], "stay_score": scores[0],
            "leave_score": scores[1]}


def feature_importance():
    preprocessor, model, _ = load_bundle()
    return pd.DataFrame({
        "Feature": preprocessor.get_feature_names_out(),
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False, ignore_index=True)
