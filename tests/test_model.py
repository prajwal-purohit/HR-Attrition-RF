"""Regression checks for the supplied model and the input contract."""
import unittest

import numpy as np
import pandas as pd
from src.model import FEATURES, default_profile, feature_importance, load_bundle, predict, validate_profile
from src.evaluation import evaluate


class ModelTests(unittest.TestCase):
    def test_model_loads_and_matches_schema(self):
        preprocessor, model, _ = load_bundle()
        self.assertEqual(len(FEATURES), 30)
        self.assertEqual(list(preprocessor.feature_names_in_), FEATURES)
        self.assertEqual(model.n_features_in_, 34)
        self.assertEqual(set(model.classes_), {0, 1})

    def test_prediction_matches_original_pipeline(self):
        preprocessor, model, _ = load_bundle()
        profile = default_profile()
        for overtime in ["No", "Yes"]:
            profile["OverTime"] = overtime
            transformed = preprocessor.transform(pd.DataFrame([profile], columns=FEATURES))
            expected = model.predict_proba(transformed)[0]
            actual = predict(profile)
            self.assertAlmostEqual(actual["stay_score"], expected[0])
            self.assertAlmostEqual(actual["leave_score"], expected[1])
            self.assertAlmostEqual(actual["stay_score"] + actual["leave_score"], 1.0)
            self.assertEqual(actual["label"], "Yes" if model.predict(transformed)[0] else "No")

    def test_invalid_profiles_rejected(self):
        for key, value in (("Age", 100), ("Department", "Invalid"), ("YearsAtCompany", 30), ("Age", 35.5)):
            with self.subTest(key=key, value=value):
                profile = default_profile()
                profile[key] = value
                with self.assertRaises(ValueError):
                    validate_profile(profile)
        profile = default_profile()
        profile.pop("Age")
        with self.assertRaises(ValueError):
            predict(profile)

    def test_holdout(self):
        ev = evaluate()
        self.assertEqual(ev["rows"], 1470)
        self.assertEqual(ev["test_rows"], 294)
        self.assertEqual(ev["actual_leave"], 39)
        np.testing.assert_array_equal(ev["matrix"], [[254, 1], [37, 2]])
        self.assertAlmostEqual(ev["accuracy"], 256 / 294)
        self.assertAlmostEqual(ev["recall"], 2 / 39)

    def test_global_importances(self):
        frame = feature_importance()
        self.assertEqual(len(frame), 34)
        self.assertAlmostEqual(float(frame["Importance"].sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
