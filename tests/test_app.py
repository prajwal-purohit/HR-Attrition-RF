"""Streamlit interaction smoke tests (no external hosting required)."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class DashboardTests(unittest.TestCase):
    def test_prediction_and_pages(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.number_input) + len(app.selectbox), 30)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("prediction", app.session_state)
        self.assertIn(app.session_state["prediction"]["label"], ("Yes", "No"))
        app.radio[0].set_value("Performance").run()
        self.assertFalse(app.exception)
        self.assertTrue(any(x.label == "Attrition recall" for x in app.metric))
        app.radio[0].set_value("Model details").run()
        self.assertFalse(app.exception)
        self.assertTrue(any(x.label == "Estimators" for x in app.metric))

    def test_invalid_tenure(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        app.number_input(key="input_YearsAtCompany").set_value(30)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("cannot exceed" in e.value for e in app.error))


if __name__ == "__main__":
    unittest.main()
