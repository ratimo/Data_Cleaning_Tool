import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def app_test():
    return AppTest.from_file(str(PROJECT_ROOT / "pages" / "MLModelStudio.py"), default_timeout=60)


def seed_dataset(app, frame):
    app.session_state["original_df"] = frame
    app.session_state["source_df"] = frame
    app.session_state["df"] = frame.copy(deep=True)
    app.session_state["transformation_history"] = []
    app.session_state["dataset_revision"] = 0
    app.session_state["upload_fingerprint"] = "model-studio-test"
    app.session_state["data_modified"] = False


def widget_by_key(elements, key):
    return next(element for element in elements if element.key == key)


class MLModelStudioUITests(unittest.TestCase):
    def test_page_requires_an_uploaded_dataframe_without_exceptions(self):
        app = app_test().run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("ML-mallistudio", [element.value for element in app.title])
        self.assertTrue(app.info)

    def test_guided_flow_trains_validates_and_evaluates_one_model_without_mutating_data(self):
        signal = np.tile(np.arange(20), 6)
        frame = pd.DataFrame({
            "signal": signal.astype(float),
            "segment": ["a", "b"] * 60,
            "target": [0, 1] * 60,
        })
        app = app_test()
        seed_dataset(app, frame)
        app.run()
        widget_by_key(app.selectbox, "studio_target").select("target")
        app.run()

        widget_by_key(app.radio, "studio_step").set_value("2. Mallisuositukset ja koulutus")
        app.run()
        candidates = widget_by_key(app.multiselect, "studio_model_keys").options
        widget_by_key(app.multiselect, "studio_model_keys").set_value(["logistic_regression"] if "logistic_regression" in candidates else [candidates[0]])
        app.run()
        widget_by_key(app.button, "studio_train_button").click()
        app.run()

        experiment = app.session_state["ml_studio_experiment"]
        self.assertEqual(len(experiment["models"]), 1)
        self.assertIsNone(experiment["final_test_evaluated_model"])
        widget_by_key(app.radio, "studio_step").set_value("3. Validointi ja diagnostiikka")
        app.run()
        widget_by_key(app.button, "studio_validation_button").click()
        app.run()
        self.assertIn("ml_studio_validation", app.session_state)
        widget_by_key(app.checkbox, "studio_final_ack").check()
        app.run()
        widget_by_key(app.button, "studio_final_test_button").click()
        app.run()

        self.assertTrue(app.session_state["ml_studio_final_test"]["final_test"])
        self.assertEqual(app.session_state.get("ml_studio_final_test_source_fingerprint"), "model-studio-test")
        widget_by_key(app.radio, "studio_step").set_value("2. Mallisuositukset ja koulutus")
        app.run()
        self.assertTrue(widget_by_key(app.button, "studio_train_button").disabled)
        self.assertEqual(len(app.session_state["transformation_history"]), 0)
        pd.testing.assert_frame_equal(app.session_state["df"], frame)
        pd.testing.assert_frame_equal(app.session_state["original_df"], frame)
        self.assertEqual(len(app.exception), 0)

    def test_numeric_discrete_target_suggestion_can_be_overridden(self):
        frame = pd.DataFrame({"x": range(40), "target_code": [0, 1] * 20})
        app = app_test()
        seed_dataset(app, frame)
        app.run()
        widget_by_key(app.selectbox, "studio_target").select("target_code")
        app.run()
        task = widget_by_key(app.selectbox, "studio_task")
        self.assertEqual(task.value, "classification")
        task.select("regression")
        app.run()
        self.assertEqual(app.session_state["studio_task"], "regression")
        self.assertFalse(app.exception)

    def test_regression_setup_shows_numeric_target_summary_and_distribution(self):
        frame = pd.DataFrame({"feature": np.arange(30), "target": np.linspace(100.0, 500.0, 30)})
        app = app_test()
        seed_dataset(app, frame)
        app.run()
        widget_by_key(app.selectbox, "studio_target").select("target")
        app.run()

        self.assertEqual(widget_by_key(app.selectbox, "studio_task").value, "regression")
        self.assertTrue(any(metric.label == "Kohteen keskiarvo" for metric in app.metric))
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
