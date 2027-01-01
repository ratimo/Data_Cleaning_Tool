import logging
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def app_test(path):
    return AppTest.from_file(str(PROJECT_ROOT / path), default_timeout=30)


def widget_by_key(elements, key):
    return next(element for element in elements if element.key == key)


def seed_dataset(app, frame):
    app.session_state["original_df"] = frame
    app.session_state["source_df"] = frame
    app.session_state["df"] = frame.copy(deep=True)
    app.session_state["transformation_history"] = []
    app.session_state["data_modified"] = False
    app.session_state["active_matches_original"] = True
    app.session_state["dataset_revision"] = 0
    app.session_state["upload_fingerprint"] = "test-fingerprint"


class StreamlitFlowTests(unittest.TestCase):
    def test_application_navigation_registers_all_new_pages(self):
        app = app_test("app.py").run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Datan laatu ja esikäsittely", [element.value for element in app.title])

    @classmethod
    def setUpClass(cls):
        logging.disable(logging.CRITICAL)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_cleaning_page_previews_before_committing_missing_value_fill(self):
        frame = pd.DataFrame({"number": [1.0, np.nan, 3.0], "kind": ["a", "b", "a"]})
        app = app_test("pages/Puhdistus.py")
        seed_dataset(app, frame)
        app.run()

        widget_by_key(app.selectbox, "missing_operation").select("Täytä mediaanilla")
        app.run()
        widget_by_key(app.button, "preview_missing_button").click()
        app.run()

        self.assertTrue(app.session_state["df"]["number"].isna().any())
        self.assertIn("preview_missing", app.session_state)
        widget_by_key(app.button, "apply_preview_missing").click()
        app.run()

        self.assertEqual(app.session_state["df"]["number"].isna().sum(), 0)
        self.assertEqual(len(app.session_state["transformation_history"]), 1)
        self.assertEqual(len(app.exception), 0)

    def test_cleaning_page_trims_text_only_after_preview_confirmation(self):
        frame = pd.DataFrame({"city": [" Espoo ", "Helsinki"]})
        app = app_test("pages/Puhdistus.py")
        seed_dataset(app, frame)
        app.run()

        widget_by_key(app.button, "preview_text_button").click()
        app.run()
        self.assertEqual(app.session_state["df"].loc[0, "city"], " Espoo ")
        widget_by_key(app.button, "apply_preview_text").click()
        app.run()

        self.assertEqual(app.session_state["df"].loc[0, "city"], "Espoo")
        self.assertEqual(len(app.exception), 0)

    def test_selected_column_reset_restores_original_values_and_records_a_step(self):
        frame = pd.DataFrame({"amount": [10.0, 20.0, 30.0], "label": ["a", "b", "c"]})
        app = AppTest.from_file(str(PROJECT_ROOT / "pages" / "Puhdistus.py"), default_timeout=30)
        seed_dataset(app, frame)
        app.run()
        widget_by_key(app.multiselect, "scale_columns").select("amount")
        app.run()
        widget_by_key(app.button, "preview_scale_button").click()
        app.run()
        widget_by_key(app.button, "apply_preview_scale").click()
        app.run()
        self.assertFalse(app.session_state["df"]["amount"].equals(frame["amount"]))
        widget_by_key(app.multiselect, "reset_column_selection").select("amount")
        app.run()
        widget_by_key(app.button, "preview_reset_columns_button").click()
        app.run()
        widget_by_key(app.button, "apply_preview_reset_columns").click()
        app.run()
        pd.testing.assert_series_equal(app.session_state["df"]["amount"], frame["amount"])
        self.assertEqual(app.session_state["transformation_history"][-1]["type"], "reset_columns")

    def test_scaling_page_preview_applies_minmax_and_records_configuration(self):
        frame = pd.DataFrame({"amount": [10.0, 20.0, 30.0]})
        app = app_test("pages/Puhdistus.py")
        seed_dataset(app, frame)
        app.run()

        widget_by_key(app.multiselect, "scale_columns").select("amount")
        app.run()
        widget_by_key(app.selectbox, "scale_method").select("MinMaxScaler")
        app.run()
        widget_by_key(app.button, "preview_scale_button").click()
        app.run()
        widget_by_key(app.button, "apply_preview_scale").click()
        app.run()

        self.assertEqual(app.session_state["df"]["amount"].tolist(), [0.0, 0.5, 1.0])
        self.assertEqual(app.session_state["transformation_history"][0]["parameters"]["method"], "minmax")
        self.assertEqual(len(app.exception), 0)

    def test_home_page_clear_button_resets_original_and_history_state(self):
        app = app_test("pages/Etusivu.py")
        seed_dataset(app, pd.DataFrame({"value": [1]}))
        app.session_state["transformation_history"] = [{"order": 1}]
        app.run()

        next(button for button in app.button if button.label == "Tyhjennä aineisto").click()
        app.run()

        self.assertNotIn("df", app.session_state)
        self.assertNotIn("original_df", app.session_state)
        self.assertNotIn("transformation_history", app.session_state)
        self.assertEqual(len(app.exception), 0)

    def test_application_entrypoint_renders_home_with_uploaded_dataset(self):
        frame = pd.DataFrame({"amount": [1.0, 2.0, np.nan], "segment": ["a", "b", "a"]})
        app = app_test("app.py")
        seed_dataset(app, frame)
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Datan laatu ja esikäsittely", [element.value for element in app.title])

    def test_legacy_cleaning_entrypoint_runs_current_home(self):
        app = app_test("cleaning_tool.py")
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Datan laatu ja esikäsittely", [element.value for element in app.title])

    def test_ai_page_requires_consent_before_enabling_request(self):
        app = app_test("pages/Analyysi.py")
        app.session_state["df"] = pd.DataFrame({"value": [1, None]})
        app.run()
        self.assertTrue(app.button[0].disabled)
        self.assertNotIn("openai_summary", app.session_state)
        self.assertEqual(len(app.exception), 0)

    def test_column_profile_page_renders_original_and_working_profiles_and_sql(self):
        frame = pd.DataFrame({"number": [1, 2, 3], "kind": ["a", "b", "a"]})
        app = app_test("pages/Sarakeanalyysi.py")
        seed_dataset(app, frame)
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.selectbox)

    def test_visualization_page_renders_numeric_category_datetime_and_density_charts(self):
        frame = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [4.0, 1.0, 3.0, 2.0],
            "kind": ["a", "b", "a", None],
            "when": pd.to_datetime(["2024-01-01", "2024-01-02", None, "2024-01-04"]),
        })
        for chart_type in ["Histogrammi", "Tiheysjakauma", "Laatikkokaavio", "Viulukuvio"]:
            with self.subTest(chart_type=chart_type):
                app = app_test("pages/Visualisoinnit.py")
                seed_dataset(app, frame)
                app.run()
                widget_by_key(app.selectbox, "numeric_chart_type").select(chart_type)
                app.run()
                self.assertEqual(len(app.exception), 0)

        for column in ["kind", "when"]:
            with self.subTest(column=column):
                app = app_test("pages/Visualisoinnit.py")
                seed_dataset(app, frame)
                app.run()
                app.selectbox[0].select(column)
                app.run()
                self.assertEqual(len(app.exception), 0)

    def test_multivariate_charts_preserve_scatter_grouped_box_and_line_workflows(self):
        frame = pd.DataFrame({
            "x": np.arange(20, dtype=float),
            "y": np.arange(20, dtype=float) * 2,
            "group": ["a", "b"] * 10,
            "when": pd.date_range("2024-01-01", periods=20, freq="D"),
        })
        for chart_type in ["Hajontakaavio", "Ryhmitelty laatikkokaavio", "Numeerinen viivakaavio"]:
            with self.subTest(chart_type=chart_type):
                app = app_test("pages/Visualisoinnit.py")
                seed_dataset(app, frame)
                app.run()
                widget_by_key(app.selectbox, "multivariate_chart_type").select(chart_type)
                app.run()
                self.assertEqual(len(app.exception), 0)

    def test_correlation_page_renders_three_aligned_matrices(self):
        frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0], "z": [4.0, 1.0, 3.0, 2.0]})
        app = app_test("pages/Korrelaatiot.py")
        seed_dataset(app, frame)
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Korrelaatioanalyysi", [element.value for element in app.title])

    def test_outlier_page_does_not_remove_rows_without_explicit_action(self):
        frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0]})
        app = app_test("pages/Poikkeamat.py")
        seed_dataset(app, frame)
        app.run()
        pd.testing.assert_frame_equal(app.session_state["df"], frame)
        self.assertEqual(len(app.exception), 0)

    def test_export_page_uses_active_working_dataframe_and_renders_downloads(self):
        frame = pd.DataFrame({"value": [1.0, np.nan]})
        app = app_test("pages/Vienti.py")
        seed_dataset(app, frame)
        app.session_state["df"].loc[0, "value"] = 99.0
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.download_button), 4)
        widget_by_key(app.button, "prepare_csv_export").click()
        app.run()
        exported = pd.read_csv(BytesIO(app.session_state["export_csv_bytes"]))
        pd.testing.assert_frame_equal(exported, app.session_state["df"].reset_index(drop=True))
        widget_by_key(app.button, "prepare_excel_export").click()
        app.run()
        workbook = openpyxl.load_workbook(BytesIO(app.session_state["export_excel_bytes"]), read_only=True)
        worksheet = workbook["Data"]
        self.assertEqual(worksheet.max_row, len(app.session_state["df"]) + 1)
        self.assertEqual(worksheet.max_column, len(app.session_state["df"].columns))
        self.assertEqual(worksheet.cell(row=2, column=1).value, 99.0)
        self.assertIsNone(worksheet.cell(row=3, column=1).value)

    def test_ml_page_encodes_selected_column_and_keeps_unselected_columns(self):
        frame = pd.DataFrame({"number": [1, 2, 3], "kind": ["a", "b", "a"], "note": ["x", "y", "z"]})
        app = app_test("pages/ML_esikäsittely.py")
        seed_dataset(app, frame)
        app.run()
        app.multiselect[0].select("kind")
        app.run()
        app.button[0].click()
        app.run()

        encoded = app.session_state["encoded_df"]
        self.assertIn("number", encoded.columns)
        self.assertIn("note", encoded.columns)
        self.assertIn("kind_b", encoded.columns)
        self.assertEqual(len(app.exception), 0)

    def test_ml_readiness_page_renders_contextual_recommendations(self):
        frame = pd.DataFrame({
            "target": ["yes", "no", "yes", None],
            "amount": [1.0, 2.0, 2.0, np.nan],
            "segment": ["a", "b", "a", "rare"],
            "constant": [1, 1, 1, 1],
        })
        app = app_test("pages/MLValmius.py")
        seed_dataset(app, frame)
        app.run()

        widget_by_key(app.selectbox, "ml_target").select("target")
        widget_by_key(app.selectbox, "ml_task").select("Luokittelu")
        widget_by_key(app.selectbox, "ml_model_family").select("Lineaarinen")
        app.run()

        self.assertEqual(len(app.exception), 0)
        self.assertIn("Koneoppimisvalmius", [element.value for element in app.title])

    def test_harmonization_suggestions_are_pending_until_user_approves_them(self):
        brands = ["Mercedes-Benz"] * 4 + [" MERCEDES-BENZ "] * 2 + ["Mercedes Benz"] * 2 + ["Mercedez Benz", "Mercedes-AMG", "Unknown", "Other", "Not specified", None]
        frame = pd.DataFrame({"brand": brands, "kind": ["sedan" if index % 2 else "coupe" for index in range(len(brands))]})
        app = app_test("pages/Harmonisointi.py")
        seed_dataset(app, frame)
        app.run()
        widget_by_key(app.button, "harmonization_suggest").click()
        app.run()

        result = app.session_state["harmonization_candidate_result"]
        self.assertTrue(result["strong_candidates"] or result["needs_review"])
        self.assertTrue(all(item["review_status"] == "pending" for item in result["strong_candidates"] + result["needs_review"]))
        pd.testing.assert_frame_equal(app.session_state["original_df"], frame)
        pd.testing.assert_frame_equal(app.session_state["df"], frame)
        self.assertEqual(app.session_state["transformation_history"], [])

        widget_by_key(app.button, "harmonization_approve_strong").click()
        app.run()
        approved_table = app.data_editor[0].value
        self.assertIn("approved", approved_table["Arvio"].tolist())
        self.assertEqual(app.session_state["transformation_history"], [])

        widget_by_key(app.button, "harmonization_preview").click()
        app.run()
        self.assertEqual(app.session_state["transformation_history"], [])
        widget_by_key(app.button, "apply_preview_harmonization").click()
        app.run()

        self.assertEqual(len(app.session_state["transformation_history"]), 1)
        self.assertEqual(app.session_state["transformation_history"][0]["type"], "harmonize")
        self.assertEqual(len(app.session_state["df"]["brand"].unique()), len(frame["brand"].unique()) - 1)
        pd.testing.assert_frame_equal(app.session_state["original_df"], frame)
        self.assertEqual(int(app.session_state["df"]["brand"].isna().sum()), 1)
        app.run()
        self.assertEqual(len(app.session_state["transformation_history"]), 1)
        self.assertEqual(len(app.exception), 0)

    def test_pipeline_page_fits_explicit_training_data_then_applies_once_to_history(self):
        frame = pd.DataFrame({"amount": [1.0, 2.0, 3.0], "kind": ["a", "b", "a"]})
        app = app_test("pages/Esikasittelyputket.py")
        seed_dataset(app, frame)
        app.run()

        widget_by_key(app.selectbox, "pipeline_add_operation").select("Standardointi (Z-pisteytys)")
        widget_by_key(app.multiselect, "pipeline_target_columns").select("amount")
        app.run()
        widget_by_key(app.button, "pipeline_add_step").click()
        app.run()
        widget_by_key(app.selectbox, "pipeline_training_source").select("Alkuperäinen aineisto (valitsen sen koulutusdataksi)")
        app.run()
        widget_by_key(app.checkbox, "pipeline_fit_ack").set_value(True)
        app.run()
        widget_by_key(app.button, "pipeline_fit").click()
        app.run()

        self.assertEqual(app.session_state["fitted_pipeline"]["fit_state"], "fitted")
        widget_by_key(app.button, "pipeline_preview_active").click()
        app.run()
        self.assertEqual(app.session_state["transformation_history"], [])
        widget_by_key(app.button, "apply_preview_pipeline_active").click()
        app.run()

        self.assertEqual(len(app.session_state["transformation_history"]), 1)
        self.assertEqual(app.session_state["transformation_history"][0]["type"], "pipeline_transform")
        first_revision = app.session_state["dataset_revision"]
        app.run()
        self.assertEqual(len(app.session_state["transformation_history"]), 1)
        self.assertEqual(app.session_state["dataset_revision"], first_revision)
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
