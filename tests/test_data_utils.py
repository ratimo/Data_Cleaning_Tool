import io
import json
import unittest

import pandas as pd

from data_utils import build_ai_metadata_summary, build_mysql_create_table_sql, calculate_quality_metrics, clean_dataframe, load_dataframe, profile_columns


class DataUtilsTests(unittest.TestCase):
    def test_load_dataframe_accepts_uppercase_csv_extension(self):
        contents = b"""id,label
1,a
2,b
"""

        frame = load_dataframe("sample.CSV", contents)

        self.assertEqual(frame.shape, (2, 2))
        self.assertEqual(frame["label"].tolist(), ["a", "b"])

    def test_load_dataframe_detects_semicolon_and_legacy_csv_encoding(self):
        contents = "name;city\nÄiti;Espoo\n".encode("cp1252")

        frame = load_dataframe("sample.CSV", contents)

        self.assertEqual(frame.columns.tolist(), ["name", "city"])
        self.assertEqual(frame.loc[0, "name"], "Äiti")
        self.assertEqual(frame.loc[0, "city"], "Espoo")

    def test_load_dataframe_accepts_excel_bytes(self):
        source = pd.DataFrame({"id": [1, 2], "label": ["a", "b"]})
        buffer = io.BytesIO()
        source.to_excel(buffer, index=False)

        frame = load_dataframe("sample.XLSX", buffer.getvalue())

        pd.testing.assert_frame_equal(frame, source)

    def test_load_dataframe_mangles_duplicate_csv_headers_to_unique_names(self):
        frame = load_dataframe("duplicate.csv", b"value,value\n1,2\n")
        self.assertEqual(len(frame.columns), 2)
        self.assertTrue(frame.columns.is_unique)

    def test_load_dataframe_rejects_unsupported_extension(self):
        with self.assertRaisesRegex(ValueError, "CSV or XLSX"):
            load_dataframe("sample.json", b"{}")

    def test_ai_summary_contains_schema_but_no_cell_values(self):
        frame = pd.DataFrame({"person_name": ["Alice Example", "Bob Example"], "score": [42, 99]})

        payload_text = json.dumps(build_ai_metadata_summary(frame), ensure_ascii=False)

        self.assertIn("person_name", payload_text)
        self.assertIn("missing_count", payload_text)
        self.assertNotIn("Alice Example", payload_text)
        self.assertNotIn("Bob Example", payload_text)
        self.assertNotIn("42", payload_text)
        self.assertNotIn("99", payload_text)

    def test_profile_columns_handles_numeric_and_all_missing_columns(self):
        frame = pd.DataFrame({"amount": [2.0, None, 2.0], "empty": [None, None, None]})

        profile = {item["column"]: item for item in profile_columns(frame)}

        self.assertEqual(profile["amount"]["missing_count"], 1)
        self.assertEqual(profile["amount"]["unique_count"], 1)
        self.assertEqual(profile["amount"]["minimum"], 2.0)
        self.assertEqual(profile["empty"]["missing_count"], 3)
        self.assertIsNone(profile["empty"]["example"])

    def test_quality_metrics_report_missing_and_duplicate_rows(self):
        frame = pd.DataFrame({"number": [1, 1, None], "label": ["a", "a", "b"]})

        metrics = calculate_quality_metrics(frame)

        self.assertEqual(metrics["rows"], 3)
        self.assertEqual(metrics["columns"], 2)
        self.assertEqual(metrics["missing_values"], 1)
        self.assertEqual(metrics["columns_with_missing"], 1)
        self.assertEqual(metrics["complete_rows"], 2)
        self.assertEqual(metrics["duplicate_rows"], 1)
        self.assertAlmostEqual(metrics["missing_percent"], 100 / 6)
        self.assertAlmostEqual(metrics["complete_percent"], 200 / 3)
        self.assertAlmostEqual(metrics["duplicate_percent"], 100 / 3)

    def test_quality_metrics_handle_empty_dataframe_without_division_by_zero(self):
        metrics = calculate_quality_metrics(pd.DataFrame())

        self.assertEqual(metrics["rows"], 0)
        self.assertEqual(metrics["columns"], 0)
        self.assertEqual(metrics["missing_percent"], 0)
        self.assertEqual(metrics["complete_percent"], 0)
        self.assertEqual(metrics["duplicate_percent"], 0)

    def test_clean_dataframe_fills_numeric_median_and_removes_duplicates_without_mutating_input(self):
        source = pd.DataFrame({"number": [1.0, 1.0, None], "label": ["a", "a", "b"]})
        original = source.copy(deep=True)

        cleaned = clean_dataframe(source, missing_strategy="median_mode", drop_duplicates=True)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["number"].isna().sum(), 0)
        self.assertEqual(cleaned.loc[cleaned["label"] == "b", "number"].iloc[0], 1.0)
        pd.testing.assert_frame_equal(source, original)

    def test_clean_dataframe_can_fill_integer_column_with_fractional_median(self):
        source = pd.DataFrame({"value": pd.Series([1, 2, pd.NA], dtype="Int64")})

        cleaned = clean_dataframe(source, missing_strategy="median_mode")

        self.assertAlmostEqual(float(cleaned.loc[2, "value"]), 1.5)
        self.assertEqual(cleaned["value"].isna().sum(), 0)

    def test_clean_dataframe_fills_nullable_boolean_with_mode(self):
        source = pd.DataFrame({"flag": pd.Series([True, pd.NA, True], dtype="boolean")})

        cleaned = clean_dataframe(source, missing_strategy="median_mode")

        self.assertEqual(cleaned["flag"].tolist(), [True, True, True])

    def test_clean_dataframe_trims_text_before_dropping_duplicates(self):
        source = pd.DataFrame({"city": [" Helsinki ", "Helsinki"], "kind": [" a ", "a"]})

        cleaned = clean_dataframe(source, strip_whitespace=True, drop_duplicates=True)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "city"], "Helsinki")
        self.assertEqual(cleaned.loc[0, "kind"], "a")

    def test_clean_dataframe_can_drop_incomplete_rows_and_preserve_duplicates(self):
        source = pd.DataFrame({"number": [1.0, 1.0, None], "label": ["a", "a", "b"]})

        cleaned = clean_dataframe(source, missing_strategy="drop_rows")

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.duplicated().sum(), 1)

    def test_clean_dataframe_rejects_unknown_missing_strategy(self):
        with self.assertRaisesRegex(ValueError, "missing_strategy"):
            clean_dataframe(pd.DataFrame({"number": [1, None]}), missing_strategy="guess")

    def test_sql_uses_mysql_types_and_escapes_column_names(self):
        frame = pd.DataFrame({"user`id": [1, 2], "note": ["ok", None]})

        sql = build_mysql_create_table_sql(frame, "records")

        self.assertIn("`user``id` BIGINT NULL", sql)
        self.assertIn("`note` VARCHAR(2) NULL", sql)
        self.assertTrue(sql.startswith("CREATE TABLE `records` ("))

    def test_sql_uses_longtext_for_large_string_columns(self):
        frame = pd.DataFrame({"payload": ["x" * 70_000]})

        sql = build_mysql_create_table_sql(frame, "events")

        self.assertIn("`payload` MEDIUMTEXT NULL", sql)

    def test_sql_rejects_unsafe_table_names(self):
        with self.assertRaisesRegex(ValueError, "Table name"):
            build_mysql_create_table_sql(pd.DataFrame({"id": [1]}), "records; DROP TABLE users")

    def test_sql_rejects_empty_column_sets(self):
        with self.assertRaisesRegex(ValueError, "without columns"):
            build_mysql_create_table_sql(pd.DataFrame(), "records")


if __name__ == "__main__":
    unittest.main()
