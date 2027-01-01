import unittest

import numpy as np
import pandas as pd

from profiling import profile_dataset, quality_score


class ProfilingTests(unittest.TestCase):
    def test_profile_detects_types_quality_issues_and_candidate_identifiers(self):
        frame = pd.DataFrame({
            "customer_id": [f"c{i}" for i in range(1, 9)],
            "amount": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan, 100.0],
            "active": [True, False, True, False, True, False, True, None],
            "created": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06", None, "2024-01-08"]),
            "segment": ["a", "a", "b", "b", "a", "b", "a", "b"],
            "constant": [7] * 8,
            "suspicious": ["1", "2", "bad", "4", "5", "6", "7", "8"],
        })

        profile = profile_dataset(frame)
        columns = {item["column"]: item for item in profile["columns"]}

        self.assertEqual(profile["overview"]["rows"], 8)
        self.assertEqual(profile["overview"]["numeric_columns"], 2)
        self.assertEqual(profile["overview"]["boolean_columns"], 1)
        self.assertEqual(profile["overview"]["datetime_columns"], 1)
        self.assertTrue(columns["customer_id"]["potential_identifier"])
        self.assertTrue(columns["constant"]["is_constant"])
        self.assertGreater(columns["amount"]["outlier_count"], 0)
        self.assertTrue(columns["suspicious"]["suspicious_type"])
        self.assertEqual(columns["active"]["inferred_type"], "boolean")

    def test_quality_score_is_transparent_configurable_and_does_not_score_outliers(self):
        frame = pd.DataFrame({"value": [1.0, np.nan, 100.0], "group": ["a", "a", "b"]})
        score = quality_score(frame, completeness_weight=0.8)

        self.assertAlmostEqual(score["dimensions"]["completeness"], 5 / 6)
        self.assertAlmostEqual(score["dimensions"]["uniqueness"], 1.0)
        self.assertAlmostEqual(score["score"], (5 / 6 * 0.8 + 1.0 * 0.2) * 100, places=2)
        self.assertNotIn("outliers", score["dimensions"])
        self.assertIn("no validation/consistency rules", score["methodology"])

    def test_profile_marks_high_cardinality_and_mixed_python_types(self):
        frame = pd.DataFrame({
            "tag": [f"tag-{index}" for index in range(30)],
            "mixed": [1, "two", 3.0, "four"] + ["ordinary"] * 26,
        })
        profile = profile_dataset(frame)
        by_name = {item["column"]: item for item in profile["columns"]}
        self.assertTrue(by_name["tag"]["high_cardinality"])
        self.assertTrue(by_name["mixed"]["mixed_python_types"])
        self.assertTrue(by_name["mixed"]["suspicious_type"])
        self.assertLessEqual(len(by_name["tag"]["top_categories"]), 10)

    def test_empty_all_null_infinite_and_duplicate_name_profiles_are_safe(self):
        empty = profile_dataset(pd.DataFrame())
        self.assertIsNone(empty["overview"]["quality_score"])
        frame = pd.DataFrame([[np.nan, np.inf], [np.nan, -np.inf]], columns=["dup", "dup"])
        profile = profile_dataset(frame)
        self.assertEqual(len(profile["columns"]), 2)
        self.assertEqual(profile["columns"][1]["infinite_count"], 2)
        self.assertEqual(profile["columns"][0]["missing_count"], 2)


if __name__ == "__main__":
    unittest.main()
