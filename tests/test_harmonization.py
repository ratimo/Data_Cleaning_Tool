import json
import unittest

import pandas as pd

from harmonization import (
    apply_approved_mappings,
    apply_text_formatting,
    export_mapping_csv,
    export_mapping_dictionary,
    normalize_text,
    parse_mapping_csv,
    parse_mapping_json,
    suggest_category_mappings,
    validate_mapping_dictionary,
)


class HarmonizationTests(unittest.TestCase):
    def test_explicit_formatting_modes_change_only_text_and_preserve_nulls(self):
        values = pd.Series(["  CAFÉ\u00a0", "Mercedes-Benz", None])

        collapsed = apply_text_formatting(values, "collapse_whitespace")
        folded = apply_text_formatting(values, "casefold")
        punctuation = apply_text_formatting(values, "punctuation_to_space")
        accents = apply_text_formatting(values, "remove_accents")

        self.assertEqual(collapsed.iloc[0], "CAFÉ")
        self.assertEqual(folded.iloc[0], "  café\u00a0")
        self.assertEqual(punctuation.iloc[1], "Mercedes Benz")
        self.assertEqual(accents.iloc[0], "  CAFE\u00a0")
        self.assertTrue(pd.isna(accents.iloc[2]))
        with self.assertRaisesRegex(ValueError, "mode"):
            apply_text_formatting(values, "semantic_normalization")

    def test_unicode_whitespace_and_case_variants_are_strong_but_still_pending(self):
        values = pd.Series(["Acme"] * 3 + [" acme "] * 2 + ["ACME", "café", "cafe\u0301"])
        result = suggest_category_mappings(values, column="maker")
        strong = result["strong_candidates"]

        acme = next(item for item in strong if item["original_value"] == " acme ")
        self.assertEqual(acme["canonical_value"], "Acme")
        self.assertEqual(acme["frequency"], 2)
        self.assertEqual(acme["similarity_score"], 100.0)
        self.assertEqual(acme["affected_records"], 2)
        self.assertEqual(acme["review_status"], "pending")
        self.assertTrue(any(item["original_value"] == "cafe\u0301" for item in strong))
        self.assertEqual(normalize_text("  CAFÉ\u00a0", remove_accents=False), "café")

    def test_punctuation_and_fuzzy_suggestions_are_review_only(self):
        values = pd.Series(["Mercedes-Benz"] * 5 + ["Mercedes Benz"] * 3 + ["Mercedez Benz"] * 2)
        result = suggest_category_mappings(values, column="brand", similarity_threshold=85)

        proposed = {item["original_value"]: item for item in result["needs_review"]}
        self.assertIn("Mercedes Benz", proposed)
        self.assertIn("Mercedez Benz", proposed)
        self.assertEqual(proposed["Mercedes Benz"]["canonical_value"], "Mercedes-Benz")
        self.assertGreaterEqual(proposed["Mercedez Benz"]["similarity_score"], 85)
        self.assertTrue(all(item["review_status"] == "pending" for item in proposed.values()))
        self.assertEqual(result["unmatched_unique_count"], 0)

    def test_ambiguous_values_are_not_automatically_grouped(self):
        result = suggest_category_mappings(
            pd.Series(["Mercedes", "Mercedes-AMG", "Unknown", "Other", "Not specified", "Male", "M"]),
            column="category",
            similarity_threshold=88,
        )
        all_candidates = result["strong_candidates"] + result["needs_review"]
        groups = {(item["original_value"], item["canonical_value"]) for item in all_candidates}
        self.assertFalse(any("Mercedes-AMG" in pair and pair[0] == "Mercedes" for pair in groups))
        self.assertFalse(any({"Unknown", "Other"} == {left, right} for left, right in groups))
        self.assertIn("M", {item["original_value"] for item in result["unmatched_values"]})

    def test_high_cardinality_candidate_generation_is_bounded_and_disclosed(self):
        values = pd.Series([f"category-{index:04}" for index in range(1000)])
        result = suggest_category_mappings(values, column="category", max_unique_values=40)
        self.assertEqual(result["unique_count"], 1000)
        self.assertEqual(result["considered_unique_count"], 40)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(result["candidate_pairs_evaluated"], result["max_candidate_pairs"])
        self.assertEqual(result["unmatched_unique_count"], 1000)
        self.assertLessEqual(len(result["unmatched_values"]), 100)

    def test_threshold_is_validated_and_short_or_ambiguous_categories_remain_unmatched(self):
        values = pd.Series(["Male", "M", "Unknown", "Other"])
        result = suggest_category_mappings(values, column="sex", similarity_threshold=90)
        self.assertEqual(len(result["strong_candidates"]), 0)
        self.assertEqual(len(result["needs_review"]), 0)
        self.assertEqual({item["original_value"] for item in result["unmatched_values"]}, set(values))
        with self.assertRaisesRegex(ValueError, "similarity_threshold"):
            suggest_category_mappings(values, column="sex", similarity_threshold=101)

    def test_only_approved_mappings_apply_and_unmatched_values_stay_unchanged(self):
        series = pd.Series(["acme", "ACME", "Other", None])
        mappings = [
            {"column": "brand", "original_value": "acme", "canonical_value": "Acme", "mapping_method": "fuzzy", "approval_status": "approved"},
            {"column": "brand", "original_value": "ACME", "canonical_value": "Acme", "mapping_method": "manual", "approval_status": "pending"},
        ]
        result = apply_approved_mappings(series, mappings)
        self.assertEqual(result.iloc[:3].tolist(), ["Acme", "ACME", "Other"])
        self.assertTrue(pd.isna(result.iloc[3]))
        with self.assertRaisesRegex(ValueError, "approved"):
            apply_approved_mappings(series, [{**mappings[0], "approval_status": "pending"}])

    def test_json_and_csv_dictionary_round_trip_validates_and_exports_approved_rules(self):
        mappings = [
            {"column": "brand", "original_value": "acme", "canonical_value": "Acme", "mapping_method": "manual", "approval_status": "approved"},
            {"column": "brand", "original_value": "Acme", "canonical_value": "Acme", "mapping_method": "identity", "approval_status": "pending"},
        ]
        payload = export_mapping_dictionary(mappings)
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(len(payload["mappings"]), 1)
        self.assertEqual(parse_mapping_json(json.dumps(payload)), payload)
        csv_payload = export_mapping_csv(mappings)
        parsed_csv = parse_mapping_csv(csv_payload)
        self.assertEqual(parsed_csv["mappings"][0]["canonical_value"], "Acme")
        self.assertEqual(validate_mapping_dictionary(payload), payload)
        domain_payload = export_mapping_dictionary(mappings, domain="vehicle_manufacturer")
        self.assertEqual(parse_mapping_json(json.dumps(domain_payload))["domain"], "vehicle_manufacturer")
        domain_csv = export_mapping_csv(mappings, domain="vehicle_manufacturer")
        self.assertEqual(parse_mapping_csv(domain_csv)["domain"], "vehicle_manufacturer")

    def test_invalid_dictionary_version_and_conflicting_sources_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "format_version"):
            validate_mapping_dictionary({"format_version": 99, "mappings": []})
        conflicting = {
            "format_version": 1,
            "mappings": [
                {"column": "x", "original_value": "a", "canonical_value": "A", "mapping_method": "manual", "approval_status": "approved"},
                {"column": "x", "original_value": "a", "canonical_value": "B", "mapping_method": "manual", "approval_status": "approved"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "conflicting"):
            validate_mapping_dictionary(conflicting)


if __name__ == "__main__":
    unittest.main()
