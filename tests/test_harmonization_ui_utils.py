import unittest

import pandas as pd

from harmonization_ui_utils import category_frequencies, comparison_table, unique_count_from_frequencies


class HarmonizationUIUtilsTests(unittest.TestCase):
    def test_frequencies_use_every_row_and_keep_missing_values(self):
        counts = category_frequencies(pd.Series(["A", "A", "B", None]))
        self.assertEqual(int(counts.loc["A"]), 2)
        self.assertEqual(int(counts.loc["B"]), 1)
        self.assertEqual(int(counts[counts.index.isna()].iloc[0]), 1)
        self.assertEqual(unique_count_from_frequencies(counts), 2)

    def test_before_after_comparison_preserves_missing_and_full_counts(self):
        before = category_frequencies(pd.Series(["A", "A", "B", None]))
        after = category_frequencies(pd.Series(["A", "C", None, None]))
        table = comparison_table(before, after, limit=20)
        values = {(row.category, row.version): row.count for row in table.itertuples(index=False)}
        self.assertEqual(values[("A", "Before")], 2)
        self.assertEqual(values[("A", "After")], 1)
        self.assertEqual(values[("(Missing)", "Before")], 1)
        self.assertEqual(values[("(Missing)", "After")], 2)

    def test_same_display_text_for_different_types_is_disambiguated(self):
        before = category_frequencies(pd.Series([1, "1"], dtype=object))
        table = comparison_table(before, before, limit=20)
        labels = set(table["category"])
        self.assertEqual(len(labels), 2)
        self.assertTrue(any("int" in label for label in labels))
        self.assertTrue(any("str" in label for label in labels))

    def test_empty_frequency_tables_are_safe(self):
        counts = category_frequencies(pd.Series(dtype=object))
        self.assertEqual(unique_count_from_frequencies(counts), 0)
        self.assertTrue(comparison_table(counts, counts).empty)


if __name__ == "__main__":
    unittest.main()
