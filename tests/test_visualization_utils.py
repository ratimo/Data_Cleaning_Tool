import unittest

import numpy as np
import pandas as pd

from visualization_utils import (
    categorical_comparison_data,
    correlation_heatmap,
    datetime_comparison_data,
    distribution_comparison_figures,
    histogram_comparison_data,
    outlier_scatter_figure,
    paired_grouped_box_figures,
    paired_scatter_figures,
)


class VisualizationTests(unittest.TestCase):
    def test_histogram_pair_uses_shared_bins_and_deterministic_sampling(self):
        before = pd.DataFrame({"value": np.arange(1000, dtype=float)})
        after = before.assign(value=before["value"] + 10)
        comparison = histogram_comparison_data(before, after, "value", bins=20, max_points=100)

        self.assertEqual(len(comparison["edges"]), 21)
        self.assertEqual(len(comparison["before_counts"]), 20)
        self.assertEqual(sum(comparison["before_counts"]), 100)
        self.assertEqual(sum(comparison["after_counts"]), 100)
        self.assertTrue(comparison["sampled_before"])
        self.assertEqual(comparison["edges"][0], 0.0)
        self.assertEqual(comparison["edges"][-1], 1009.0)

    def test_scaled_histogram_can_use_independent_ranges(self):
        before = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
        after = pd.DataFrame({"value": [-1.0, 0.0, 1.0]})
        comparison = histogram_comparison_data(before, after, "value", bins=4, shared_range=False)
        self.assertNotEqual(comparison["before_edges"], comparison["after_edges"])

    def test_category_order_uses_original_frequency_and_includes_new_categories(self):
        before = pd.DataFrame({"group": ["b", "a", "b", None]})
        after = pd.DataFrame({"group": ["b", "c", "b", "c"]})
        comparison = categorical_comparison_data(before, after, "group", top_n=4)

        self.assertEqual(comparison["categories"], ["b", "a", "(puuttuva)", "c"])
        self.assertEqual(comparison["before_counts"][:3], [2, 1, 1])
        self.assertEqual(comparison["after_counts"], [2, 0, 0, 2])

    def test_distribution_figures_use_samples_and_shared_box_plot_axes(self):
        before = pd.DataFrame({"value": np.arange(1000, dtype=float)})
        after = pd.DataFrame({"value": np.arange(1000, dtype=float) + 5})
        before_figure, after_figure, metadata = distribution_comparison_figures(
            before, after, "value", kind="box", max_points=50, shared_scale=True
        )
        self.assertEqual(len(before_figure.data[0].y), 50)
        self.assertEqual(len(after_figure.data[0].y), 50)
        self.assertEqual(before_figure.layout.yaxis.range, after_figure.layout.yaxis.range)
        self.assertTrue(metadata["sampled_before"])

    def test_datetime_comparison_keeps_shared_periods_and_reports_missing(self):
        before = pd.DataFrame({"when": ["2024-01-01", "2024-01-01", None, "2024-02-01"]})
        after = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-01"])})
        comparison = datetime_comparison_data(before, after, "when", interval="M")
        self.assertEqual(comparison["periods"], ["2024-01", "2024-02"])
        self.assertEqual(comparison["before_counts"], [2, 1])
        self.assertEqual(comparison["after_counts"], [1, 2])
        self.assertEqual(comparison["missing_before"], 1)
        self.assertEqual(comparison["missing_after"], 0)

    def test_outlier_scatter_highlights_the_detected_position(self):
        frame = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0]})
        figure, sampled = outlier_scatter_figure(frame, "value", [3], "Outliers")
        self.assertFalse(sampled)
        self.assertEqual(list(figure.data[0].x), [0, 1, 2, 3])
        self.assertEqual(list(figure.data[0].marker.color), ["#167D76", "#167D76", "#167D76", "#D97757"])

    def test_scatter_pair_samples_deterministically_and_shares_axes(self):
        before = pd.DataFrame({"x": np.arange(100), "y": np.arange(100) * 2})
        after = before.assign(y=before["y"] + 5)
        before_fig, after_fig, metadata = paired_scatter_figures(before, after, "x", "y", max_points=10)
        self.assertEqual(len(before_fig.data[0].x), 10)
        self.assertEqual(len(after_fig.data[0].x), 10)
        self.assertEqual(before_fig.layout.xaxis.range, after_fig.layout.xaxis.range)
        self.assertTrue(metadata["sampled_before"])

    def test_grouped_box_plots_keep_original_category_order(self):
        before = pd.DataFrame({"group": ["b", "a", "b", "a"], "value": [1, 2, 3, 4]})
        after = pd.DataFrame({"group": ["b", "c", "b", "c"], "value": [2, 3, 4, 5]})
        before_fig, after_fig, _ = paired_grouped_box_figures(before, after, "group", "value", top_n=3)
        self.assertEqual([trace.name for trace in before_fig.data], ["b", "a", "c"])
        self.assertEqual([trace.name for trace in after_fig.data], ["b", "a", "c"])

    def test_correlation_heatmap_has_hover_tooltips_and_fixed_scale(self):
        matrix = pd.DataFrame([[1.0, -0.25], [-0.25, 1.0]], index=["x", "y"], columns=["x", "y"])
        figure = correlation_heatmap(matrix, "correlation", zmin=-1, zmax=1)
        self.assertEqual(figure.data[0].zmin, -1)
        self.assertEqual(figure.data[0].zmax, 1)
        self.assertIn("%{z:.3f}", figure.data[0].hovertemplate)


if __name__ == "__main__":
    unittest.main()
