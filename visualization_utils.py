from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go


BEFORE_COLOR = "#64748B"
AFTER_COLOR = "#167D76"
DIFFERENCE_COLORS = "RdBu_r"


def _numeric_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return values[np.isfinite(values)]


def _plot_sample(values: np.ndarray, max_points: int, seed: int = 42) -> tuple[np.ndarray, bool]:
    if len(values) <= max_points:
        return values, False
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.choice(len(values), size=max_points, replace=False))
    return values[positions], True


def _histogram_edges(values: np.ndarray, bins: int) -> np.ndarray:
    if values.size == 0:
        return np.linspace(0.0, 1.0, bins + 1)
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        low, high = low - 0.5, high + 0.5
    return np.linspace(low, high, bins + 1)


def histogram_comparison_data(
    before: pd.DataFrame,
    after: pd.DataFrame,
    column: str,
    bins: int = 30,
    shared_range: bool = True,
    max_points: int = 50_000,
) -> dict[str, Any]:
    """Create comparable histogram counts; only the plotted values are sampled."""
    if bins < 1 or max_points < 1:
        raise ValueError("bins and max_points must be positive")
    before_full, after_full = _numeric_values(before, column), _numeric_values(after, column)
    before_plot, sampled_before = _plot_sample(before_full, max_points, 42)
    after_plot, sampled_after = _plot_sample(after_full, max_points, 43)

    if shared_range:
        all_values = np.concatenate([before_full, after_full])
        edges = _histogram_edges(all_values, bins)
        before_counts = np.histogram(before_plot, bins=edges)[0]
        after_counts = np.histogram(after_plot, bins=edges)[0]
        return {
            "edges": edges.tolist(),
            "before_edges": edges.tolist(),
            "after_edges": edges.tolist(),
            "before_counts": before_counts.tolist(),
            "after_counts": after_counts.tolist(),
            "sampled_before": sampled_before,
            "sampled_after": sampled_after,
            "full_count_before": len(before_full),
            "full_count_after": len(after_full),
            "shared_range": True,
        }

    before_edges, after_edges = _histogram_edges(before_full, bins), _histogram_edges(after_full, bins)
    return {
        "edges": None,
        "before_edges": before_edges.tolist(),
        "after_edges": after_edges.tolist(),
        "before_counts": np.histogram(before_plot, bins=before_edges)[0].tolist(),
        "after_counts": np.histogram(after_plot, bins=after_edges)[0].tolist(),
        "sampled_before": sampled_before,
        "sampled_after": sampled_after,
        "full_count_before": len(before_full),
        "full_count_after": len(after_full),
        "shared_range": False,
    }


def histogram_figure(edges: list[float], counts: list[int], title: str, color: str, y_max: int) -> go.Figure:
    left = np.asarray(edges[:-1], dtype=float)
    right = np.asarray(edges[1:], dtype=float)
    centers = (left + right) / 2
    widths = right - left
    figure = go.Figure(go.Bar(
        x=centers,
        y=counts,
        width=widths,
        marker_color=color,
        customdata=np.column_stack([left, right]),
        hovertemplate="Väli %{customdata[0]:.4g}–%{customdata[1]:.4g}<br>Havaintoja %{y}<extra></extra>",
    ))
    figure.update_layout(title=title, xaxis_title="Arvo", yaxis_title="Havaintojen määrä", height=380, margin=dict(t=55, b=45))
    figure.update_yaxes(range=[0, max(1, y_max)])
    if len(edges) > 1:
        figure.update_xaxes(range=[edges[0], edges[-1]])
    return figure


def categorical_comparison_data(
    before: pd.DataFrame,
    after: pd.DataFrame,
    column: str,
    top_n: int = 20,
) -> dict[str, Any]:
    """Count categories in full data, retaining original frequency order and adding new values."""
    if top_n < 1:
        raise ValueError("top_n must be positive")

    def counts(frame: pd.DataFrame) -> pd.Series:
        return frame[column].astype("string").fillna("(puuttuva)").value_counts(dropna=False)

    before_counts, after_counts = counts(before), counts(after)
    ordered_before = before_counts.sort_values(ascending=False, kind="stable").index.tolist()
    new_categories = [value for value in after_counts.sort_values(ascending=False, kind="stable").index if value not in before_counts]
    categories = (ordered_before + new_categories)[:top_n]
    return {
        "categories": [str(value) for value in categories],
        "before_counts": [int(before_counts.get(value, 0)) for value in categories],
        "after_counts": [int(after_counts.get(value, 0)) for value in categories],
        "total_before": len(before),
        "total_after": len(after),
        "truncated": len(ordered_before) + len(new_categories) > top_n,
    }


def categorical_figure(categories: list[str], counts: list[int], title: str, color: str, x_max: int) -> go.Figure:
    figure = go.Figure(go.Bar(
        x=counts,
        y=categories,
        orientation="h",
        marker_color=color,
        hovertemplate="%{y}<br>Havaintoja %{x}<extra></extra>",
    ))
    figure.update_layout(title=title, xaxis_title="Havaintojen määrä", yaxis_title="Luokka", height=max(350, min(650, 30 * len(categories) + 130)), margin=dict(l=150, t=55, b=45))
    figure.update_xaxes(range=[0, max(1, x_max)])
    figure.update_yaxes(autorange="reversed")
    return figure


def correlation_heatmap(
    matrix: pd.DataFrame,
    title: str,
    zmin: float = -1,
    zmax: float = 1,
    colorscale: str = "RdBu_r",
    zmid: float | None = 0,
) -> go.Figure:
    figure = go.Figure(go.Heatmap(
        z=matrix.to_numpy(dtype=float),
        x=matrix.columns.astype(str).tolist(),
        y=matrix.index.astype(str).tolist(),
        zmin=zmin,
        zmax=zmax,
        zmid=zmid,
        colorscale=colorscale,
        colorbar={"title": "Korrelaatio"},
        hovertemplate="X: %{x}<br>Y: %{y}<br>Arvo: %{z:.3f}<extra></extra>",
        xgap=1,
        ygap=1,
    ))
    figure.update_layout(title=title, height=max(380, min(850, 38 * len(matrix) + 160)), margin=dict(l=120, r=30, t=60, b=100))
    figure.update_xaxes(side="bottom", tickangle=-45)
    return figure


def missingness_matrix(
    frame: pd.DataFrame,
    columns: list[str] | None = None,
    max_rows: int = 1000,
) -> tuple[go.Figure, bool]:
    selected = list(columns or frame.columns)
    selected = [column for column in selected if column in frame.columns]
    missing = frame[selected].isna()
    sampled = len(missing) > max_rows
    if sampled:
        missing = missing.iloc[np.sort(np.random.default_rng(42).choice(len(missing), max_rows, replace=False))]
    matrix = missing.astype(int).T
    figure = go.Figure(go.Heatmap(
        z=matrix.to_numpy(),
        x=[str(index) for index in missing.index],
        y=[str(column) for column in selected],
        zmin=0,
        zmax=1,
        colorscale=[[0, "#E7F0EF"], [1, "#D97757"]],
        showscale=False,
        hovertemplate="Rivi %{x}<br>Sarake %{y}<br>Puuttuva: %{z}<extra></extra>",
    ))
    figure.update_layout(title="Puuttuvuuden kartta (oranssi = puuttuva)", height=max(300, min(800, 30 * len(selected) + 120)), margin=dict(l=150, t=55, b=45))
    figure.update_xaxes(title="Rivin järjestys tässä aineistossa")
    return figure, sampled


def missingness_comparison_data(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    columns = list(dict.fromkeys([*map(str, before.columns), *map(str, after.columns)]))
    values = []
    for column in columns:
        before_missing = float(before[column].isna().mean() * 100) if column in before.columns and len(before) else 0.0
        after_missing = float(after[column].isna().mean() * 100) if column in after.columns and len(after) else 0.0
        values.append({
            "column": column,
            "before_missing_percent": before_missing,
            "after_missing_percent": after_missing if column in after.columns else None,
            "status": "present" if column in after.columns else "removed",
        })
    return pd.DataFrame(values)


def distribution_comparison_figures(
    before: pd.DataFrame,
    after: pd.DataFrame,
    column: str,
    kind: str = "histogram",
    bins: int = 30,
    shared_scale: bool = True,
    max_points: int = 50_000,
) -> tuple[go.Figure, go.Figure, dict[str, Any]]:
    """Build a pair of on-demand numeric distribution charts with deterministic samples."""
    if kind not in {"histogram", "density", "box", "violin"}:
        raise ValueError("kind must be histogram, density, box, or violin")
    before_full, after_full = _numeric_values(before, column), _numeric_values(after, column)
    before_plot, sampled_before = _plot_sample(before_full, max_points, 42)
    after_plot, sampled_after = _plot_sample(after_full, max_points, 43)
    max_count = 0

    if kind in {"histogram", "density"}:
        counts = histogram_comparison_data(before, after, column, bins, shared_scale, max_points)
        before_edges = np.asarray(counts["before_edges"], dtype=float)
        after_edges = np.asarray(counts["after_edges"], dtype=float)
        before_counts = np.asarray(counts["before_counts"], dtype=float)
        after_counts = np.asarray(counts["after_counts"], dtype=float)
        max_count = int(max(before_counts.max(initial=0), after_counts.max(initial=0)))

        def histogram_figure(edges: np.ndarray, values: np.ndarray, title: str, color: str) -> go.Figure:
            left, right = edges[:-1], edges[1:]
            y_values = values
            y_title = "Havaintojen määrä"
            if kind == "density":
                sample_size = len(before_plot) if title.startswith("ENNEN") else len(after_plot)
                widths = right - left
                y_values = values / np.maximum(1, sample_size) / widths
                y_title = "Tiheys (otoksesta arvioitu)"
            figure = go.Figure(go.Bar(
                x=(left + right) / 2,
                y=y_values,
                width=right - left,
                marker_color=color,
                customdata=np.column_stack([left, right]),
                hovertemplate="Väli %{customdata[0]:.4g}–%{customdata[1]:.4g}<br>Arvo %{y:.4g}<extra></extra>",
            ))
            figure.update_layout(title=title, xaxis_title=column, yaxis_title=y_title, height=380)
            if shared_scale:
                figure.update_xaxes(range=[float(before_edges[0]), float(before_edges[-1])])
            return figure

        before_figure = histogram_figure(before_edges, before_counts, f"ENNEN · {column}", BEFORE_COLOR)
        after_figure = histogram_figure(after_edges, after_counts, f"JÄLKEEN · {column}", AFTER_COLOR)
        if kind == "histogram":
            before_figure.update_yaxes(range=[0, max(1, max_count)])
            after_figure.update_yaxes(range=[0, max(1, max_count)])
        metadata = counts
    else:
        def observation_figure(values: np.ndarray, title: str, color: str) -> go.Figure:
            if kind == "box":
                trace = go.Box(y=values, name=title, marker_color=color, boxpoints="outliers", hovertemplate="Arvo %{y:.5g}<extra></extra>")
            else:
                trace = go.Violin(y=values, name=title, line_color=color, fillcolor=color, opacity=0.45, points="outliers", box_visible=True, meanline_visible=True, hovertemplate="Arvo %{y:.5g}<extra></extra>")
            figure = go.Figure(trace)
            figure.update_layout(title=title, yaxis_title=column, height=380, showlegend=False)
            return figure

        before_figure = observation_figure(before_plot, f"ENNEN · {column}", BEFORE_COLOR)
        after_figure = observation_figure(after_plot, f"JÄLKEEN · {column}", AFTER_COLOR)
        metadata = {
            "sampled_before": sampled_before,
            "sampled_after": sampled_after,
            "full_count_before": len(before_full),
            "full_count_after": len(after_full),
            "shared_range": shared_scale,
        }

    if kind in {"box", "violin"} and shared_scale:
        all_values = np.concatenate([before_full, after_full])
        if all_values.size:
            low, high = float(all_values.min()), float(all_values.max())
            padding = max((high - low) * 0.05, abs(high) * 0.01, 0.01)
            shared_y_range = [low - padding, high + padding]
            before_figure.update_yaxes(range=shared_y_range)
            after_figure.update_yaxes(range=shared_y_range)
    elif kind in {"box", "violin"}:
        for figure, values in ((before_figure, before_full), (after_figure, after_full)):
            if values.size:
                low, high = float(values.min()), float(values.max())
                padding = max((high - low) * 0.05, abs(high) * 0.01, 0.01)
                figure.update_yaxes(range=[low - padding, high + padding])

    metadata.update({"sampled_before": sampled_before, "sampled_after": sampled_after})
    return before_figure, after_figure, metadata


def datetime_comparison_data(
    before: pd.DataFrame,
    after: pd.DataFrame,
    column: str,
    interval: str = "D",
) -> dict[str, Any]:
    """Aggregate full datetime columns to aligned periods and report missing timestamps."""
    if interval not in {"D", "W", "M", "Q", "Y"}:
        raise ValueError("interval must be D, W, M, Q, or Y")

    def aggregate(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        dates = pd.to_datetime(frame[column], errors="coerce", format="mixed")
        periods = dates.dropna().dt.to_period(interval)
        counts = periods.value_counts().sort_index()
        return counts, dates

    before_counts, before_dates = aggregate(before)
    after_counts, after_dates = aggregate(after)
    all_periods = sorted(set(before_counts.index).union(after_counts.index))
    return {
        "periods": [str(period) for period in all_periods],
        "before_counts": [int(before_counts.get(period, 0)) for period in all_periods],
        "after_counts": [int(after_counts.get(period, 0)) for period in all_periods],
        "missing_before": int(before_dates.isna().sum()),
        "missing_after": int(after_dates.isna().sum()),
        "minimum_before": before_dates.min(),
        "maximum_before": before_dates.max(),
        "minimum_after": after_dates.min(),
        "maximum_after": after_dates.max(),
    }


def outlier_scatter_figure(
    frame: pd.DataFrame,
    column: str,
    outlier_positions: list[int],
    title: str,
    max_points: int = 50_000,
) -> tuple[go.Figure, bool]:
    """Plot row position against value, highlighting detected points in orange."""
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    finite_positions = np.flatnonzero(np.isfinite(values))
    outlier_set = set(outlier_positions).intersection(finite_positions.tolist())
    rng = np.random.default_rng(42)
    highlight_limit = max(1, max_points // 2)
    highlighted = np.asarray(sorted(outlier_set), dtype=int)
    if len(highlighted) > highlight_limit:
        highlighted = np.sort(rng.choice(highlighted, highlight_limit, replace=False))
    normal_positions = np.asarray([position for position in finite_positions if position not in outlier_set], dtype=int)
    normal_limit = max(0, max_points - len(highlighted))
    if len(normal_positions) > normal_limit:
        normal_positions = np.sort(rng.choice(normal_positions, normal_limit, replace=False))
    positions = np.sort(np.concatenate([normal_positions, highlighted]))
    colors = ["#D97757" if position in outlier_set else AFTER_COLOR for position in positions]
    labels = [str(frame.index[position]) for position in positions]
    figure = go.Figure(go.Scatter(
        x=positions,
        y=values[positions],
        mode="markers",
        marker={"color": colors, "size": 7, "opacity": 0.75},
        customdata=labels,
        hovertemplate="Rivijärjestys %{x}<br>Indeksi %{customdata}<br>Arvo %{y:.5g}<extra></extra>",
    ))
    figure.update_layout(title=title, xaxis_title="Rivin järjestys aktiivisessa aineistossa", yaxis_title=column, height=340)
    sampled = len(positions) < len(finite_positions)
    return figure, sampled


def _paired_numeric_points(frame: pd.DataFrame, x_column: str, y_column: str) -> tuple[np.ndarray, np.ndarray]:
    x = pd.to_numeric(frame[x_column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    y = pd.to_numeric(frame[y_column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(x) & np.isfinite(y)
    return x[valid], y[valid]


def paired_scatter_figures(
    before: pd.DataFrame,
    after: pd.DataFrame,
    x_column: str,
    y_column: str,
    shared_axes: bool = True,
    max_points: int = 5_000,
) -> tuple[go.Figure, go.Figure, dict[str, Any]]:
    """Create side-by-side scatter plots with deterministic sampling and optional shared axes."""
    before_x, before_y = _paired_numeric_points(before, x_column, y_column)
    after_x, after_y = _paired_numeric_points(after, x_column, y_column)

    def sample(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
        if len(x) <= max_points:
            return x, y, False
        positions = np.sort(np.random.default_rng(seed).choice(len(x), max_points, replace=False))
        return x[positions], y[positions], True

    before_x_plot, before_y_plot, sampled_before = sample(before_x, before_y, 42)
    after_x_plot, after_y_plot, sampled_after = sample(after_x, after_y, 43)

    def figure(x: np.ndarray, y: np.ndarray, title: str, color: str) -> go.Figure:
        result = go.Figure(go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={"color": color, "size": 7, "opacity": 0.65},
            hovertemplate=f"{x_column}: %{{x:.5g}}<br>{y_column}: %{{y:.5g}}<extra></extra>",
        ))
        result.update_layout(title=title, xaxis_title=x_column, yaxis_title=y_column, height=380)
        return result

    before_figure = figure(before_x_plot, before_y_plot, "ENNEN · alkuperäinen", BEFORE_COLOR)
    after_figure = figure(after_x_plot, after_y_plot, "JÄLKEEN · käsitelty", AFTER_COLOR)
    if shared_axes:
        all_x = np.concatenate([before_x, after_x])
        all_y = np.concatenate([before_y, after_y])
        if all_x.size:
            x_padding = max((float(all_x.max()) - float(all_x.min())) * 0.05, 0.01)
            y_padding = max((float(all_y.max()) - float(all_y.min())) * 0.05, 0.01)
            x_range = [float(all_x.min()) - x_padding, float(all_x.max()) + x_padding]
            y_range = [float(all_y.min()) - y_padding, float(all_y.max()) + y_padding]
            before_figure.update_xaxes(range=x_range)
            after_figure.update_xaxes(range=x_range)
            before_figure.update_yaxes(range=y_range)
            after_figure.update_yaxes(range=y_range)
    return before_figure, after_figure, {
        "sampled_before": sampled_before,
        "sampled_after": sampled_after,
        "full_count_before": len(before_x),
        "full_count_after": len(after_x),
        "shared_axes": shared_axes,
    }


def paired_grouped_box_figures(
    before: pd.DataFrame,
    after: pd.DataFrame,
    category_column: str,
    numeric_column: str,
    top_n: int = 15,
    max_points_per_category: int = 5_000,
    shared_y_axis: bool = True,
) -> tuple[go.Figure, go.Figure, dict[str, Any]]:
    """Build aligned grouped box plots in original category-frequency order."""
    category_data = categorical_comparison_data(before, after, category_column, top_n)
    categories = category_data["categories"]
    before_values = _numeric_values(before, numeric_column)
    after_values = _numeric_values(after, numeric_column)
    shared_values = np.concatenate([before_values, after_values])

    def make_figure(frame: pd.DataFrame, title: str, color: str, seed: int) -> tuple[go.Figure, bool]:
        groups = frame[category_column].astype("string").fillna("(puuttuva)")
        numeric = pd.to_numeric(frame[numeric_column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        result = go.Figure()
        sampled = False
        for category_index, category in enumerate(categories):
            values = numeric[(groups.to_numpy() == category) & np.isfinite(numeric)]
            if len(values) > max_points_per_category:
                values = values[np.sort(np.random.default_rng(seed + category_index).choice(len(values), max_points_per_category, replace=False))]
                sampled = True
            result.add_trace(go.Box(
                y=values,
                name=category,
                marker_color=color,
                boxpoints="outliers",
                hovertemplate=f"{category_column}: {category}<br>{numeric_column}: %{{y:.5g}}<extra></extra>",
            ))
        result.update_layout(title=title, xaxis_title=category_column, yaxis_title=numeric_column, height=430, showlegend=False)
        if shared_y_axis and shared_values.size:
            low, high = float(shared_values.min()), float(shared_values.max())
            padding = max((high - low) * 0.05, abs(high) * 0.01, 0.01)
            result.update_yaxes(range=[low - padding, high + padding])
        return result, sampled

    before_figure, sampled_before = make_figure(before, "ENNEN · alkuperäinen", BEFORE_COLOR, 42)
    after_figure, sampled_after = make_figure(after, "JÄLKEEN · käsitelty", AFTER_COLOR, 43)
    return before_figure, after_figure, {
        "categories": categories,
        "sampled_before": sampled_before,
        "sampled_after": sampled_after,
    }


def paired_line_figures(
    before: pd.DataFrame,
    after: pd.DataFrame,
    y_column: str,
    x_column: str | None = None,
    shared_y_axis: bool = True,
    max_points: int = 10_000,
) -> tuple[go.Figure, go.Figure, dict[str, Any]]:
    """Build line comparisons using the stable input row index or a selected datetime field."""
    def prepare(frame: pd.DataFrame) -> pd.DataFrame:
        y = pd.to_numeric(frame[y_column], errors="coerce")
        x = pd.to_datetime(frame[x_column], errors="coerce", format="mixed") if x_column else pd.Series(frame.index, index=frame.index)
        points = pd.DataFrame({"x": x, "y": y}).dropna()
        points = points[np.isfinite(points["y"].to_numpy(dtype=float))]
        return points.sort_values("x")

    before_points, after_points = prepare(before), prepare(after)
    sampled_before, sampled_after = len(before_points) > max_points, len(after_points) > max_points
    if sampled_before:
        before_points = before_points.iloc[np.sort(np.random.default_rng(42).choice(len(before_points), max_points, replace=False))].sort_values("x")
    if sampled_after:
        after_points = after_points.iloc[np.sort(np.random.default_rng(43).choice(len(after_points), max_points, replace=False))].sort_values("x")

    def figure(points: pd.DataFrame, title: str, color: str) -> go.Figure:
        result = go.Figure(go.Scatter(
            x=points["x"], y=points["y"], mode="lines+markers", line={"color": color},
            hovertemplate="X: %{x}<br>Arvo: %{y:.5g}<extra></extra>",
        ))
        result.update_layout(title=title, xaxis_title=x_column or "Alkuperäisen rivin järjestys", yaxis_title=y_column, height=380)
        return result

    before_figure = figure(before_points, "ENNEN · alkuperäinen", BEFORE_COLOR)
    after_figure = figure(after_points, "JÄLKEEN · käsitelty", AFTER_COLOR)
    if shared_y_axis:
        values = np.concatenate([before_points["y"].to_numpy(dtype=float), after_points["y"].to_numpy(dtype=float)])
        if values.size:
            low, high = float(values.min()), float(values.max())
            padding = max((high - low) * 0.05, abs(high) * 0.01, 0.01)
            value_range = [low - padding, high + padding]
            before_figure.update_yaxes(range=value_range)
            after_figure.update_yaxes(range=value_range)
    return before_figure, after_figure, {
        "sampled_before": sampled_before,
        "sampled_after": sampled_after,
        "full_count_before": len(before),
        "full_count_after": len(after),
    }
