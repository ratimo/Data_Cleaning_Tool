from __future__ import annotations

import json
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.tree import plot_tree

from metric_explanations import render_metric_explanation_panel
from ml_model_advisor import (
    CLASSIFICATION,
    MODEL_GUIDES,
    REGRESSION,
    assess_dataset_suitability,
    infer_problem_type,
    recommend_algorithms,
)
from ml_model_evaluation import (
    METRIC_EXPLANATIONS,
    analyze_generalization,
    cross_validated_predictions,
    evaluate_final_test,
    learning_curve_data,
    model_interpretation,
    permutation_feature_importance,
)
from ml_model_training import (
    MAX_MODELS_PER_RUN,
    MAX_SEARCH_BUDGET,
    available_primary_metrics,
    build_experiment_manifest,
    model_leaderboard,
    train_candidates,
    tune_model,
)
from sidebar_utils import show_sidebar_info


STEPS = [
    "1. Ongelman määrittely",
    "2. Mallisuositukset ja koulutus",
    "3. Validointi ja diagnostiikka",
    "4. Säätö ja tulkinta",
]
TASK_LABELS = {CLASSIFICATION: "Luokittelu", REGRESSION: "Regressio"}
STRATEGY_LABELS = {
    "stratified": "Ositettu satunnaisjako + Stratified K-fold",
    "kfold": "Satunnainen holdout + K-fold",
    "group": "Ryhmäkohtainen jako + Group K-fold",
    "time_series": "Aikajärjestyksen säilyttävä jako + TimeSeriesSplit",
}

MODEL_PARAMETER_DEFAULTS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"C": 1.0, "penalty": "l2", "class_weight": None, "max_iter": 1_000},
    "decision_tree_classifier": {"max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 2, "criterion": "gini", "class_weight": None},
    "random_forest_classifier": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
    "gradient_boosting_classifier": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0},
    "hist_gradient_boosting_classifier": {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20},
    "support_vector_classifier": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
    "k_nearest_neighbors_classifier": {"n_neighbors": 5, "weights": "uniform", "p": 2},
    "gaussian_naive_bayes": {"var_smoothing": 1e-9},
    "linear_regression": {"fit_intercept": True},
    "ridge_regression": {"alpha": 1.0, "fit_intercept": True},
    "lasso_regression": {"alpha": 1.0, "max_iter": 2_000, "fit_intercept": True},
    "decision_tree_regressor": {"max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 2, "criterion": "squared_error"},
    "random_forest_regressor": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting_regressor": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0},
    "hist_gradient_boosting_regressor": {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20},
}

PARAMETER_CHOICES: dict[tuple[str, str], list[Any]] = {
    ("logistic_regression", "penalty"): ["l1", "l2"],
    ("logistic_regression", "class_weight"): [None, "balanced"],
    ("decision_tree_classifier", "criterion"): ["gini", "entropy", "log_loss"],
    ("decision_tree_classifier", "class_weight"): [None, "balanced"],
    ("random_forest_classifier", "max_features"): ["sqrt", "log2", 1.0],
    ("random_forest_classifier", "class_weight"): [None, "balanced"],
    ("support_vector_classifier", "kernel"): ["linear", "rbf"],
    ("support_vector_classifier", "gamma"): ["scale", "auto"],
    ("support_vector_classifier", "class_weight"): [None, "balanced"],
    ("k_nearest_neighbors_classifier", "weights"): ["uniform", "distance"],
    ("k_nearest_neighbors_classifier", "p"): [1, 2],
    ("decision_tree_regressor", "criterion"): ["squared_error", "absolute_error", "friedman_mse"],
    ("random_forest_regressor", "max_features"): ["sqrt", "log2", 1.0],
}

SEARCH_CHOICES: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {"model__C": [0.1, 0.3, 1.0, 3.0, 10.0]},
    "decision_tree_classifier": {"model__max_depth": [2, 4, 6, 10], "model__min_samples_leaf": [1, 2, 4, 8]},
    "random_forest_classifier": {"model__n_estimators": [50, 100, 200], "model__max_depth": [4, 8, 12, None]},
    "gradient_boosting_classifier": {"model__learning_rate": [0.03, 0.1, 0.2], "model__n_estimators": [50, 100, 200], "model__max_depth": [1, 3, 5]},
    "hist_gradient_boosting_classifier": {"model__learning_rate": [0.03, 0.1, 0.2], "model__max_iter": [50, 100, 200], "model__max_leaf_nodes": [15, 31, 63]},
    "support_vector_classifier": {"model__C": [0.1, 1.0, 10.0], "model__kernel": ["linear", "rbf"]},
    "k_nearest_neighbors_classifier": {"model__n_neighbors": [3, 5, 9, 15], "model__weights": ["uniform", "distance"]},
    "gaussian_naive_bayes": {"model__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]},
    "linear_regression": {"model__fit_intercept": [True, False]},
    "ridge_regression": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "lasso_regression": {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]},
    "decision_tree_regressor": {"model__max_depth": [2, 4, 6, 10], "model__min_samples_leaf": [1, 2, 4, 8]},
    "random_forest_regressor": {"model__n_estimators": [50, 100, 200], "model__max_depth": [4, 8, 12, None]},
    "gradient_boosting_regressor": {"model__learning_rate": [0.03, 0.1, 0.2], "model__n_estimators": [50, 100, 200], "model__max_depth": [1, 3, 5]},
    "hist_gradient_boosting_regressor": {"model__learning_rate": [0.03, 0.1, 0.2], "model__max_iter": [50, 100, 200], "model__max_leaf_nodes": [15, 31, 63]},
}


def _dataset_signature(frame: pd.DataFrame) -> tuple[Any, ...]:
    return (
        st.session_state.get("upload_fingerprint"),
        st.session_state.get("dataset_revision", 0),
        tuple(map(str, frame.columns)),
        frame.shape,
    )


def _source_identity(signature: tuple[Any, ...]) -> Any:
    fingerprint = signature[0]
    if fingerprint is not None:
        return str(fingerprint)
    return ("schema-only", signature[2], signature[3])


def _reset_for_new_dataset(signature: tuple[Any, ...]) -> None:
    previous_signature = st.session_state.get("ml_studio_dataset_signature")
    if previous_signature == signature:
        return
    existing_lock = st.session_state.get("ml_studio_final_test_source_fingerprint")
    preserve_lock = (
        existing_lock is not None
        and previous_signature is not None
        and _source_identity(previous_signature) == _source_identity(signature)
    )
    for key in list(st.session_state):
        if key.startswith("studio_") or key.startswith("ml_studio_"):
            if preserve_lock and key == "ml_studio_final_test_source_fingerprint":
                continue
            st.session_state.pop(key, None)
    st.session_state.pop("_studio_previous_target", None)
    st.session_state["ml_studio_dataset_signature"] = signature


def _read_model_parameters(model_key: str) -> dict[str, Any]:
    values = {}
    for name, default in MODEL_PARAMETER_DEFAULTS[model_key].items():
        value = st.session_state.get(f"studio_param_{model_key}_{name}", default)
        values[name] = value
    return values


def _render_model_parameter_controls(model_key: str) -> dict[str, Any]:
    guide = MODEL_GUIDES[model_key]
    with st.expander(f"{guide['name']} · hyperparametrit", expanded=False):
        st.write(guide["definition"])
        st.caption(f"Edut: {guide['advantages']} Rajoitteet: {guide['limitations']}")
        parameters = {}
        explanations = {item["name"]: item["interpretation"] for item in guide["hyperparameters"]}
        for name, default in MODEL_PARAMETER_DEFAULTS[model_key].items():
            widget_key = f"studio_param_{model_key}_{name}"
            label = name
            if (model_key, name) in PARAMETER_CHOICES:
                choices = PARAMETER_CHOICES[(model_key, name)]
                if default not in choices:
                    choices = [default, *choices]
                value = st.selectbox(label, choices, index=choices.index(st.session_state.get(widget_key, default)), key=widget_key, format_func=lambda item: "Ei painotusta" if item is None else str(item))
            elif isinstance(default, bool):
                value = st.checkbox(label, value=bool(st.session_state.get(widget_key, default)), key=widget_key)
            elif isinstance(default, int):
                lower = 1 if name in {"max_depth", "n_estimators", "max_iter", "max_leaf_nodes", "n_neighbors", "min_samples_leaf"} else 2 if name == "min_samples_split" else 100
                upper = 500 if name == "n_estimators" else 5_000 if name in {"max_iter"} else 500 if name == "max_leaf_nodes" else 100 if name in {"max_depth", "min_samples_split", "min_samples_leaf", "n_neighbors"} else 10_000
                step = 50 if name == "n_estimators" else 100 if name == "max_iter" else 1
                value = st.number_input(label, min_value=lower, max_value=upper, value=int(st.session_state.get(widget_key, default)), step=step, key=widget_key)
            elif isinstance(default, float):
                minimum = 1e-12 if name == "var_smoothing" else 0.001 if name in {"C", "alpha", "learning_rate"} else 0.1
                maximum = 0.1 if name == "var_smoothing" else 100.0 if name in {"C", "alpha"} else 1.0 if name in {"subsample", "max_features"} else 0.5
                step = 1e-9 if name == "var_smoothing" else 0.01 if name in {"learning_rate", "subsample"} else 0.1 if name in {"C", "alpha"} else 0.01
                number_format = "%.2e" if name == "var_smoothing" else "%.4f"
                value = st.number_input(label, min_value=minimum, max_value=maximum, value=float(st.session_state.get(widget_key, default)), step=step, format=number_format, key=widget_key)
            else:
                continue
            parameters[name] = value
            explanation = explanations.get(name)
            if explanation:
                st.caption(explanation)
        st.caption(f"Oletusasetukset ovat lähtökohta, eivät yleispätevästi optimaalisia. Yleinen virhe: {guide['common_mistakes']}")
    return parameters or _read_model_parameters(model_key)


def _render_metric_values(metrics: dict[str, Any], task: str, *, prefix: str) -> None:
    keys = [
        ["accuracy", "precision", "recall", "f1", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy", "roc_auc", "pr_auc", "log_loss"]
        if task == CLASSIFICATION else ["mae", "mse", "rmse", "r2", "median_absolute_error", "mape"]
    ][0]
    columns = st.columns(3)
    rendered = 0
    for key in keys:
        value = metrics.get(key)
        if value is None or not np.isfinite(value):
            continue
        label = METRIC_EXPLANATIONS[key]["name"] if key in METRIC_EXPLANATIONS else key
        columns[rendered % len(columns)].metric(label, f"{value:.4f}")
        rendered += 1
    if metrics.get("metric_notes"):
        for note in metrics["metric_notes"]:
            st.caption(note)
    if task == CLASSIFICATION and metrics.get("per_class_metrics"):
        st.markdown("**Luokkakohtaiset tulokset**")
        st.dataframe(pd.DataFrame(metrics["per_class_metrics"]), width="stretch", hide_index=True)
    if task == CLASSIFICATION and metrics.get("majority_accuracy_baseline") is not None:
        st.info(
            f"Enemmistöluokan baseline olisi accuracy-metriikalla {metrics['majority_accuracy_baseline']:.3f}. "
            "Vertaa luokkakohtaisia recall-arvoja ja PR-AUC:tä; pelkkä accuracy voi peittää harvinaisen luokan ohitukset."
        )


def _render_classification_diagnostics(validation: dict[str, Any], positive_label: Any) -> None:
    metrics = validation["metrics"]
    labels = metrics["class_labels"]
    matrix = np.asarray(metrics["confusion_matrix"])
    heatmap = go.Figure(data=go.Heatmap(z=matrix, x=labels, y=labels, colorscale="Blues", text=matrix, texttemplate="%{text}"))
    heatmap.update_layout(title="Confusion matrix · rivit = toteuma, sarakkeet = ennuste", xaxis_title="Ennustettu luokka", yaxis_title="Todellinen luokka")
    st.plotly_chart(heatmap, width="stretch")

    probabilities = validation.get("y_proba")
    decision_scores = validation.get("y_score")
    classes = validation.get("classes") or []
    y_true = validation["y_true"]
    ranking_values = probabilities if probabilities is not None else decision_scores
    if ranking_values is not None and len(classes) >= 2:
        roc_figure = go.Figure()
        pr_figure = go.Figure()
        shown = classes[:10]
        if len(classes) == 2:
            chosen = positive_label if positive_label in classes else classes[-1]
            index = classes.index(chosen)
            truth = (y_true == chosen).astype(int)
            if decision_scores is not None and probabilities is None:
                ranking = decision_scores[:, index]
            else:
                ranking = ranking_values[:, index]
            if len(np.unique(truth)) == 2:
                fpr, tpr, _ = roc_curve(truth, ranking)
                precision, recall, _ = precision_recall_curve(truth, ranking)
                roc_figure.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Positiivinen: {chosen}"))
                pr_figure.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"Positiivinen: {chosen}"))
        else:
            for index, label in enumerate(shown):
                truth = (y_true == label).astype(int)
                if len(np.unique(truth)) < 2:
                    continue
                fpr, tpr, _ = roc_curve(truth, ranking_values[:, index])
                precision, recall, _ = precision_recall_curve(truth, ranking_values[:, index])
                roc_figure.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=str(label)))
                pr_figure.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=str(label)))
        if roc_figure.data:
            roc_figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Satunnaisviite", line={"dash": "dash"}))
            roc_figure.update_layout(title="ROC-käyrä(t) · luokkakohtainen one-vs-rest", xaxis_title="False positive rate", yaxis_title="True positive rate")
            pr_figure.update_layout(title="Precision–Recall-käyrä(t)", xaxis_title="Recall", yaxis_title="Precision")
            left, right = st.columns(2)
            left.plotly_chart(roc_figure, width="stretch")
            right.plotly_chart(pr_figure, width="stretch")
            if len(classes) > 10:
                st.caption("Käyrissä näytetään enintään 10 luokkaa luettavuuden vuoksi.")
        if probabilities is not None:
            max_probability = probabilities.max(axis=1)
            distribution = go.Figure(go.Histogram(x=max_probability, nbinsx=20, name="Ennusteen suurin luokkatodennäköisyys"))
            distribution.update_layout(title="Ennustetun luokan varmuusjakauma", xaxis_title="Suurin luokkatodennäköisyys", yaxis_title="Rivimäärä")
            st.plotly_chart(distribution, width="stretch")
        else:
            st.caption("Tämä malli tuottaa päätöspisteet mutta ei kalibroituja todennäköisyyksiä; log loss ja todennäköisyysjakauma eivät ole saatavilla.")
    else:
        st.info("ROC- ja PR-kaaviot vaativat todennäköisyys-/ranking-pisteet sekä riittävästi luokkien validointiesimerkkejä.")


def _render_regression_diagnostics(validation: dict[str, Any]) -> None:
    actual = np.asarray(validation["y_true"], dtype=float)
    predicted = np.asarray(validation["y_pred"], dtype=float)
    residuals = actual - predicted
    chart = go.Figure()
    chart.add_trace(go.Scatter(x=actual, y=predicted, mode="markers", name="CV-ennusteet"))
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    chart.add_trace(go.Scatter(x=[lower, upper], y=[lower, upper], mode="lines", name="Täydellinen ennuste", line={"dash": "dash"}))
    chart.update_layout(title="Toteuma vs. ennuste", xaxis_title="Toteuma", yaxis_title="Ennuste")
    left, right = st.columns(2)
    left.plotly_chart(chart, width="stretch")
    residual_chart = go.Figure(go.Histogram(x=residuals, nbinsx=25, name="Residuaali"))
    residual_chart.update_layout(title="Residuaalijakauma · toteuma − ennuste", xaxis_title="Residuaali", yaxis_title="Rivimäärä")
    right.plotly_chart(residual_chart, width="stretch")
    residual_scatter = go.Figure(go.Scatter(x=predicted, y=residuals, mode="markers", name="Residuaalit"))
    residual_scatter.add_hline(y=0, line_dash="dash")
    residual_scatter.update_layout(title="Residuaalit vs. ennuste", xaxis_title="Ennuste", yaxis_title="Residuaali")
    st.plotly_chart(residual_scatter, width="stretch")
    error_chart = go.Figure(go.Histogram(x=np.abs(residuals), nbinsx=25, name="Absoluuttinen virhe"))
    error_chart.update_layout(title="Absoluuttinen ennustevirhe", xaxis_title="|toteuma − ennuste|", yaxis_title="Rivimäärä")
    st.plotly_chart(error_chart, width="stretch")
    st.caption("Residuaalien satunnainen, nollan ympärille keskittyvä kuvio voi sopia mallin oletuksiin; kaaret, suppilot ja ryhmittymät voivat paljastaa epälineaarisuutta, heteroskedastisuutta tai alaryhmiä. Tämä on diagnostinen vihje, ei yksin mallin hyväksymistesti.")


def _render_leaderboard(experiment: dict[str, Any]) -> None:
    st.markdown(f"**Ensisijainen validointimittari:** `{experiment['primary_metric']}` · {'suurempi' if experiment['higher_is_better'] else 'pienempi'} on parempi.")
    sort_options = {
        "CV-keskiarvo": "cv_mean",
        "CV-hajonta": "cv_std",
        "Yleistämisero": "generalization_gap",
        "Koulutusaika": "training_time_seconds",
    }
    sorting = st.selectbox("Järjestä leaderboard", list(sort_options), key="studio_sort_by")
    table = model_leaderboard(experiment, sort_by=sort_options[sorting])
    st.dataframe(table, width="stretch", hide_index=True)
    manifest = build_experiment_manifest(
        experiment,
        dataset_fingerprint=st.session_state.get("upload_fingerprint"),
    )
    st.download_button(
        "Lataa toistettava kokeiluasetus (JSON, ei rivejä tai mallia)",
        data=json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        file_name="ml-kokeilu.json",
        mime="application/json",
        key="studio_download_manifest",
    )
    baseline = experiment["baseline"]
    st.metric("Yksinkertaisen baseline-mallin CV-keskiarvo", f"{baseline['mean']:.4f}", help="DummyClassifier / DummyRegressor käyttää vain koulutusfoldien jakaumaa tai keskiarvoa.")
    st.caption("Järjestys perustuu valittuun CV-mittariin, ei koulutustarkkuuteen. Tarkastele fold-hajontaa, yleistämiseron merkkiä, laskenta-aikaa, tulkittavuutta ja käyttökustannusta.")


def _render_problem_definition(frame: pd.DataFrame) -> tuple[Any, list[Any], str | None, Any | None, dict[str, Any] | None]:
    previous = st.session_state.get("ml_studio_problem") or {}
    restore_fields = {
        "studio_target": "target", "studio_task": "task", "studio_strategy": "strategy",
        "studio_group_column": "group_column", "studio_order_by": "order_by", "studio_features": "features",
        "studio_test_size": "test_size", "studio_cv_folds": "cv_folds", "studio_random_state": "random_state",
        "studio_gap_enabled": "gap_enabled", "studio_gap_tolerance": "gap_tolerance",
        "studio_primary_metric": "primary_metric", "studio_interpretability": "interpretability",
        "studio_speed": "training_speed", "studio_nonlinear": "nonlinear_choice",
        "studio_compute": "computational_constraints",
        "studio_high_cardinality_threshold": "high_cardinality_threshold",
        "studio_imbalance_threshold": "imbalance_threshold",
    }
    for widget_key, saved_field in restore_fields.items():
        if widget_key not in st.session_state and saved_field in previous:
            st.session_state[widget_key] = previous[saved_field]
    st.subheader("Kohde, piirteet ja ennustehetki")
    target_options = [None, *frame.columns.tolist()]
    target = st.selectbox("Kohdemuuttuja", target_options, format_func=lambda value: "(Valitse kohde)" if value is None else str(value), key="studio_target")
    inference = None
    if target is not None:
        try:
            inference = infer_problem_type(frame[target])
        except (TypeError, ValueError) as error:
            st.error(f"Kohdetyypin ehdotusta ei voitu laskea: {error}")

    if inference is not None:
        st.info(f"Automaattinen ehdotus: **{TASK_LABELS[inference['suggested']]}**. {inference['reason']} Valitse tehtävä käyttötarkoituksen mukaan; ehdotuksen voi ohittaa.")
    default_task = inference["suggested"] if inference else CLASSIFICATION
    if st.session_state.get("_studio_previous_target") != target:
        st.session_state["studio_task"] = default_task
        st.session_state["_studio_previous_target"] = target
    task = st.selectbox("Ohjatun oppimisen tyyppi", [CLASSIFICATION, REGRESSION], format_func=lambda value: TASK_LABELS[value], key="studio_task")
    st.caption("Luokittelu ennustaa erillisen luokan (esim. churn kyllä/ei); regressio ennustaa jatkuvan määrän (esim. hinta tai kulutus). Numeerinen kohde voi silti olla luokkakoodi.")

    strategy_options = ["stratified", "kfold", "group", "time_series"] if task == CLASSIFICATION else ["kfold", "group", "time_series"]
    if st.session_state.get("studio_strategy") not in strategy_options:
        st.session_state["studio_strategy"] = "stratified" if task == CLASSIFICATION else "kfold"
    strategy = st.selectbox("Jako- ja validointistrategia", strategy_options, format_func=lambda value: STRATEGY_LABELS[value], key="studio_strategy")
    group_column = None
    order_by = None
    if strategy == "group":
        group_options = [None, *[column for column in frame.columns if column != target]]
        group_column = st.selectbox("Ryhmä-/entiteettisarakke", group_options, format_func=lambda value: "(Valitse ryhmä)" if value is None else str(value), key="studio_group_column")
        st.caption("Sama henkilö, asiakas, laite tai muu toistuva entiteetti pidetään yhdessä jaossa. Group K-fold ei takaa luokkatasapainoa.")
    if strategy == "time_series":
        order_options = [None, *[column for column in frame.columns if column != target]]
        order_by = st.selectbox("Aikajärjestyksen sarake (valinnainen)", order_options, format_func=lambda value: "Nykyinen rivijärjestys" if value is None else str(value), key="studio_order_by")
        st.warning("Aikasarjajako ei sekoita rivejä. Jos aikakenttää ei valita, nykyisen rivijärjestyksen oletetaan jo olevan ajallinen.")

    excluded = {target, group_column, order_by}
    supported_defaults = [
        column for column in frame.columns
        if column not in excluded and (
            pd.api.types.is_numeric_dtype(frame[column])
            or pd.api.types.is_bool_dtype(frame[column])
            or pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        )
    ]
    if "studio_features" not in st.session_state:
        st.session_state["studio_features"] = supported_defaults
    else:
        st.session_state["studio_features"] = [column for column in st.session_state["studio_features"] if column in supported_defaults]
    features = st.multiselect("Syötepiirteet (kohdetta ei sisällytetä automaattisesti)", supported_defaults, key="studio_features")
    unsupported = [column for column in frame.columns if column not in excluded and column not in supported_defaults]
    if unsupported:
        st.caption("Datetime- tai muut ei-tuetut sarakkeet jätetään oletusvalinnasta pois; muunna ne perustellusti ennen käyttämistä: " + ", ".join(map(str, unsupported)))

    threshold_controls = st.columns(2)
    high_cardinality_threshold = threshold_controls[0].number_input("Korkeakardinaliteetin raja (uniikkeja arvoja)", min_value=2, max_value=1_000, value=50, step=1, key="studio_high_cardinality_threshold")
    imbalance_threshold = threshold_controls[1].slider("Epätasapainon tarkasteluraja · pienimmän luokan osuus", 0.01, 0.49, 0.10, 0.01, key="studio_imbalance_threshold")

    split_controls = st.columns(4)
    test_size = split_controls[0].slider("Lopullisen testijoukon osuus", 0.1, 0.4, 0.2, 0.05, key="studio_test_size")
    cv_folds = split_controls[1].selectbox("CV-foldien määrä", [2, 3, 4, 5], index=1, key="studio_cv_folds")
    random_state = split_controls[2].number_input("Satunnaissiemen", min_value=0, max_value=2_147_483_647, value=42, step=1, key="studio_random_state")
    gap_enabled = split_controls[3].checkbox("Käytä omaa ero-rajaa", value=False, key="studio_gap_enabled")
    gap_tolerance = st.number_input("Yleistämiseron tarkasteluraja (käyttäjän asettama)", min_value=0.0, max_value=1.0, value=0.1, step=0.01, key="studio_gap_tolerance") if gap_enabled else None

    class_count = int(frame[target].dropna().nunique()) if target is not None else None
    metrics = available_primary_metrics(task, class_count)
    default_metric = "balanced_accuracy" if task == CLASSIFICATION else "mae"
    if st.session_state.get("studio_primary_metric") not in metrics:
        st.session_state["studio_primary_metric"] = default_metric
    primary_metric = st.selectbox("Ensisijainen validointimittari", metrics, key="studio_primary_metric")
    st.caption("Luokittelussa accuracy voi olla harhaanjohtava epätasapainossa; regressiossa MAE/RMSE ovat kohteen mittayksikössä ja R² voi olla negatiivinen.")

    st.subheader("Mallisuositusten painotukset")
    preferences = st.columns(4)
    interpretability = preferences[0].selectbox("Tulkittavuus", ["balanced", "high", "low"], format_func=lambda value: {"balanced": "Tasapainoinen", "high": "Korkea", "low": "Matala"}[value], key="studio_interpretability")
    speed = preferences[1].selectbox("Koulutusnopeus", ["balanced", "fast", "flexible"], format_func=lambda value: {"balanced": "Tasapainoinen", "fast": "Nopea", "flexible": "Joustava"}[value], key="studio_speed")
    nonlinear = preferences[2].selectbox("Epälineaarisuuksien odotus", ["possible", "unlikely"], format_func=lambda value: {"possible": "Mahdollisia", "unlikely": "Epätodennäköisiä"}[value], key="studio_nonlinear") == "possible"
    compute = preferences[3].selectbox("Laskentarajoite", ["balanced", "tight", "flexible"], format_func=lambda value: {"balanced": "Tavallinen", "tight": "Tiukka", "flexible": "Joustava"}[value], key="studio_compute")

    if target is None:
        st.info("Valitse kohdemuuttuja, jotta sopivuuden havaintoja ja malliehdotuksia voidaan näyttää.")
        st.session_state["ml_studio_problem"] = None
        return target, features, group_column, order_by, None
    if not features:
        st.warning("Valitse vähintään yksi syötepiirre.")
        st.session_state["ml_studio_problem"] = None
        return target, features, group_column, order_by, None
    try:
        report = assess_dataset_suitability(
            frame,
            target,
            features,
            task=task,
            high_cardinality_threshold=int(high_cardinality_threshold),
            imbalance_threshold=float(imbalance_threshold),
        )
    except (TypeError, ValueError) as error:
        st.error(f"Aineiston esitarkistusta ei voitu tehdä: {error}")
        st.session_state["ml_studio_problem"] = None
        return target, features, group_column, order_by, None

    st.subheader("Aineiston esitarkistus · ei soveltuvuustakuu")
    summary = st.columns(4)
    summary[0].metric("Havaintorivejä", f"{report['rows']:,}".replace(",", " "))
    summary[1].metric("Valittuja piirteitä", report["features"])
    summary[2].metric("Kohteesta puuttuu", report["target_missing"])
    summary[3].metric("Tarkat duplikaatit", report["duplicate_rows"])
    st.caption(f"Numeerisia {len(report['numeric_features'])} · kategorisia {len(report['categorical_features'])} · rivejä/piirre {report['rows_per_feature']:.2f} · arvio ei päätä aineiston sopivuutta.")
    if report["class_distribution"]:
        counts = pd.DataFrame(report["class_distribution"])
        st.bar_chart(counts.set_index("label")["count"], x_label="Kohdeluokka", y_label="Rivejä")
        if report["minority_share"] is not None:
            st.caption(f"Pienimmän luokan osuus: {report['minority_share']:.1%} · käytetty tarkasteluraja {imbalance_threshold:.1%}.")
    elif report["target_summary"].get("count"):
        target_summary = report["target_summary"]
        target_metrics = st.columns(5)
        target_metrics[0].metric("Kohteen keskiarvo", f"{target_summary['mean']:.4g}")
        target_metrics[1].metric("Mediaani", f"{target_summary['median']:.4g}")
        target_metrics[2].metric("Q25–Q75", f"{target_summary['q25']:.4g} – {target_summary['q75']:.4g}")
        target_metrics[3].metric("Min–max", f"{target_summary['minimum']:.4g} – {target_summary['maximum']:.4g}")
        target_metrics[4].metric("Kohdehavaintoja", target_summary["count"])
        target_series = cast(pd.Series, frame[target])
        target_values = cast(pd.Series, pd.to_numeric(target_series, errors="coerce"))
        target_values = target_values.replace([np.inf, -np.inf], np.nan).dropna()
        distribution = go.Figure(go.Histogram(x=target_values, nbinsx=25, name="Kohdejakauma"))
        distribution.update_layout(title="Numeerisen kohteen jakauma", xaxis_title=str(target), yaxis_title="Rivejä")
        st.plotly_chart(distribution, width="stretch")
    for warning in report["warnings"]:
        st.warning(warning)
    if report["potential_identifiers"]:
        st.caption("Tunniste-ehdokkaat (heuristisia): " + ", ".join(report["potential_identifiers"]))
    if report["potential_leakage_features"]:
        st.caption("Nimiperusteiset mahdolliset vuotovihjeet: " + ", ".join(report["potential_leakage_features"]))
    if report["high_cardinality_features"]:
        st.caption("Korkeakardinaliteetti: " + ", ".join(report["high_cardinality_features"]))
    with st.expander("Arvion rajoitukset"):
        for limitation in report["limitations"]:
            st.write("• " + limitation)
        st.write("Ryhmävuoto voi syntyä toistuvista entiteeteistä myös silloin, kun rivit eivät ole täsmälleen duplikaatteja. Nimiheuristiikat eivät tunnista liiketoiminta- tai aikasarjavuotoa.")
    if report["unsupported_features"]:
        st.warning("Aineistossa on tukemattomia tietotyyppejä; niitä ei voi kouluttaa ilman eksplisiittistä muunnosta.")

    setup = {
        "task": task,
        "strategy": strategy,
        "test_size": float(test_size),
        "cv_folds": int(cv_folds),
        "random_state": int(random_state),
        "primary_metric": primary_metric,
        "gap_tolerance": gap_tolerance,
        "interpretability": interpretability,
        "training_speed": speed,
        "nonlinear_relationships": nonlinear,
        "computational_constraints": compute,
        "high_cardinality_threshold": int(high_cardinality_threshold),
        "imbalance_threshold": float(imbalance_threshold),
        "group_column": group_column,
        "order_by": order_by,
        "report": report,
    }
    st.session_state["ml_studio_problem"] = {
        "target": target,
        "features": list(features),
        **setup,
        "gap_enabled": bool(gap_enabled),
        "nonlinear_choice": "possible" if nonlinear else "unlikely",
    }
    return target, features, group_column, order_by, setup


def _read_problem_definition_state(frame: pd.DataFrame) -> tuple[Any, list[Any], Any | None, Any | None, dict[str, Any] | None]:
    saved = st.session_state.get("ml_studio_problem")
    if not isinstance(saved, dict):
        return None, [], None, None, None
    target = saved.get("target")
    if target not in frame.columns:
        return None, [], None, None, None
    task = saved.get("task", CLASSIFICATION)
    if task not in {CLASSIFICATION, REGRESSION}:
        return target, [], None, None, None
    strategy = saved.get("strategy", "stratified" if task == CLASSIFICATION else "kfold")
    strategy_options = ["stratified", "kfold", "group", "time_series"] if task == CLASSIFICATION else ["kfold", "group", "time_series"]
    if strategy not in strategy_options:
        return target, [], None, None, None
    group_column = saved.get("group_column") if strategy == "group" else None
    order_by = saved.get("order_by") if strategy == "time_series" else None
    excluded = {target, group_column, order_by}
    features = [column for column in saved.get("features", []) if column in frame.columns and column not in excluded]
    if not features:
        return target, [], group_column, order_by, None
    try:
        report = assess_dataset_suitability(
            frame,
            target,
            features,
            task=task,
            high_cardinality_threshold=int(saved.get("high_cardinality_threshold", 50)),
            imbalance_threshold=float(saved.get("imbalance_threshold", 0.10)),
        )
    except (TypeError, ValueError):
        return target, [], group_column, order_by, None
    metric_options = available_primary_metrics(task, int(frame[target].dropna().nunique()))
    primary_metric = saved.get("primary_metric", "balanced_accuracy" if task == CLASSIFICATION else "mae")
    if primary_metric not in metric_options:
        primary_metric = "balanced_accuracy" if task == CLASSIFICATION else "mae"
    setup = dict(saved)
    setup.update({"primary_metric": primary_metric, "group_column": group_column, "order_by": order_by, "report": report})
    return target, features, group_column, order_by, setup


def _render_step_two(frame: pd.DataFrame, target: Any, features: list[Any], setup: dict[str, Any]) -> None:
    st.subheader("Suositellut algoritmit")
    recommendations = recommend_algorithms(
        frame,
        features,
        setup["task"],
        target_column=target,
        interpretability=setup["interpretability"],
        training_speed=setup["training_speed"],
        nonlinear_relationships=setup["nonlinear_relationships"],
        computational_constraints=setup["computational_constraints"],
        high_cardinality_threshold=setup["high_cardinality_threshold"],
        imbalance_threshold=setup["imbalance_threshold"],
    )
    if not recommendations:
        st.info("Valituilla asetuksilla ei löytynyt ehdokkaita.")
        return
    for item in recommendations:
        with st.expander(f"{item['name']} · laskentakustannus {item['cost']} · tulkittavuus {item['interpretability']}"):
            st.write(item["definition"])
            st.write("**Miksi harkita:** " + " · ".join(item["reasons"]))
            st.write("**Edut:** " + item["advantages"])
            st.write("**Rajoitteet:** " + item["limitations"])
            st.write("**Tyypillinen käyttö:** " + item["use_cases"])
            st.write("**Kauppatase:** " + item["tradeoffs"])
            st.caption("Yleinen virhe: " + item["common_mistakes"])
            if item["hyperparameters"]:
                st.markdown("**Keskeiset hyperparametrit**")
                for parameter in item["hyperparameters"]:
                    st.write(f"• `{parameter['name']}` — {parameter['controls']}. {parameter['interpretation']}")

    model_options = [item["key"] for item in recommendations]
    default_models = model_options[: min(3, MAX_MODELS_PER_RUN)]
    if "studio_model_keys" not in st.session_state:
        st.session_state["studio_model_keys"] = default_models
    else:
        st.session_state["studio_model_keys"] = [key for key in st.session_state["studio_model_keys"] if key in model_options]
        if not st.session_state["studio_model_keys"]:
            st.session_state["studio_model_keys"] = default_models
    selected_models = st.multiselect(
        f"Valitse 1–{MAX_MODELS_PER_RUN} mallia vertailuun",
        model_options,
        format_func=lambda key: MODEL_GUIDES[key]["name"],
        max_selections=MAX_MODELS_PER_RUN,
        key="studio_model_keys",
    )
    model_parameters = {}
    for model_key in selected_models:
        model_parameters[model_key] = _render_model_parameter_controls(model_key)
    model_parameters = {key: _read_model_parameters(key) for key in selected_models}

    st.info("Korkeakardinaliteettiset kategoriat one-hot-koodataan harvinaisuusrajatulla encoderilla. Imputointi, skaalaus ja koodaus ovat malliputkessa, joten jokainen CV-fold sovittaa ne vain omilla koulutusriveillään.")
    if len(frame) > 50_000:
        st.warning("Aineistossa on yli 50 000 riviä. Valitse pieni määrä malleja ja foldia; HistGradientBoosting ja tiheä esikäsittely voivat olla muistirajoitteisia.")
    if setup["strategy"] == "group" and setup["group_column"] is None:
        st.warning("Valitse ryhmäsarake ennen koulutusta.")
    if setup["strategy"] == "time_series" and setup["order_by"] is None:
        st.warning("Aikajärjestys perustuu nykyiseen rivijärjestykseen. Varmista lajittelu ennen koulutusta.")

    final_test_already_used = (
        st.session_state.get("ml_studio_final_test_source_fingerprint")
        == _source_identity(_dataset_signature(frame))
    )
    if final_test_already_used:
        st.error("Tämän lähdeaineiston lopullinen testijoukko on jo käytetty tässä istunnossa. Älä käynnistä uutta mallikierrosta samalla holdoutilla.")

    configuration = (
        st.session_state.get("ml_studio_dataset_signature"),
        str(target), tuple(map(str, features)), setup["task"], setup["strategy"],
        str(setup["group_column"]), str(setup["order_by"]), float(setup["test_size"]),
        int(setup["cv_folds"]), setup["primary_metric"], int(setup["random_state"]),
        tuple(selected_models), tuple((key, tuple(sorted(_read_model_parameters(key).items()))) for key in selected_models),
    )
    if st.session_state.get("ml_studio_config_signature") != configuration:
        if "ml_studio_experiment" in st.session_state:
            st.session_state.pop("ml_studio_experiment", None)
            st.session_state.pop("ml_studio_validation", None)
            st.session_state.pop("ml_studio_final_test", None)
            st.session_state.pop("ml_studio_learning_curve", None)
        st.session_state["ml_studio_config_signature"] = configuration

    if st.button("Kouluta baseline-ehdokkaat", key="studio_train_button", disabled=final_test_already_used or not selected_models or (setup["strategy"] == "group" and setup["group_column"] is None)):
        try:
            with st.spinner("Sovitetaan malliputket koulutusosaan ja validoidaan CV-foldien sisällä…"):
                experiment = train_candidates(
                    frame,
                    target=target,
                    feature_columns=features,
                    task=setup["task"],
                    model_keys=selected_models,
                    strategy=setup["strategy"],
                    test_size=setup["test_size"],
                    cv_folds=setup["cv_folds"],
                    primary_metric=setup["primary_metric"],
                    random_state=setup["random_state"],
                    group_column=setup["group_column"],
                    order_by=setup["order_by"],
                    model_parameters=model_parameters,
                )
        except (TypeError, ValueError, MemoryError) as error:
            st.error(f"Koulutus keskeytyi turvallisesti: {error}")
        else:
            st.session_state["ml_studio_experiment"] = experiment
            st.session_state["ml_studio_validation"] = None
            st.session_state["ml_studio_final_test"] = None
            st.success("Baseline-mallit koulutettiin. Leaderboard perustuu vain kehitysjoukon cross-validationiin; lopullista testijoukkoa ei ole arvioitu.")

    experiment = st.session_state.get("ml_studio_experiment")
    if experiment:
        st.subheader("Leaderboard · kehitysjoukon CV")
        _render_leaderboard(experiment)
        st.caption(f"Train {experiment['split']['train_rows']:,} riviä · varattu testijoukko {experiment['split']['test_rows']:,} riviä · pudotettuja puuttuvan kohteen vuoksi {experiment['split']['dropped_target_rows']:,} · satunnaissiemen {experiment['random_state']}".replace(",", " "))


def _render_step_three(experiment: dict[str, Any], setup: dict[str, Any], source_identity: Any) -> None:
    st.subheader("Validointitulokset ja yleistyminen")
    _render_leaderboard(experiment)
    st.caption("CV-validointi käyttää vain kehitysjoukkoa. Koulutus-/validointiero on vihje, ei automaattinen diagnoosi; pieni ero ei takaa, että malli parantaa baselinea.")
    chosen = st.selectbox(
        "CV-diagnostiikkaan valittu malli",
        list(experiment["models"]),
        format_func=lambda key: experiment["models"][key]["model_name"],
        key="studio_diagnostic_model",
    )
    classes = list(experiment["models"][chosen]["pipeline"].named_steps["model"].classes_) if experiment["task"] == CLASSIFICATION else []
    positive_label = None
    if len(classes) == 2:
        positive_label = st.selectbox("Positiiviseksi tulkittava luokka ROC/PR-käyrässä", classes, index=len(classes) - 1, key="studio_positive_label", format_func=str)
    if st.button("Laske valitun mallin CV-diagnostiikka", key="studio_validation_button"):
        try:
            with st.spinner("Lasketaan foldien ulkopuoliset validointiennusteet…"):
                validation = cross_validated_predictions(experiment, chosen, positive_label=positive_label)
        except (TypeError, ValueError, MemoryError) as error:
            st.error(f"Validointidiagnostiikkaa ei voitu laskea: {error}")
        else:
            st.session_state["ml_studio_validation"] = validation
            st.session_state["ml_studio_validation_model"] = chosen
            st.session_state["ml_studio_validation_positive"] = positive_label

    validation = st.session_state.get("ml_studio_validation")
    if validation and st.session_state.get("ml_studio_validation_model") in experiment["models"]:
        chosen = st.session_state["ml_studio_validation_model"]
        st.markdown(f"### CV-mittarit · {experiment['models'][chosen]['model_name']}")
        _render_metric_values(validation["metrics"], experiment["task"], prefix="validation")
        help_keys = [
            ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc", "log_loss", "cv_std", "generalization_gap"]
            if experiment["task"] == CLASSIFICATION else ["mae", "mse", "rmse", "r2", "median_absolute_error", "mape", "cv_std", "generalization_gap"]
        ][0]
        render_metric_explanation_panel(help_keys, key_prefix="ml_studio_eval_help")
        if experiment["task"] == CLASSIFICATION:
            _render_classification_diagnostics(validation, st.session_state.get("ml_studio_validation_positive"))
        else:
            _render_regression_diagnostics(validation)

    st.subheader("Koulutus vs. CV-validointi")
    gap_tolerance = setup["gap_tolerance"]
    comparison_rows = []
    for model in experiment["models"].values():
        analysis = analyze_generalization(
            model["train_mean"], model["cv_mean"], experiment["baseline"]["mean"],
            higher_is_better=experiment["higher_is_better"], gap_tolerance=gap_tolerance,
        )
        comparison_rows.append({
            "Malli": model["model_name"],
            "Koulutustulos": model["train_mean"],
            "CV-keskiarvo": model["cv_mean"],
            "CV-hajonta": model["cv_std"],
            "Yleistämisero": analysis["generalization_gap"],
            "Tulkinta": analysis["status"],
        })
    st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)
    performance_chart = go.Figure()
    performance_chart.add_trace(go.Bar(x=[row["Malli"] for row in comparison_rows], y=[row["Koulutustulos"] for row in comparison_rows], name="Koulutusfoldit"))
    performance_chart.add_trace(go.Bar(x=[row["Malli"] for row in comparison_rows], y=[row["CV-keskiarvo"] for row in comparison_rows], name="CV-validointifoldit"))
    performance_chart.update_layout(title="Koulutus vs. validointi · sama ensisijainen mittari", xaxis_title="Malli", yaxis_title=experiment["primary_metric"], barmode="group")
    st.plotly_chart(performance_chart, width="stretch")
    for model, row in zip(experiment["models"].values(), comparison_rows):
        analysis = analyze_generalization(
            model["train_mean"], model["cv_mean"], experiment["baseline"]["mean"],
            higher_is_better=experiment["higher_is_better"], gap_tolerance=gap_tolerance,
        )
        st.caption(f"{model['model_name']}: {analysis['interpretation']}")

    with st.expander("Learning curve · lisälaskenta"):
        curve_model = st.selectbox("Learning curve -malli", list(experiment["models"]), format_func=lambda key: experiment["models"][key]["model_name"], key="studio_learning_model")
        if st.button("Laske learning curve", key="studio_learning_curve_button"):
            try:
                with st.spinner("Lasketaan koulutuskokoja ja CV-validointia…"):
                    st.session_state["ml_studio_learning_curve"] = learning_curve_data(experiment, curve_model, points=5)
                    st.session_state["ml_studio_learning_curve_model"] = curve_model
            except (TypeError, ValueError, MemoryError) as error:
                st.error(f"Learning curve -laskenta epäonnistui: {error}")
        curve = st.session_state.get("ml_studio_learning_curve")
        if curve is not None:
            learning_figure = go.Figure()
            learning_figure.add_trace(go.Scatter(x=curve["training_rows"], y=curve["train_score_mean"], mode="lines+markers", name="Koulutus"))
            learning_figure.add_trace(go.Scatter(x=curve["training_rows"], y=curve["validation_score_mean"], mode="lines+markers", name="CV-validointi"))
            learning_figure.update_layout(title="Learning curve · pisteet suhteessa harjoitusrivien määrään", xaxis_title="Koulutusrivejä foldissa", yaxis_title=experiment["primary_metric"])
            st.plotly_chart(learning_figure, width="stretch")
            st.caption("Kasvava data voi auttaa, jos validointituloksen paraneminen jatkuu. Koulutus- ja CV-käyrien taso/ero auttaa tunnistamaan korkean harhan tai varianssin; käyrät eivät yksin todista syytä.")

    st.subheader("Lopullinen testi · käytä vasta mallin valinnan jälkeen")
    if experiment.get("final_test_evaluated_model") is None:
        st.warning("Valitse malli CV-tulosten, hajonnan, tulkittavuuden ja kustannuksen perusteella. Lopullista testijoukkoa käytetään vain lukitun valinnan kertaluonteiseen arviointiin, ei mallien ranking- tai virityskriteerinä.")
        final_model = st.selectbox("Lukittava lopullinen malli", list(experiment["models"]), format_func=lambda key: experiment["models"][key]["model_name"], key="studio_final_model")
        acknowledged = st.checkbox("Olen tehnyt mallivalinnan kehitysjoukon CV-tuloksista; en käytä testijoukkoa virittämiseen", key="studio_final_ack")
        if st.button("Lukitse valinta ja arvioi lopullinen testijoukko", key="studio_final_test_button", disabled=not acknowledged):
            try:
                result = evaluate_final_test(experiment, final_model, positive_label=positive_label)
            except (TypeError, ValueError, MemoryError) as error:
                st.error(f"Testiarviointia ei voitu tehdä: {error}")
            else:
                st.session_state["ml_studio_final_test"] = result
                st.session_state["ml_studio_final_test_source_fingerprint"] = source_identity
                st.success("Valittu malli arvioitiin varatulla testijoukolla. Älä käytä tätä tulosta viritykseen tai uusien ehdokkaiden valintaan.")
    else:
        result = st.session_state.get("ml_studio_final_test")
        if result:
            st.info(f"Lopullinen testijoukko arvioitiin lukitulla mallilla: **{result['model_name']}** ({result['rows']} riviä). Testitulosta ei käytetä tuning-hakuun.")
            _render_metric_values(result["metrics"], experiment["task"], prefix="final")


def _render_tuning_and_interpretation(experiment: dict[str, Any]) -> None:
    st.subheader("Hyperparametrien hallittu viritys")
    _render_leaderboard(experiment)
    if experiment.get("final_test_evaluated_model") is not None:
        st.warning("Viritys on lukittu, koska lopullista testijoukkoa on jo käytetty. Älä valitse mallia testituloksen perusteella uudelleen.")
    else:
        models = list(experiment["models"])
        model_key = st.selectbox("Viritykseen valittu malli", models, format_func=lambda key: experiment["models"][key]["model_name"], key="studio_tune_model")
        choices_by_parameter = SEARCH_CHOICES[model_key]
        suggested_parameters = list(choices_by_parameter)[:2]
        selected_parameters = st.multiselect(
            "Virityksessä haettavat hyperparametrit",
            list(choices_by_parameter),
            default=suggested_parameters,
            key="studio_tune_parameters",
            format_func=lambda name: name.removeprefix("model__"),
        )
        search_space = {}
        for parameter in selected_parameters:
            search_space[parameter] = st.multiselect(
                f"Arvot: {parameter.removeprefix('model__')}",
                choices_by_parameter[parameter],
                default=choices_by_parameter[parameter][: min(3, len(choices_by_parameter[parameter]))],
                key=f"studio_tune_values_{model_key}_{parameter}",
            )
        controls = st.columns(3)
        method = controls[0].selectbox("Hakutapa", ["randomized", "grid"], format_func=lambda value: "RandomizedSearchCV" if value == "randomized" else "GridSearchCV", key="studio_search_method")
        budget = controls[1].number_input("Enimmäismäärä hyperparametriyhdistelmiä", min_value=1, max_value=MAX_SEARCH_BUDGET, value=10, step=1, key="studio_search_budget")
        search_seed = controls[2].number_input("Haun satunnaissiemen", min_value=0, max_value=2_147_483_647, value=int(experiment["random_state"]), step=1, key="studio_search_seed")
        st.caption(f"Haku käyttää samaa CV-strategiaa ja vain kehitysjoukkoa. Enintään {MAX_SEARCH_BUDGET} yhdistelmää, yksi prosessi; edistymisestä näytetään suoritusilmoitus. Keskeytystä ei voi tehdä foldin sisältä.")
        if method == "grid" and search_space:
            grid_count = int(np.prod([len(values) for values in search_space.values()]))
            st.caption(f"GridSearchCV:n yhdistelmien määrä: {grid_count}. Rajaa arvoja, jos määrä ylittää hakubudjetin.")
        if st.button("Käynnistä rajattu CV-haku", key="studio_tune_button", disabled=not search_space or any(not values for values in search_space.values())):
            try:
                with st.spinner("Hyperparametreja vertaillaan koulutusjohdannaisissa CV-foldeissa…"):
                    result = tune_model(experiment, model_key, search_space, method=method, budget=int(budget), random_state=int(search_seed))
            except (TypeError, ValueError, MemoryError) as error:
                st.error(f"Viritys keskeytettiin tai haku ei sovellu tähän aineistoon: {error}")
            else:
                st.success(f"Haku valmis: {result['evaluations']} yhdistelmää · CV {result['best_score']:.4f} ± {result['cv_std']:.4f} · {result['search_seconds']:.2f} s")
                st.json(result["best_parameters"])
                st.caption("Paras tulos valittiin CV:llä, ei testijoukolla. Kokeilubudjetti ja satunnaissiemen tallennetaan istunnon kokeilutietoihin.")
                st.session_state["ml_studio_experiment"] = experiment

    st.subheader("Mallin tulkinta")
    locked_model = experiment.get("final_test_evaluated_model")
    if locked_model is None:
        st.info("Kertoimet tai puun tärkeys ovat saatavilla koulutetusta mallista; testiaineistoon perustuva permutaatiotärkeys avautuu vasta, kun malli on lukittu ja lopullinen arviointi tehty.")
        model_key = st.selectbox("CV-tulosten tulkintaan valittu malli", list(experiment["models"]), format_func=lambda key: experiment["models"][key]["model_name"], key="studio_interpret_model")
    else:
        model_key = locked_model
    interpretation = model_interpretation(experiment, model_key)
    if interpretation["table"] is not None:
        st.dataframe(interpretation["table"], width="stretch", hide_index=True)
        st.caption(interpretation["limitations"])
    else:
        st.caption(interpretation["limitations"])
    if hasattr(experiment["models"][model_key]["pipeline"].named_steps["model"], "tree_"):
        estimator = experiment["models"][model_key]["pipeline"].named_steps["model"]
        figure, axis = plt.subplots(figsize=(14, 7))
        plot_tree(estimator, max_depth=3, filled=False, impurity=False, rounded=True, ax=axis, feature_names=experiment["models"][model_key]["pipeline"].named_steps["preprocessor"].get_feature_names_out())
        axis.set_title("Päätöspuun enintään kolme ensimmäistä tasoa")
        st.pyplot(figure)
        plt.close(figure)
        st.caption("Näytetty puu on rajattu luettavuuden vuoksi; päätössäännöt kuvaavat sovitettua mallia, eivät syy-yhteyttä.")
    if locked_model is not None:
        if st.button("Laske permutation feature importance testijoukossa", key="studio_permutation_button"):
            try:
                importance = permutation_feature_importance(experiment, model_key, n_repeats=5)
            except (TypeError, ValueError, MemoryError) as error:
                st.error(f"Permutaatiotärkeyttä ei voitu laskea: {error}")
            else:
                st.session_state["ml_studio_permutation_importance"] = importance
        importance = st.session_state.get("ml_studio_permutation_importance")
        if importance is not None:
            st.dataframe(importance, width="stretch", hide_index=True)
            st.caption(importance.attrs["limitations"])


def main() -> None:
    show_sidebar_info()
    st.title("ML-mallistudio")
    st.caption("Ohjattu supervised learning -työnkulku: ongelman määritys, perusteltu mallivalinta, leakage-tietoinen koulutus, validointi, viritys ja tulkinta.")
    frame = st.session_state.get("df")
    if not isinstance(frame, pd.DataFrame):
        st.info("Lataa tai valmistele aineisto ensin etusivulla.")
        st.stop()
    if not frame.columns.is_unique:
        st.error("Mallinnus vaatii yksilölliset sarakenimet. Korjaa nimeäminen ennen jatkamista.")
        st.stop()
    _reset_for_new_dataset(_dataset_signature(frame))
    st.warning("Aineisto pysyy paikallisessa Streamlit-istunnossa. Testijoukko erotetaan ennen sovitusta; imputointi, skaalaus ja koodaus oppivat vain koulutusfoldista. Älä käytä lopullista testitulosta viritykseen.")
    step = st.radio("Työvaihe", STEPS, horizontal=True, key="studio_step")
    if step == STEPS[0]:
        target, features, group_column, order_by, setup = _render_problem_definition(frame)
    else:
        target, features, group_column, order_by, setup = _read_problem_definition_state(frame)

    recommendations = []
    if setup and target is not None and features:
        recommendations = recommend_algorithms(
            frame, features, setup["task"], target_column=target,
            interpretability=setup["interpretability"], training_speed=setup["training_speed"],
            nonlinear_relationships=setup["nonlinear_relationships"],
            computational_constraints=setup["computational_constraints"],
            high_cardinality_threshold=setup["high_cardinality_threshold"],
            imbalance_threshold=setup["imbalance_threshold"],
        )
    current_models = [item["key"] for item in recommendations]
    if current_models and "studio_model_keys" in st.session_state:
        if any(key not in current_models for key in st.session_state["studio_model_keys"]):
            st.session_state["studio_model_keys"] = current_models[: min(3, MAX_MODELS_PER_RUN)]

    if step == STEPS[0]:
        st.markdown("Aloita kohteesta ja niistä syötepiirteistä, jotka ovat oikeasti saatavilla ennustehetkellä. Arviointi ei ratkaise domain-vuotoa tai edustavuutta automaattisesti.")
    elif not setup or target is None or not features:
        st.info("Määritä kohde ja vähintään yksi syötepiirre vaiheessa 1 ennen koulutusta.")
    elif step == STEPS[1]:
        _render_step_two(frame, target, features, setup)
    elif step == STEPS[2]:
        experiment = st.session_state.get("ml_studio_experiment")
        if experiment is None:
            st.info("Kouluta ensin baseline-ehdokkaat vaiheessa 2.")
        else:
            _render_step_three(experiment, setup, _source_identity(_dataset_signature(frame)))
    elif step == STEPS[3]:
        experiment = st.session_state.get("ml_studio_experiment")
        if experiment is None:
            st.info("Kouluta ensin baseline-ehdokkaat vaiheessa 2.")
        else:
            _render_tuning_and_interpretation(experiment)


main()
