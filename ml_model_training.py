from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    GridSearchCV,
    KFold,
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml_model_advisor import CLASSIFICATION, MODEL_GUIDES, REGRESSION

MAX_MODELS_PER_RUN = 5
MAX_CV_FOLDS = 5
MAX_DENSE_FEATURES = 5_000
MAX_DENSE_BYTES = 256 * 1024 * 1024
MAX_SEARCH_BUDGET = 50
STRATEGIES = {"stratified", "kfold", "group", "time_series"}

SUPPORTED_MODELS = {
    CLASSIFICATION: [
        "logistic_regression", "decision_tree_classifier", "random_forest_classifier",
        "gradient_boosting_classifier", "hist_gradient_boosting_classifier",
        "support_vector_classifier", "k_nearest_neighbors_classifier", "gaussian_naive_bayes",
    ],
    REGRESSION: [
        "linear_regression", "ridge_regression", "lasso_regression",
        "decision_tree_regressor", "random_forest_regressor", "gradient_boosting_regressor",
        "hist_gradient_boosting_regressor",
    ],
}

METRIC_SCORING = {
    CLASSIFICATION: {
        "accuracy": ("accuracy", True),
        "balanced_accuracy": ("balanced_accuracy", True),
        "precision_weighted": ("precision_weighted", True),
        "recall_weighted": ("recall_weighted", True),
        "f1_weighted": ("f1_weighted", True),
        "precision_macro": ("precision_macro", True),
        "recall_macro": ("recall_macro", True),
        "f1_macro": ("f1_macro", True),
        "roc_auc": ("roc_auc_ovr", True),
        "average_precision": ("average_precision", True),
    },
    REGRESSION: {
        "mae": ("neg_mean_absolute_error", False),
        "mse": ("neg_mean_squared_error", False),
        "rmse": ("neg_root_mean_squared_error", False),
        "r2": ("r2", True),
        "median_absolute_error": ("neg_median_absolute_error", False),
        "mape": ("neg_mean_absolute_percentage_error", False),
    },
}


@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_positions: np.ndarray
    test_positions: np.ndarray
    groups_train: pd.Series | None
    groups_test: pd.Series | None
    metadata: dict[str, Any]


def available_primary_metrics(task: str, class_count: int | None = None) -> list[str]:
    if task not in METRIC_SCORING:
        raise ValueError("task must be classification or regression")
    keys = list(METRIC_SCORING[task])
    if task == CLASSIFICATION and class_count != 2:
        keys.remove("average_precision")
    return keys


def _validated_features(frame: pd.DataFrame, feature_columns: list[Any]) -> tuple[list[Any], list[Any]]:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("features require a DataFrame with unique column names")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("select at least one input feature")
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("input feature columns must be unique")
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"feature columns not found: {missing}")
    numeric = [column for column in feature_columns if pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])]
    categorical = [
        column for column in feature_columns
        if pd.api.types.is_bool_dtype(frame[column])
        or pd.api.types.is_object_dtype(frame[column])
        or pd.api.types.is_string_dtype(frame[column])
        or isinstance(frame[column].dtype, pd.CategoricalDtype)
    ]
    unsupported = [column for column in feature_columns if column not in numeric and column not in categorical]
    if unsupported:
        raise ValueError(f"unsupported feature types; convert or remove these columns: {unsupported}")
    for column in categorical:
        observed_types = {type(value) for value in frame[column].dropna()}
        if len(observed_types) > 1:
            raise ValueError(f"categorical feature {column!r} contains mixed Python value types; harmonize or convert it first")
    return numeric, categorical


def make_preprocessing_pipeline(
    X_train: pd.DataFrame,
    task: str,
    model_key: str,
    parameters: dict[str, Any] | None = None,
    *,
    random_state: int = 42,
    class_count: int | None = None,
) -> Pipeline:
    """Build a single sklearn pipeline so imputers, encoders, and scalers fit inside each CV fold."""
    if task not in {CLASSIFICATION, REGRESSION}:
        raise ValueError("task must be classification or regression")
    if model_key not in SUPPORTED_MODELS[task]:
        raise ValueError(f"unsupported {task} model: {model_key!r}")
    if not isinstance(X_train, pd.DataFrame) or X_train.empty:
        raise ValueError("training features must be a non-empty DataFrame")
    numeric, categorical = _validated_features(X_train, list(X_train.columns))
    if not numeric and not categorical:
        raise ValueError("no supported numeric or categorical features were selected")
    parameter_values = dict(parameters or {})
    estimator = _make_estimator(task, model_key, parameter_values, random_state, class_count)
    dense_models = {
        "gradient_boosting_classifier", "hist_gradient_boosting_classifier", "gaussian_naive_bayes",
        "gradient_boosting_regressor", "hist_gradient_boosting_regressor",
    }
    dense = model_key in dense_models
    transformers = []
    if numeric:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))
        ]
        if model_key in {
            "logistic_regression", "ridge_regression", "lasso_regression",
            "support_vector_classifier", "k_nearest_neighbors_classifier",
        }:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=not dense,
            max_categories=100,
        )
        transformers.append(("categorical", Pipeline([("onehot", encoder)]), categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    if dense:
        category_width = sum(min(int(X_train[column].nunique(dropna=True)) + int(X_train[column].isna().any()), 100) for column in categorical)
        estimated_width = len(numeric) * 2 + category_width
        estimated_bytes = int(len(X_train) * max(estimated_width, 1) * np.dtype(np.float64).itemsize)
        if estimated_width > MAX_DENSE_FEATURES or estimated_bytes > MAX_DENSE_BYTES:
            raise ValueError(
                f"dense preprocessing is bounded at {MAX_DENSE_FEATURES} features and "
                f"{MAX_DENSE_BYTES // (1024 * 1024)} MiB per training matrix; selected data estimate exceeds the limit"
            )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def _make_estimator(
    task: str,
    model_key: str,
    parameters: dict[str, Any],
    random_state: int,
    class_count: int | None = None,
) -> Any:
    defaults: dict[str, Any] = {
        "logistic_regression": {"C": 1.0, "penalty": "l2", "class_weight": None, "max_iter": 1_000, "solver": "lbfgs"},
        "decision_tree_classifier": {"max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 2, "criterion": "gini", "class_weight": None},
        "random_forest_classifier": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
        "gradient_boosting_classifier": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0},
        "hist_gradient_boosting_classifier": {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20},
        "support_vector_classifier": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
        "k_nearest_neighbors_classifier": {"n_neighbors": 5, "weights": "uniform", "p": 2},
        "gaussian_naive_bayes": {"var_smoothing": 1e-9},
        "linear_regression": {"fit_intercept": True},
        "ridge_regression": {"alpha": 1.0, "fit_intercept": True},
        "lasso_regression": {"alpha": 1.0, "max_iter": 2_000, "fit_intercept": True},
        "decision_tree_regressor": {"max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 2, "criterion": "squared_error"},
        "random_forest_regressor": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        "gradient_boosting_regressor": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0},
        "hist_gradient_boosting_regressor": {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20},
    }
    if model_key not in defaults:
        raise ValueError(f"unknown model key: {model_key!r}")
    values = {**defaults[model_key], **parameters}
    if model_key == "logistic_regression":
        values["solver"] = "saga" if values["penalty"] == "l1" else "lbfgs"
        logistic_signature = inspect.signature(LogisticRegression).parameters
        c_parameter = logistic_signature.get("C")
        if "alpha" in logistic_signature and c_parameter is not None and c_parameter.default == "deprecated":
            values["alpha"] = 1.0 / float(values.pop("C"))
    values["random_state"] = random_state
    values["n_jobs"] = 1 if model_key.startswith("random_forest") else None
    constructors = {
        "logistic_regression": LogisticRegression,
        "decision_tree_classifier": DecisionTreeClassifier,
        "random_forest_classifier": RandomForestClassifier,
        "gradient_boosting_classifier": GradientBoostingClassifier,
        "hist_gradient_boosting_classifier": HistGradientBoostingClassifier,
        "support_vector_classifier": SVC,
        "k_nearest_neighbors_classifier": KNeighborsClassifier,
        "gaussian_naive_bayes": GaussianNB,
        "linear_regression": LinearRegression,
        "ridge_regression": Ridge,
        "lasso_regression": Lasso,
        "decision_tree_regressor": DecisionTreeRegressor,
        "random_forest_regressor": RandomForestRegressor,
        "gradient_boosting_regressor": GradientBoostingRegressor,
        "hist_gradient_boosting_regressor": HistGradientBoostingRegressor,
    }
    accepted = set(constructors[model_key]().get_params(deep=False))
    supplied = set(parameters)
    unknown = supplied - accepted
    if unknown:
        raise ValueError(f"unsupported hyperparameters for {model_key}: {sorted(unknown)}")
    constructor_values = {key: value for key, value in values.items() if key in accepted}
    if model_key.startswith("random_forest"):
        constructor_values["n_jobs"] = 1
    estimator = constructors[model_key](**constructor_values)
    if model_key == "support_vector_classifier" and class_count is not None and class_count > 2:
        return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=2)
    return estimator


def split_dataset(
    frame: pd.DataFrame,
    target: Any,
    feature_columns: list[Any],
    *,
    task: str,
    strategy: str = "stratified",
    test_size: float = 0.2,
    random_state: int = 42,
    group_column: Any | None = None,
    order_by: Any | None = None,
) -> DataSplit:
    if task not in {CLASSIFICATION, REGRESSION}:
        raise ValueError("task must be classification or regression")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {sorted(STRATEGIES)}")
    if strategy == "stratified" and task != CLASSIFICATION:
        raise ValueError("stratified splitting is available only for classification")
    if isinstance(test_size, bool) or not 0.05 <= float(test_size) <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.50")
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("training requires a DataFrame with unique column names")
    if target not in frame.columns:
        raise ValueError(f"target column not found: {target!r}")
    if target in feature_columns:
        raise ValueError("target must not also be selected as a feature")
    if group_column is not None and (group_column not in frame.columns or group_column in feature_columns or group_column == target):
        raise ValueError("group column must exist and must not also be target or a model feature")
    if order_by is not None and (order_by not in frame.columns or order_by in feature_columns or order_by == target):
        raise ValueError("time ordering column must exist and must not also be target or a model feature")
    _validated_features(frame, feature_columns)
    if group_column is not None and strategy != "group":
        raise ValueError("select group evaluation strategy when a group column is provided")
    if strategy == "group" and group_column is None:
        raise ValueError("group evaluation requires a selected group column")
    if strategy == "time_series" and group_column is not None:
        raise ValueError("choose either time-series or group-aware evaluation")
    if strategy != "time_series" and order_by is not None:
        raise ValueError("order_by is supported only with time-series evaluation")
    if strategy == "time_series" and order_by is not None and frame[order_by].isna().any():
        raise ValueError("time ordering column cannot contain missing values")

    y_all = frame[target]
    valid_target = y_all.notna().to_numpy()
    valid_positions = np.flatnonzero(valid_target)
    if not len(valid_positions):
        raise ValueError("target has no non-missing observations")
    y_valid = y_all.iloc[valid_positions].copy()
    if task == CLASSIFICATION:
        if y_valid.nunique(dropna=True) < 2:
            raise ValueError("classification needs at least two classes")
        class_type_count = len({type(value) for value in y_valid})
        if class_type_count > 1:
            raise ValueError("classification target contains mixed value types; convert it to one consistent type first")
    else:
        numeric_y = pd.to_numeric(y_valid, errors="coerce")
        if numeric_y.isna().any() or not np.isfinite(numeric_y.to_numpy(dtype=float)).all():
            raise ValueError("regression target must contain only finite numeric values")
        y_valid = numeric_y.astype(float)
        if y_valid.nunique() < 2:
            raise ValueError("regression needs at least two distinct target values")

    if strategy == "time_series":
        if order_by is not None:
            order_values = frame.iloc[valid_positions][order_by]
            if not (pd.api.types.is_datetime64_any_dtype(order_values) or pd.api.types.is_numeric_dtype(order_values)):
                try:
                    order_values = pd.to_datetime(order_values, errors="raise")
                except (TypeError, ValueError) as error:
                    raise ValueError("time ordering column must be datetime, numeric, or parseable as dates") from error
            local_order = np.argsort(order_values.to_numpy(), kind="stable")
            valid_positions = valid_positions[local_order]
            y_valid = y_valid.iloc[local_order]
        test_count = max(1, int(math.ceil(len(valid_positions) * float(test_size))))
        train_local = np.arange(len(valid_positions) - test_count)
        test_local = np.arange(len(valid_positions) - test_count, len(valid_positions))
    elif strategy == "group":
        groups_valid = frame.iloc[valid_positions][group_column]
        if groups_valid.isna().any():
            raise ValueError("group column cannot contain missing values")
        if groups_valid.nunique() < 3:
            raise ValueError("group-aware split requires at least three distinct groups")
        splitter = GroupShuffleSplit(n_splits=1, test_size=float(test_size), random_state=random_state)
        train_local, test_local = next(splitter.split(np.zeros(len(valid_positions)), y_valid, groups_valid))
    else:
        stratify_values = y_valid if strategy == "stratified" else None
        if strategy == "stratified" and int(y_valid.value_counts().min()) < 2:
            raise ValueError("stratified split needs at least two observations in every class")
        local_positions = np.arange(len(valid_positions))
        try:
            train_local, test_local = train_test_split(
                local_positions,
                test_size=float(test_size),
                random_state=random_state,
                shuffle=True,
                stratify=stratify_values,
            )
        except ValueError as error:
            raise ValueError(f"could not create the requested holdout split: {error}") from error
    train_local = np.sort(np.asarray(train_local, dtype=int))
    test_local = np.sort(np.asarray(test_local, dtype=int))
    if len(train_local) < 3 or len(test_local) < 1:
        raise ValueError("not enough rows remain for the requested train/test split")

    train_positions = valid_positions[train_local]
    test_positions = valid_positions[test_local]
    X = frame.iloc[valid_positions][feature_columns].copy(deep=True)
    for column in X.columns:
        if pd.api.types.is_numeric_dtype(X[column]) and not pd.api.types.is_bool_dtype(X[column]):
            X[column] = X[column].replace([np.inf, -np.inf], np.nan)
    y = y_valid.reset_index(drop=True)
    groups = frame.iloc[valid_positions][group_column].reset_index(drop=True) if group_column is not None else None
    return DataSplit(
        X_train=X.iloc[train_local].reset_index(drop=True),
        X_test=X.iloc[test_local].reset_index(drop=True),
        y_train=y.iloc[train_local].reset_index(drop=True),
        y_test=y.iloc[test_local].reset_index(drop=True),
        train_positions=train_positions,
        test_positions=test_positions,
        groups_train=groups.iloc[train_local].reset_index(drop=True) if groups is not None else None,
        groups_test=groups.iloc[test_local].reset_index(drop=True) if groups is not None else None,
        metadata={
            "strategy": strategy,
            "train_rows": int(len(train_local)),
            "test_rows": int(len(test_local)),
            "dropped_target_rows": int(len(frame) - len(valid_positions)),
            "test_size_requested": float(test_size),
            "random_state": int(random_state),
            "group_column": str(group_column) if group_column is not None else None,
            "order_by": str(order_by) if order_by is not None else None,
        },
    )


def _cv_splitter(task: str, strategy: str, folds: int, random_state: int) -> Any:
    if isinstance(folds, bool) or not 2 <= int(folds) <= MAX_CV_FOLDS:
        raise ValueError(f"cv_folds must be between 2 and {MAX_CV_FOLDS}")
    if strategy == "stratified":
        if task != CLASSIFICATION:
            raise ValueError("stratified cross-validation is only available for classification")
        return StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=random_state)
    if strategy == "kfold":
        return KFold(n_splits=int(folds), shuffle=True, random_state=random_state)
    if strategy == "time_series":
        return TimeSeriesSplit(n_splits=int(folds))
    if strategy == "group":
        return GroupKFold(n_splits=int(folds))
    raise ValueError(f"unknown validation strategy: {strategy!r}")


def _orient_score(raw_score: float, metric: str, task: str) -> float:
    return -float(raw_score) if not METRIC_SCORING[task][metric][1] else float(raw_score)


def _scoring_name(task: str, metric: str, class_count: int | None) -> str:
    if task == CLASSIFICATION and metric == "roc_auc" and class_count == 2:
        return "roc_auc"
    return METRIC_SCORING[task][metric][0]


def train_candidates(
    frame: pd.DataFrame,
    *,
    target: Any,
    feature_columns: list[Any],
    task: str,
    model_keys: list[str],
    strategy: str = "stratified",
    test_size: float = 0.2,
    cv_folds: int = 3,
    primary_metric: str | None = None,
    random_state: int = 42,
    group_column: Any | None = None,
    order_by: Any | None = None,
    model_parameters: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare selected models using development-set CV; the holdout is kept untouched."""
    if task not in SUPPORTED_MODELS:
        raise ValueError("task must be classification or regression")
    if not isinstance(model_keys, list) or not model_keys:
        raise ValueError("select at least one candidate model")
    if len(model_keys) > MAX_MODELS_PER_RUN:
        raise ValueError(f"select no more than {MAX_MODELS_PER_RUN} candidate models per run")
    if len(model_keys) != len(set(model_keys)):
        raise ValueError("candidate models must be unique")
    unsupported = [key for key in model_keys if key not in SUPPORTED_MODELS[task]]
    if unsupported:
        raise ValueError(f"models do not support {task}: {unsupported}")
    split = split_dataset(
        frame, target, feature_columns, task=task, strategy=strategy, test_size=test_size,
        random_state=random_state, group_column=group_column, order_by=order_by,
    )
    classes = int(split.y_train.nunique()) if task == CLASSIFICATION else None
    if strategy == "stratified" and int(split.y_train.value_counts().min()) < cv_folds:
        raise ValueError("each training class needs at least cv_folds observations for stratified CV")
    if strategy == "group" and split.groups_train is not None and split.groups_train.nunique() < cv_folds:
        raise ValueError("training set has fewer distinct groups than CV folds")
    if strategy == "time_series" and len(split.y_train) <= cv_folds:
        raise ValueError("time-series training needs more rows than the selected CV fold count")
    if primary_metric is None:
        primary_metric = "balanced_accuracy" if task == CLASSIFICATION else "mae"
    if primary_metric not in available_primary_metrics(task, classes):
        raise ValueError(f"primary_metric {primary_metric!r} is not available for this task/target")
    if primary_metric == "roc_auc" and task == CLASSIFICATION and split.y_train.nunique() < 2:
        raise ValueError("ROC-AUC requires at least two target classes")
    if primary_metric == "mape" and task == REGRESSION and (split.y_train == 0).any():
        raise ValueError("MAPE is not selected because the training target includes zero values")
    cv = _cv_splitter(task, strategy, cv_folds, random_state)
    scoring = _scoring_name(task, primary_metric, classes)
    models: dict[str, dict[str, Any]] = {}
    for model_key in model_keys:
        parameters = dict((model_parameters or {}).get(model_key, {}))
        pipeline = make_preprocessing_pipeline(
            split.X_train, task, model_key, parameters, random_state=random_state,
            class_count=classes if task == CLASSIFICATION else None,
        )
        groups_argument = split.groups_train if strategy == "group" else None
        try:
            scores = cross_validate(
                pipeline,
                split.X_train,
                split.y_train,
                scoring=scoring,
                cv=cv,
                groups=groups_argument,
                return_train_score=True,
                n_jobs=1,
                pre_dispatch=1,
                error_score="raise",
            )
            started = time.perf_counter()
            pipeline.fit(split.X_train, split.y_train)
            fit_seconds = time.perf_counter() - started
        except (ValueError, TypeError, MemoryError, OverflowError) as error:
            raise ValueError(f"model {MODEL_GUIDES[model_key]['name']} could not be trained: {error}") from error
        cv_values = [_orient_score(value, primary_metric, task) for value in scores["test_score"]]
        train_values = [_orient_score(value, primary_metric, task) for value in scores["train_score"]]
        cv_mean = float(np.mean(cv_values))
        train_mean = float(np.mean(train_values))
        higher_is_better = METRIC_SCORING[task][primary_metric][1]
        generalization_gap = train_mean - cv_mean if higher_is_better else cv_mean - train_mean
        models[model_key] = {
            "model_key": model_key,
            "model_name": MODEL_GUIDES[model_key]["name"],
            "pipeline": pipeline,
            "parameters": parameters,
            "primary_metric": primary_metric,
            "cv_scores": cv_values,
            "cv_mean": cv_mean,
            "cv_std": float(np.std(cv_values, ddof=1)) if len(cv_values) > 1 else 0.0,
            "train_scores": train_values,
            "train_mean": train_mean,
            "generalization_gap": float(generalization_gap),
            "cv_fit_time_mean": float(np.mean(scores["fit_time"])),
            "training_time_seconds": float(fit_seconds),
            "best_parameters": {},
            "split_strategy": strategy,
        }

    baseline = DummyClassifier(strategy="prior", random_state=random_state) if task == CLASSIFICATION else DummyRegressor(strategy="mean")
    baseline_pipeline = Pipeline([
        ("preprocessor", make_preprocessing_pipeline(split.X_train, task, model_keys[0], {}, random_state=random_state).named_steps["preprocessor"]),
        ("model", baseline),
    ])
    try:
        baseline_scores = cross_validate(
            baseline_pipeline, split.X_train, split.y_train, scoring=scoring, cv=cv,
            groups=split.groups_train if strategy == "group" else None,
            n_jobs=1, pre_dispatch=1, error_score="raise",
        )["test_score"]
        baseline_values = [_orient_score(value, primary_metric, task) for value in baseline_scores]
    except (ValueError, TypeError, MemoryError) as error:
        raise ValueError(f"baseline could not be evaluated with this split: {error}") from error

    return {
        "task": task,
        "target": target,
        "feature_columns": list(feature_columns),
        "primary_metric": primary_metric,
        "scoring": scoring,
        "higher_is_better": METRIC_SCORING[task][primary_metric][1],
        "models": models,
        "baseline": {
            "name": "Yksinkertainen Dummy-baseline",
            "scores": baseline_values,
            "mean": float(np.mean(baseline_values)),
            "std": float(np.std(baseline_values, ddof=1)) if len(baseline_values) > 1 else 0.0,
        },
        "split": split.metadata,
        "cv_folds": int(cv_folds),
        "random_state": int(random_state),
        "strategy": strategy,
        "final_test_evaluated_model": None,
        "_split_data": split,
        "_cv_splitter": cv,
    }


def model_leaderboard(experiment: dict[str, Any], *, sort_by: str = "cv_mean") -> pd.DataFrame:
    sort_options = {
        "cv_mean": ("CV-keskiarvo", experiment.get("higher_is_better", True)),
        "cv_std": ("CV-hajonta", False),
        "train_mean": ("Koulutustulos", experiment.get("higher_is_better", True)),
        "generalization_gap": ("Yleistämisero", False),
        "training_time_seconds": ("Koulutusaika (s)", False),
    }
    if sort_by not in sort_options:
        raise ValueError(f"sort_by must be one of {sorted(sort_options)}")
    rows = []
    for item in experiment.get("models", {}).values():
        rows.append({
            "Malli": item["model_name"],
            "Malliavain": item["model_key"],
            "CV-keskiarvo": item["cv_mean"],
            "CV-hajonta": item["cv_std"],
            "Koulutustulos": item["train_mean"],
            "Yleistämisero": item["generalization_gap"],
            "Koulutusaika (s)": item["training_time_seconds"],
            "Hyperparametrit": item.get("best_parameters") or item["parameters"] or "Oletukset",
            "Parempi": "Suurempi" if experiment["higher_is_better"] else "Pienempi",
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        column, descending = sort_options[sort_by]
        table = table.sort_values(column, ascending=not descending, ignore_index=True)
    return table


def _validated_search_space(
    experiment: dict[str, Any], model_key: str, search_space: dict[str, Any]
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    if not isinstance(search_space, dict) or not search_space:
        raise ValueError("search_space must contain at least one model hyperparameter")
    if model_key == "logistic_regression" and {"model__C", "model__alpha"}.issubset(search_space):
        raise ValueError("search either C or alpha, not both")
    pipeline = experiment["models"][model_key]["pipeline"]
    allowed = set(pipeline.named_steps["model"].get_params(deep=True))
    normalized: dict[str, list[Any]] = {}
    output_names: dict[str, str] = {}
    for name, raw_values in search_space.items():
        if not isinstance(name, str) or not name.startswith("model__"):
            raise ValueError("only model hyperparameters are searchable; preprocessing stays inside the fitted pipeline")
        parameter = name.removeprefix("model__")
        search_name = name
        estimator_parameter = parameter
        if model_key == "support_vector_classifier" and f"estimator__{parameter}" in allowed:
            estimator_parameter = f"estimator__{parameter}"
            search_name = f"model__{estimator_parameter}"
        if estimator_parameter not in allowed:
            raise ValueError(f"unknown model hyperparameter: {parameter}")
        if not isinstance(raw_values, (list, tuple)) or not raw_values:
            raise ValueError(f"search values for {name} must be a non-empty list")
        values = list(raw_values)
        if len(values) > 100:
            raise ValueError(f"search values for {name} are limited to 100 choices")
        for value in values:
            if isinstance(value, bool):
                continue
            if not isinstance(value, (str, int, float, type(None))):
                raise ValueError(f"search values for {name} must be scalar numbers, strings, booleans, or null")
            if isinstance(value, float) and not np.isfinite(value):
                raise ValueError(f"search values for {name} must be finite")
        if name == "model__C" and experiment["models"][model_key]["model_key"] == "logistic_regression":
            signature = inspect.signature(LogisticRegression).parameters
            c_parameter = signature.get("C")
            if "alpha" in signature and c_parameter is not None and c_parameter.default == "deprecated":
                if any(float(value) <= 0 for value in values):
                    raise ValueError("Logistic Regression C values must be positive")
                normalized["model__alpha"] = [1.0 / float(value) for value in values]
                output_names["model__alpha"] = "model__C"
                continue
        normalized[search_name] = values
        output_names[search_name] = name
    if "model__penalty" in normalized and "l1" in normalized["model__penalty"]:
        estimator = pipeline.named_steps["model"]
        if getattr(estimator, "solver", None) not in {"saga", "liblinear"}:
            raise ValueError("L1 logistic search requires the interactive penalty control to select a compatible solver first")
    return normalized, output_names


def tune_model(
    experiment: dict[str, Any],
    model_key: str,
    search_space: dict[str, Any],
    *,
    method: str = "randomized",
    budget: int = 10,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Tune only on development-set CV; never inspect the reserved final holdout."""
    if model_key not in experiment.get("models", {}):
        raise ValueError(f"unknown candidate model: {model_key!r}")
    if experiment.get("final_test_evaluated_model") is not None:
        raise ValueError("hyperparameter tuning is disabled after final test evaluation")
    if method not in {"randomized", "grid"}:
        raise ValueError("method must be randomized or grid")
    if isinstance(budget, bool) or not 1 <= int(budget) <= MAX_SEARCH_BUDGET:
        raise ValueError(f"search budget must be between 1 and {MAX_SEARCH_BUDGET}")
    normalized_space, output_names = _validated_search_space(experiment, model_key, search_space)
    combinations = len(ParameterGrid(normalized_space))
    if combinations < 1:
        raise ValueError("search space contains no candidates")
    if method == "grid" and combinations > int(budget):
        raise ValueError(f"grid search has {combinations} combinations, exceeding the configured budget of {budget}")
    cv = experiment["_cv_splitter"]
    scoring = experiment["scoring"]
    if method == "grid":
        search = GridSearchCV(
            experiment["models"][model_key]["pipeline"],
            param_grid=normalized_space,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            pre_dispatch="1",
            refit=True,
            return_train_score=True,
            error_score=cast(Any, "raise"),
        )
        actual_budget = combinations
    else:
        actual_budget = min(int(budget), combinations)
        search = RandomizedSearchCV(
            experiment["models"][model_key]["pipeline"],
            param_distributions=normalized_space,
            n_iter=actual_budget,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            pre_dispatch="1",
            refit=True,
            return_train_score=True,
            random_state=experiment["random_state"] if random_state is None else int(random_state),
            error_score=cast(Any, "raise"),
        )
    split = experiment["_split_data"]
    started = time.perf_counter()
    try:
        search.fit(
            split.X_train,
            split.y_train,
            groups=split.groups_train if experiment["strategy"] == "group" else None,
        )
    except (ValueError, TypeError, MemoryError, OverflowError) as error:
        raise ValueError(f"hyperparameter search failed for {experiment['models'][model_key]['model_name']}: {error}") from error
    elapsed = time.perf_counter() - started
    best_index = int(search.best_index_)
    metric = experiment["primary_metric"]
    task = experiment["task"]
    selected_scores = [
        _orient_score(float(search.cv_results_[f"split{fold}_test_score"][best_index]), metric, task)
        for fold in range(experiment["cv_folds"])
    ]
    train_scores = [
        _orient_score(float(search.cv_results_[f"split{fold}_train_score"][best_index]), metric, task)
        for fold in range(experiment["cv_folds"])
    ]
    best_parameters: dict[str, Any] = {}
    for name, value in search.best_params_.items():
        public_name = output_names.get(name, name)
        if public_name is None:
            public_name = name
        if name == "model__alpha" and public_name == "model__C":
            value = 1.0 / float(value)
        best_parameters[public_name] = value
    higher_is_better = experiment["higher_is_better"]
    cv_mean = float(np.mean(selected_scores))
    train_mean = float(np.mean(train_scores))
    experiment["models"][model_key].update({
        "pipeline": search.best_estimator_,
        "best_parameters": best_parameters,
        "cv_scores": selected_scores,
        "cv_mean": cv_mean,
        "cv_std": float(np.std(selected_scores, ddof=1)) if len(selected_scores) > 1 else 0.0,
        "train_scores": train_scores,
        "train_mean": train_mean,
        "generalization_gap": train_mean - cv_mean if higher_is_better else cv_mean - train_mean,
        "training_time_seconds": float(elapsed),
        "search": {
            "method": method,
            "budget": actual_budget,
            "configured_budget": int(budget),
            "random_state": experiment["random_state"] if random_state is None else int(random_state),
            "best_score": cv_mean,
        },
    })
    return {
        "model_key": model_key,
        "best_parameters": best_parameters,
        "best_score": cv_mean,
        "cv_std": experiment["models"][model_key]["cv_std"],
        "search_seconds": float(elapsed),
        "evaluations": actual_budget,
        "search": experiment["models"][model_key]["search"],
    }


def build_experiment_manifest(
    experiment: dict[str, Any],
    *,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Return reproducibility metadata without rows, labels, or fitted estimators."""
    split: DataSplit = experiment["_split_data"]
    model_records = []
    for item in experiment["models"].values():
        model_records.append({
            "model_key": item["model_key"],
            "model_name": item["model_name"],
            "parameters": item["parameters"],
            "best_parameters": item.get("best_parameters"),
            "cv_mean": float(item["cv_mean"]),
            "cv_std": float(item["cv_std"]),
            "train_mean": float(item["train_mean"]),
            "generalization_gap": float(item["generalization_gap"]),
            "training_time_seconds": float(item["training_time_seconds"]),
            "search": item.get("search"),
        })
    return {
        "schema_version": 1,
        "dataset_fingerprint": dataset_fingerprint,
        "task": experiment["task"],
        "target": str(experiment["target"]),
        "feature_columns": [str(column) for column in experiment["feature_columns"]],
        "primary_metric": experiment["primary_metric"],
        "scoring": experiment["scoring"],
        "higher_is_better": bool(experiment["higher_is_better"]),
        "strategy": experiment["strategy"],
        "cv_folds": int(experiment["cv_folds"]),
        "random_state": int(experiment["random_state"]),
        "split": {
            **split.metadata,
            "train_positions": split.train_positions.astype(int).tolist(),
            "test_positions": split.test_positions.astype(int).tolist(),
        },
        "baseline": {
            "name": experiment["baseline"]["name"],
            "mean": float(experiment["baseline"]["mean"]),
            "std": float(experiment["baseline"]["std"]),
        },
        "models": model_records,
        "locked_model": experiment.get("final_test_evaluated_model"),
        "software": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__},
        "contains_dataset_rows": False,
        "contains_fitted_estimators": False,
    }
