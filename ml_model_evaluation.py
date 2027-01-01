from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import learning_curve

from ml_model_advisor import CLASSIFICATION, REGRESSION

METRIC_EXPLANATIONS: dict[str, dict[str, str]] = {
    "accuracy": {
        "name": "Accuracy", "definition": "Oikein ennustettujen rivien osuus kaikista riveistä.",
        "calculation": "Oikeat ennusteet / kaikki ennusteet.",
        "interpretation": "Suurempi arvo tarkoittaa enemmän oikein luokiteltuja rivejä tässä arviointijoukossa.",
        "use": "Melko tasapainoiset luokat ja samankaltaiset virhekustannukset.",
        "caution": "Harhaanjohtava, jos yksi luokka hallitsee: 95 % enemmistöluokkaa sisältävässä datassa aina enemmistön ennustaminen voi antaa 95 % accuracy-arvon ja silti ohittaa kaikki vähemmistön tapaukset.",
    },
    "precision": {
        "name": "Precision (painotettu)", "definition": "Kuinka suuri osa ennustetuista luokista vastaa oikeaa luokkaa; raportoidaan luokkien tuella painotettuna keskiarvona.",
        "calculation": "Luokkakohtainen TP/(TP+FP), tuella painotettu keskiarvo.",
        "interpretation": "Suurempi arvo merkitsee vähemmän vääriä positiivisia suhteessa kuhunkin ennustettuun luokkaan.",
        "use": "Kun väärä positiivinen ennuste on kallis; valitse tarvittaessa erikseen positiivinen luokka.",
        "caution": "Painotettu keskiarvo voi peittää harvinaisen luokan heikon tuloksen; luokkajakauma ja confusion matrix täydentävät tulkintaa.",
    },
    "recall": {
        "name": "Recall (painotettu)", "definition": "Kuinka suuri osa todellisista luokista löytyy; raportoidaan luokkien tuella painotettuna keskiarvona.",
        "calculation": "Luokkakohtainen TP/(TP+FN), tuella painotettu keskiarvo.",
        "interpretation": "Suurempi arvo merkitsee vähemmän ohitettuja rivejä luokkien painot huomioiden.",
        "use": "Kun väärä negatiivinen ennuste on kallis; arvioi vähemmistöluokan recall erikseen.",
        "caution": "Painotus voi peittää harvinaisen luokan ongelman; recall ei kuvaa vääriä positiivisia.",
    },
    "f1": {
        "name": "F1 (painotettu)", "definition": "Precisionin ja recallin harmoninen keskiarvo, luokkien tuella painotettuna.",
        "calculation": "Luokkakohtainen 2×precision×recall/(precision+recall), tuella painotettu keskiarvo.",
        "interpretation": "Suurempi arvo tarkoittaa precisionin ja recallin tasapainoa valitulla averaging-tavalla.",
        "use": "Kun precision ja recall ovat molemmat tärkeitä eikä niiden yksiköillä ole merkitystä.",
        "caution": "Painotettu F1 voi suosia enemmistöluokkaa; macro-F1 antaa luokille yhtäläisen painon. F1 ei huomioi true negative -havaintoja.",
    },
    "balanced_accuracy": {
        "name": "Balanced accuracy", "definition": "Luokkakohtaisten recall-arvojen makro-keskiarvo.",
        "calculation": "Luokkakohtaisten TP/(TP+FN)-arvojen keskiarvo.",
        "interpretation": "Vertaa luokkien tunnistamista tasapainoisemmin kuin tavallinen accuracy.",
        "use": "Epätasapainoiset luokat, kun jokaisen luokan löytyminen on tärkeää.",
        "caution": "Ei kerro virheiden kustannuksesta tai ennustetun positiivisen luokan precisionista; pieni aineisto tekee arviosta epävakaan.",
    },
    "roc_auc": {
        "name": "ROC-AUC", "definition": "Luokkien erottelukykyä mittaava ROC-käyrän pinta-ala; multiclassissa makro OVR.",
        "calculation": "True positive rate vs. false positive rate eri todennäköisyysrajoilla, pinta-ala.",
        "interpretation": "Suurempi arvo kuvaa parempaa järjestystä/erottelua arvioiduissa luokissa, ei yhtä käyttörajaa.",
        "use": "Kun halutaan vertailla todennäköisyyksien järjestystä eri raja-arvoilla.",
        "caution": "Hyvin harvinaisessa positiivisessa luokassa ROC-AUC voi näyttää kohtuulliselta myös silloin, kun precision on käyttökelvoton; tarkastele PR-AUC:tä ja luokkajakaumaa.",
    },
    "pr_auc": {
        "name": "PR-AUC / Average precision", "definition": "Precision-recall-käyrän yhteenveto, jossa positiivisen luokan precision ja recall vaihtelevat raja-arvon mukana.",
        "calculation": "Average precision on recall-painotettu precision-käyrän yhteenveto; multiclassissa makro OVR.",
        "interpretation": "Suurempi arvo tarkoittaa parempaa positiivisen luokan löytämisen ja virhehälytysten kompromissia.",
        "use": "Harvinaisen positiivisen luokan arviointiin ROC-AUC:n rinnalla.",
        "caution": "Tulos riippuu positiivisen luokan määritelmästä ja luokkajakaumasta; multiclass-luku on OVR-makro.",
    },
    "log_loss": {
        "name": "Log loss", "definition": "Todennäköisyysennusteiden rangaistus, joka painottaa erityisesti itsevarmoja vääriä ennusteita.",
        "calculation": "Luokan negatiivisten log-todennäköisyyksien keskiarvo.",
        "interpretation": "Pienempi on parempi; arvo ei ole rajattu yläpuolelta.",
        "use": "Kun luokkatodennäköisyyksien laatu on tärkeä ja kalibrointi kiinnostaa.",
        "caution": "Riippuu luokkajakaumasta ja todennäköisyyksien kalibroinnista; ei ole suoraan sama kuin luokittelutarkkuus.",
    },
    "mae": {
        "name": "MAE", "definition": "Ennusteiden absoluuttisten virheiden keskiarvo.",
        "calculation": "Mean(|ennuste − toteuma|).", "interpretation": "Pienempi on parempi; yksikkö on sama kuin kohdemuuttujalla.",
        "use": "Kun halutaan keskimääräinen virhe alkuperäisissä mittayksiköissä ja kohtuullinen kestävyys ääriarvoille.",
        "caution": "Kaikki virheet painavat lineaarisesti; MAE ei kerro virheen suuntaa tai jakaumaa.",
    },
    "mse": {
        "name": "MSE", "definition": "Virheiden neliöiden keskiarvo.",
        "calculation": "Mean((ennuste − toteuma)²).", "interpretation": "Pienempi on parempi; yksikkö on kohdemuuttujan yksikön neliö.",
        "use": "Kun suurille virheille halutaan selvästi suurempi rangaistus.",
        "caution": "Herkkä ääriarvoille ja vaikeampi tulkita kohteen alkuperäisessä mittayksikössä.",
    },
    "rmse": {
        "name": "RMSE", "definition": "MSE:n neliöjuuri.",
        "calculation": "sqrt(Mean((ennuste − toteuma)²)).", "interpretation": "Pienempi on parempi; yksikkö on sama kuin kohdemuuttujalla.",
        "use": "Kun suurten virheiden pitää painaa MAE:tä enemmän mutta yksikön tulee pysyä tulkittavana.",
        "caution": "Poikkeavat virheet vaikuttavat voimakkaasti; arvo riippuu kohteen skaalasta.",
    },
    "r2": {
        "name": "R²", "definition": "Vertaa mallin neliövirhettä keskiarvon käyttävään vakioennusteeseen.",
        "calculation": "1 − mallin neliövirhesumma / vakioennusteen neliövirhesumma.",
        "interpretation": "Suurempi on suhteellisesti parempi; negatiivinen arvo tarkoittaa vertailua heikompaa tulosta tässä arviointijoukossa.",
        "use": "Kun halutaan suhteuttaa neliövirhe saman aineiston keskiarvobaselineen.",
        "caution": "Ei kerro virheen yksikköä eikä ole universaalisti hyvä/huono raja; riippuu arviointijoukosta ja voi olla negatiivinen.",
    },
    "median_absolute_error": {
        "name": "Median absolute error", "definition": "Absoluuttisten ennustevirheiden mediaani.",
        "calculation": "Median(|ennuste − toteuma|).", "interpretation": "Pienempi on parempi; kohteen sama mittayksikkö.",
        "use": "Kun halutaan tyypillinen virhe, jota yksittäiset suuret virheet eivät hallitse.",
        "caution": "Ei kuvaa suurten virheiden määrää tai häntäriskiä; tarkastele rinnalla RMSE:tä.",
    },
    "mape": {
        "name": "MAPE", "definition": "Absoluuttisen virheen suhde toteuman itseisarvoon prosentteina.",
        "calculation": "100 × mean(|ennuste − toteuma| / |toteuma|).", "interpretation": "Pienempi on parempi; esitetään prosentteina.",
        "use": "Vain kun kohde ei saa olla nolla/lähellä nollaa ja suhteellinen virhe on mielekäs.",
        "caution": "Nolla tekee määritelmästä mahdottoman ja pienet toteumat räjäyttävät arvon; epäsymmetrinen ja voi vääristää vertailua.",
    },
}


def compute_metrics(
    y_true: Any,
    y_pred: Any,
    task: str,
    *,
    y_proba: Any | None = None,
    y_score: Any | None = None,
    classes: list[Any] | np.ndarray | None = None,
    positive_label: Any | None = None,
) -> dict[str, Any]:
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.ndim != 1 or prediction.ndim != 1 or len(truth) != len(prediction) or not len(truth):
        raise ValueError("y_true and y_pred must be non-empty one-dimensional arrays of equal length")
    notes: list[str] = []
    if task == CLASSIFICATION:
        labels = list(classes) if classes is not None else list(pd.unique(np.concatenate([truth, prediction])))
        for value in pd.unique(np.concatenate([truth, prediction])):
            if not any(value == known for known in labels):
                labels.append(value)
        counts = pd.Series(truth).value_counts(dropna=False)
        positive_share = float(counts.min() / counts.sum()) if len(counts) and counts.sum() else None
        matrix = confusion_matrix(truth, prediction, labels=labels)
        true_support = matrix.sum(axis=1)
        predicted_support = matrix.sum(axis=0)
        true_positive = np.diag(matrix)
        per_class_precision = np.divide(true_positive, predicted_support, out=np.zeros_like(true_positive, dtype=float), where=predicted_support != 0)
        per_class_recall = np.divide(true_positive, true_support, out=np.zeros_like(true_positive, dtype=float), where=true_support != 0)
        per_class_f1 = np.divide(
            2 * per_class_precision * per_class_recall,
            per_class_precision + per_class_recall,
            out=np.zeros_like(per_class_precision, dtype=float),
            where=(per_class_precision + per_class_recall) != 0,
        )
        per_class_support = [int(np.sum(truth == label)) for label in labels]
        result: dict[str, Any] = {
            "accuracy": float(accuracy_score(truth, prediction)),
            "precision": float(precision_score(truth, prediction, average="weighted", zero_division=0)),
            "recall": float(recall_score(truth, prediction, average="weighted", zero_division=0)),
            "f1": float(f1_score(truth, prediction, average="weighted", zero_division=0)),
            "precision_macro": float(precision_score(truth, prediction, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(truth, prediction, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(truth, prediction, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "roc_auc": None,
            "pr_auc": None,
            "log_loss": None,
            "majority_accuracy_baseline": float(counts.max() / counts.sum()),
            "minority_class_share": positive_share,
            "confusion_matrix": matrix.tolist(),
            "class_labels": [str(label) for label in labels],
            "per_class_metrics": [
                {
                    "class": str(label),
                    "precision": float(per_class_precision[index]),
                    "recall": float(per_class_recall[index]),
                    "f1": float(per_class_f1[index]),
                    "support": per_class_support[index],
                }
                for index, label in enumerate(labels)
            ],
            "metric_notes": notes,
        }
        if positive_share is not None and positive_share <= 0.10:
            notes.append("Accuracya verrataan enemmistöluokan baselineen; harvinaisen luokan recall/precision ja PR-AUC ovat tärkeitä.")
        probabilities = None if y_proba is None else np.asarray(y_proba, dtype=float)
        scores = None if y_score is None else np.asarray(y_score, dtype=float)
        score_classes = list(classes) if classes is not None else labels
        if probabilities is not None and (
            probabilities.ndim != 2 or probabilities.shape[0] != len(truth)
            or probabilities.shape[1] != len(score_classes)
        ):
            raise ValueError("y_proba columns must align with the provided classes")
        if scores is not None and (
            scores.ndim not in {1, 2} or scores.shape[0] != len(truth)
            or (scores.ndim == 2 and scores.shape[1] != len(score_classes))
            or (scores.ndim == 1 and len(score_classes) != 2)
        ):
            raise ValueError("y_score must be a binary score vector or a class-aligned score matrix")
        if probabilities is None and scores is None:
            notes.append("ROC-AUC ja PR-AUC vaativat todennäköisyydet tai ranking-pisteet; log loss vaatii todennäköisyydet.")
            return result
        if not set(pd.unique(truth)).issubset(set(score_classes)):
            notes.append("Arviointikohteessa on luokka, jota koulutusosassa ei ollut; todennäköisyys- ja ranking-mittareita ei lasketa.")
            return result
        ranking_values = probabilities if probabilities is not None else scores
        if ranking_values is None:
            return result
        if len(score_classes) == 2:
            positive = positive_label if positive_label in score_classes else score_classes[-1]
            positive_index = score_classes.index(positive)
            binary_truth = (truth == positive).astype(int)
            if scores is not None and probabilities is None:
                if scores.ndim == 1:
                    positive_scores = scores if positive_index == 1 else -scores
                else:
                    positive_scores = scores[:, positive_index]
            else:
                positive_scores = ranking_values[:, positive_index]
            positive_scores = np.asarray(positive_scores, dtype=float)
            if len(np.unique(binary_truth)) == 2:
                result["roc_auc"] = float(roc_auc_score(binary_truth, positive_scores))
                result["pr_auc"] = float(average_precision_score(binary_truth, positive_scores))
        elif len(score_classes) > 2 and ranking_values is not None and ranking_values.ndim == 2:
            try:
                result["roc_auc"] = float(roc_auc_score(truth, ranking_values, labels=score_classes, multi_class="ovr", average="macro"))
                one_vs_rest = np.column_stack([(truth == label).astype(int) for label in score_classes])
                result["pr_auc"] = float(average_precision_score(one_vs_rest, ranking_values, average="macro"))
            except ValueError as error:
                notes.append(f"Multiclass ROC/PR-AUC ei ollut määriteltävissä tällä arviointijoukolla: {error}")
        if probabilities is not None:
            try:
                result["log_loss"] = float(log_loss(truth, probabilities, labels=score_classes))
            except ValueError as error:
                notes.append(f"Log loss ei ollut määriteltävissä tällä arviointijoukolla: {error}")
        else:
            notes.append("Log loss vaatii luokkatodennäköisyydet; tämä malli palauttaa päätöspisteet.")
        return result
    if task != REGRESSION:
        raise ValueError("task must be classification or regression")
    try:
        numeric_truth = np.asarray(truth, dtype=float)
        numeric_prediction = np.asarray(prediction, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("regression metrics require numeric targets and predictions") from error
    if not np.isfinite(numeric_truth).all() or not np.isfinite(numeric_prediction).all():
        raise ValueError("regression metrics require finite values")
    absolute_errors = np.abs(numeric_truth - numeric_prediction)
    zero_targets = np.isclose(numeric_truth, 0.0)
    mape = None if np.any(zero_targets) else float(mean_absolute_percentage_error(numeric_truth, numeric_prediction) * 100)
    if np.any(zero_targets):
        notes.append("MAPE jätettiin laskematta, koska toteuma sisältää nollan; pienet arvot voivat muuten tehdä prosentista epävakaan.")
    return {
        "mae": float(mean_absolute_error(numeric_truth, numeric_prediction)),
        "mse": float(mean_squared_error(numeric_truth, numeric_prediction)),
        "rmse": float(np.sqrt(mean_squared_error(numeric_truth, numeric_prediction))),
        "r2": float(r2_score(numeric_truth, numeric_prediction)) if len(numeric_truth) >= 2 else None,
        "median_absolute_error": float(median_absolute_error(numeric_truth, numeric_prediction)),
        "mape": mape,
        "absolute_errors": absolute_errors.tolist(),
        "metric_notes": notes,
    }


def analyze_generalization(
    train_score: float,
    validation_score: float,
    baseline_score: float,
    *,
    higher_is_better: bool,
    gap_tolerance: float | None = None,
) -> dict[str, Any]:
    if gap_tolerance is not None and (not np.isfinite(gap_tolerance) or gap_tolerance < 0):
        raise ValueError("gap_tolerance must be a finite non-negative user-selected value or None")
    gap = float(train_score - validation_score if higher_is_better else validation_score - train_score)
    worse_than_baseline = validation_score < baseline_score if higher_is_better else validation_score > baseline_score
    both_weak = (train_score <= baseline_score and validation_score <= baseline_score) if higher_is_better else (train_score >= baseline_score and validation_score >= baseline_score)
    if gap_tolerance is not None and gap > gap_tolerance:
        status = "possible_overfitting"
        interpretation = f"Training–validation-ero on {gap:.4g}, yli valitsemasi tarkastelurajan {gap_tolerance:.4g}; tämä voi viitata ylisovittamiseen tai epävakaaseen validointiin."
    elif both_weak:
        status = "possible_underfitting"
        interpretation = "Sekä koulutus- että CV-tulos eivät ylitä yksinkertaista baselinea; tarkista piirteet, ongelman määrittely ja mallin kapasiteetti."
    elif gap_tolerance is None:
        status = "no_threshold"
        interpretation = f"Training–validation-ero on {gap:.4g}; yleispätevää rajaa ei käytetä. Pieni ero ei takaa hyödyllistä mallia — vertaa baselineen ja mittarin käyttötilanteeseen."
    elif worse_than_baseline:
        status = "below_baseline"
        interpretation = "CV-tulos jää yksinkertaisesta baseline-mallista; tasainen yleistyminen ei yksin tarkoita hyödyllistä ennustetta."
    else:
        status = "reasonable_candidate"
        interpretation = "CV-tulos ylittää baseline-vertailun eikä ylitä valittua erorajaa; tämä on ehdokas jatkotarkasteluun, ei suorituskykytakuu."
    return {
        "train_score": float(train_score),
        "validation_score": float(validation_score),
        "baseline_score": float(baseline_score),
        "generalization_gap": gap,
        "gap_tolerance": gap_tolerance,
        "status": status,
        "interpretation": interpretation,
    }


def cross_validated_predictions(
    experiment: dict[str, Any],
    model_key: str,
    *,
    positive_label: Any | None = None,
) -> dict[str, Any]:
    if model_key not in experiment.get("models", {}):
        raise ValueError(f"unknown candidate model: {model_key!r}")
    split = experiment["_split_data"]
    X_train, y_train = split.X_train, split.y_train
    groups = split.groups_train if experiment["strategy"] == "group" else None
    classes = np.unique(y_train.to_numpy()).tolist() if experiment["task"] == CLASSIFICATION else []
    records: list[tuple[int, Any, Any, np.ndarray | None, np.ndarray | None]] = []
    for train_indices, validation_indices in experiment["_cv_splitter"].split(X_train, y_train, groups):
        estimator = cast(Any, clone(experiment["models"][model_key]["pipeline"]))
        estimator.fit(X_train.iloc[train_indices], y_train.iloc[train_indices])
        predictions = estimator.predict(X_train.iloc[validation_indices])
        probabilities = None
        decision_scores = None
        if experiment["task"] == CLASSIFICATION:
            fitted_model = estimator.named_steps["model"]
            model_classes = list(fitted_model.classes_)
            if hasattr(estimator, "predict_proba"):
                raw_probabilities = estimator.predict_proba(X_train.iloc[validation_indices])
                probabilities = np.zeros((len(validation_indices), len(classes)), dtype=float)
                for index, label in enumerate(model_classes):
                    if label in classes:
                        probabilities[:, classes.index(label)] = raw_probabilities[:, index]
            elif hasattr(estimator, "decision_function"):
                raw_scores = np.asarray(estimator.decision_function(X_train.iloc[validation_indices]), dtype=float)
                if raw_scores.ndim == 1 and len(model_classes) == 2:
                    raw_scores = np.column_stack([-raw_scores, raw_scores])
                decision_scores = np.zeros((len(validation_indices), len(classes)), dtype=float)
                for index, label in enumerate(model_classes):
                    if label in classes:
                        decision_scores[:, classes.index(label)] = raw_scores[:, index]
        for offset, row_index in enumerate(validation_indices):
            records.append((
                int(row_index), y_train.iloc[row_index], predictions[offset],
                probabilities[offset] if probabilities is not None else None,
                decision_scores[offset] if decision_scores is not None else None,
            ))
    if not records:
        raise ValueError("the selected validation strategy produced no validation rows")
    records.sort(key=lambda row: row[0])
    y_true = np.asarray([row[1] for row in records])
    y_pred = np.asarray([row[2] for row in records])
    y_proba = np.vstack([cast(np.ndarray, row[3]) for row in records]) if records[0][3] is not None else None
    y_score = np.vstack([cast(np.ndarray, row[4]) for row in records]) if records[0][4] is not None else None
    positions = [int(split.train_positions[row[0]]) for row in records]
    metrics = compute_metrics(y_true, y_pred, experiment["task"], y_proba=y_proba, y_score=y_score, classes=classes or None, positive_label=positive_label)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "y_score": y_score,
        "classes": classes,
        "row_positions": positions,
        "metrics": metrics,
        "validation_kind": "cross-validation folds",
    }


def learning_curve_data(experiment: dict[str, Any], model_key: str, *, points: int = 5) -> pd.DataFrame:
    if model_key not in experiment.get("models", {}):
        raise ValueError(f"unknown candidate model: {model_key!r}")
    if not 3 <= int(points) <= 8:
        raise ValueError("learning-curve points must be between 3 and 8")
    split = experiment["_split_data"]
    fractions = np.linspace(0.3, 1.0, int(points))
    train_sizes, train_scores, validation_scores = learning_curve(
        experiment["models"][model_key]["pipeline"],
        split.X_train,
        split.y_train,
        train_sizes=fractions,
        cv=experiment["_cv_splitter"],
        scoring=experiment["scoring"],
        groups=split.groups_train if experiment["strategy"] == "group" else None,
        n_jobs=1,
        pre_dispatch=1,
        shuffle=False,
        error_score="raise",
    )
    direction = experiment["higher_is_better"]
    if not direction:
        train_scores = -train_scores
        validation_scores = -validation_scores
    return pd.DataFrame({
        "training_rows": train_sizes.astype(int),
        "train_score_mean": np.mean(train_scores, axis=1),
        "train_score_std": np.std(train_scores, axis=1, ddof=1) if train_scores.shape[1] > 1 else np.zeros(len(train_sizes)),
        "validation_score_mean": np.mean(validation_scores, axis=1),
        "validation_score_std": np.std(validation_scores, axis=1, ddof=1) if validation_scores.shape[1] > 1 else np.zeros(len(train_sizes)),
    })


def evaluate_final_test(
    experiment: dict[str, Any],
    model_key: str,
    *,
    positive_label: Any | None = None,
) -> dict[str, Any]:
    """Evaluate the frozen selected candidate once on its untouched holdout."""
    if model_key not in experiment.get("models", {}):
        raise ValueError(f"unknown candidate model: {model_key!r}")
    evaluated = experiment.get("final_test_evaluated_model")
    if evaluated is not None and evaluated != model_key:
        raise ValueError("final test was already evaluated for another model; do not use it to select models")
    if evaluated == model_key:
        return experiment["final_test_result"]
    split = experiment["_split_data"]
    pipeline = experiment["models"][model_key]["pipeline"]
    predictions = pipeline.predict(split.X_test)
    probabilities = None
    scores = None
    classes = None
    if experiment["task"] == CLASSIFICATION:
        classes = list(pipeline.named_steps["model"].classes_)
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(split.X_test)
        elif hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(split.X_test)
    metrics = compute_metrics(
        split.y_test, predictions, experiment["task"],
        y_proba=probabilities, y_score=scores, classes=classes, positive_label=positive_label,
    )
    result = {
        "final_test": True,
        "model_key": model_key,
        "model_name": experiment["models"][model_key]["model_name"],
        "rows": len(split.y_test),
        "metrics": metrics,
        "y_true": split.y_test.to_numpy(copy=True),
        "y_pred": np.asarray(predictions),
        "y_proba": probabilities,
        "y_score": scores,
        "classes": classes,
        "positive_label": positive_label,
        "row_positions": split.test_positions.tolist(),
    }
    experiment["final_test_evaluated_model"] = model_key
    experiment["final_test_result"] = result
    return result


def permutation_feature_importance(
    experiment: dict[str, Any],
    model_key: str,
    *,
    n_repeats: int = 5,
) -> pd.DataFrame:
    if experiment.get("final_test_evaluated_model") != model_key:
        raise ValueError("permutation importance is available only after final test evaluation of the locked model")
    if not 2 <= int(n_repeats) <= 10:
        raise ValueError("n_repeats must be between 2 and 10")
    split = experiment["_split_data"]
    scorer = experiment["scoring"]
    result = permutation_importance(
        experiment["models"][model_key]["pipeline"],
        split.X_test,
        split.y_test,
        scoring=scorer,
        n_repeats=int(n_repeats),
        random_state=experiment["random_state"],
        n_jobs=1,
    )
    table = pd.DataFrame({
        "feature": split.X_test.columns.astype(str),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False, ignore_index=True)
    table.attrs["limitations"] = (
        "Permutaatioarvo mittaa tämän lukitun mallin riippuvuutta piirteestä testijoukossa; "
        "korreloituneet piirteet voivat jakaa tai peittää tärkeyttä. Tärkeys ei osoita syy-yhteyttä."
    )
    table.attrs["evaluation_data"] = "final held-out test set"
    return table


def model_interpretation(experiment: dict[str, Any], model_key: str) -> dict[str, Any]:
    if model_key not in experiment.get("models", {}):
        raise ValueError(f"unknown candidate model: {model_key!r}")
    pipeline = experiment["models"][model_key]["pipeline"]
    estimator = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_)
        if coefficients.ndim == 1:
            coefficients = coefficients.reshape(1, -1)
        labels = list(getattr(estimator, "classes_", ["kohde"]))
        records = []
        for row_index, values in enumerate(coefficients):
            label = labels[row_index] if row_index < len(labels) else row_index
            records.extend({"feature": str(name), "class": str(label), "coefficient": float(value)} for name, value in zip(feature_names, values))
        return {
            "kind": "coefficients",
            "table": pd.DataFrame(records),
            "limitations": "Kerroin kuvaa mallin ehdollista lineaarista vaikutusta muunnettujen piirteiden mittakaavassa, ei syy-yhteyttä. Skaalaus ja korreloituneet piirteet vaikuttavat tulkintaan.",
        }
    if hasattr(estimator, "feature_importances_"):
        table = pd.DataFrame({"feature": feature_names.astype(str), "importance": estimator.feature_importances_}).sort_values("importance", ascending=False, ignore_index=True)
        return {
            "kind": "tree_importance",
            "table": table,
            "limitations": "Puun impurity-importance voi suosia useita mahdollisia jakokohtia tarjoavia piirteitä; korreloituneet piirteet jakavat tärkeyttä. Tärkeys ei ole syy-yhteys.",
        }
    return {
        "kind": "permutation_after_test",
        "table": None,
        "limitations": "Mallilla ei ole suoraan tulkittavia kertoimia tai puuimportancea. Valitse malli ja lukitse se ennen testijoukkoon perustuvaa permutaatiotärkeyttä.",
    }
