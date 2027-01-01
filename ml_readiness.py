from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


TASK_TYPES = {None, "classification", "regression"}
MODEL_FAMILIES = {"other", "linear", "distance", "tree"}


def _dtype_family(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def compare_dataset_schemas(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, Any]:
    """Compare input schemas without examining row values beyond declared dtypes."""
    if not reference.columns.is_unique or not candidate.columns.is_unique:
        raise ValueError("Schema comparison requires unique column names")
    missing = [column for column in reference.columns if column not in candidate.columns]
    unexpected = [column for column in candidate.columns if column not in reference.columns]
    mismatches = []
    for column in reference.columns.intersection(candidate.columns, sort=False):
        reference_series, candidate_series = reference[column], candidate[column]
        reference_family, candidate_family = _dtype_family(reference_series), _dtype_family(candidate_series)
        if reference_family != candidate_family:
            mismatches.append({
                "column": str(column),
                "reference_dtype": str(reference_series.dtype),
                "candidate_dtype": str(candidate_series.dtype),
                "reference_family": reference_family,
                "candidate_family": candidate_family,
            })
    return {
        "missing_columns": [str(column) for column in missing],
        "unexpected_columns": [str(column) for column in unexpected],
        "dtype_mismatches": mismatches,
        "compatible": not missing and not mismatches,
    }


def _check(key: str, title: str, status: str, evidence: str, recommendation: str, columns: list[str] | None = None, **details: Any) -> dict[str, Any]:
    return {
        "key": key,
        "title": title,
        "status": status,
        "evidence": evidence,
        "recommendation": recommendation,
        "columns": columns or [],
        **details,
    }


def _identifier_candidates(
    frame: pd.DataFrame,
    feature_columns: list[str],
    unique_ratio_threshold: float,
    min_rows: int,
) -> dict[str, str]:
    rows = len(frame)
    flagged: dict[str, str] = {}
    for column in feature_columns:
        series = frame[column]
        non_null = series.dropna()
        unique_ratio = float(non_null.nunique(dropna=True) / len(non_null)) if len(non_null) else 0.0
        tokens = [token for token in re.split(r"[^a-z0-9]+", str(column).casefold()) if token]
        name_hint = any(token in {"id", "key", "uuid", "guid"} for token in tokens) or str(column).casefold().endswith(("id", "key", "code"))
        if name_hint or (rows >= min_rows and unique_ratio >= unique_ratio_threshold):
            reason = "identifier-like column name" if name_hint else f"{unique_ratio:.1%} distinct among non-null values (review threshold {unique_ratio_threshold:.1%})"
            flagged[str(column)] = reason
    return flagged


def _leakage_name_hints(columns: list[str], target: str | None) -> list[str]:
    warning_tokens = {"after", "future", "post", "outcome", "result", "label", "target", "actual", "realized"}
    target_tokens = {token for token in re.split(r"[^a-z0-9]+", str(target).casefold()) if token} if target is not None else set()
    hints = []
    for column in columns:
        tokens = {token for token in re.split(r"[^a-z0-9]+", str(column).casefold()) if token}
        if tokens & warning_tokens or (column != target and target_tokens and tokens & target_tokens):
            hints.append(str(column))
    return hints


def analyze_ml_readiness(
    frame: pd.DataFrame,
    *,
    target: str | None = None,
    task_type: str | None = None,
    model_family: str = "other",
    cardinality_threshold: int = 50,
    correlation_threshold: float = 0.95,
    minority_share_threshold: float = 0.10,
    comparison_frame: pd.DataFrame | None = None,
    correlation_columns: list[Any] | None = None,
    max_correlation_columns: int = 50,
    identifier_unique_ratio_threshold: float = 0.98,
    identifier_min_rows: int = 10,
) -> dict[str, Any]:
    """Return evidence-based preparation checks; these are not a model score or guarantee."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("ML readiness analysis requires unique column names")
    if task_type not in TASK_TYPES:
        raise ValueError("task_type must be classification, regression, or None")
    if model_family not in MODEL_FAMILIES:
        raise ValueError(f"model_family must be one of {sorted(MODEL_FAMILIES)}")
    if target is not None and target not in frame.columns:
        raise ValueError(f"target column not found: {target}")
    if cardinality_threshold < 2:
        raise ValueError("cardinality_threshold must be at least 2")
    if not 0 < correlation_threshold <= 1:
        raise ValueError("correlation_threshold must be greater than 0 and at most 1")
    if not 0 <= minority_share_threshold < 1:
        raise ValueError("minority_share_threshold must be between 0 and 1")
    if max_correlation_columns < 2:
        raise ValueError("max_correlation_columns must be at least 2")
    if not 0 <= identifier_unique_ratio_threshold <= 1:
        raise ValueError("identifier_unique_ratio_threshold must be between 0 and 1")
    if identifier_min_rows < 2:
        raise ValueError("identifier_min_rows must be at least 2")
    if comparison_frame is not None and not comparison_frame.columns.is_unique:
        raise ValueError("Holdout schema comparison requires unique column names")

    rows = len(frame)
    feature_columns = [column for column in frame.columns if column != target]
    numeric_features = [
        column for column in feature_columns
        if pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])
    ]
    categorical_features = [
        column for column in feature_columns
        if pd.api.types.is_object_dtype(frame[column])
        or pd.api.types.is_string_dtype(frame[column])
        or isinstance(frame[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(frame[column])
    ]
    missing_features = {
        str(column): int(frame[column].isna().sum())
        for column in feature_columns if frame[column].isna().any()
    }
    constants = [str(column) for column in feature_columns if frame[column].nunique(dropna=True) <= 1]
    high_cardinality = [
        str(column) for column in categorical_features
        if int(frame[column].nunique(dropna=True)) >= cardinality_threshold
    ]

    id_candidates = _identifier_candidates(
        frame, feature_columns, identifier_unique_ratio_threshold, identifier_min_rows
    )
    id_columns = list(id_candidates)

    if correlation_columns is None:
        checked_numeric_features = numeric_features[:max_correlation_columns]
    else:
        if not isinstance(correlation_columns, list):
            raise ValueError("correlation_columns must be a list of numeric column names")
        if len(correlation_columns) > max_correlation_columns:
            raise ValueError(f"Choose at most {max_correlation_columns} numeric columns for correlation analysis")
        if len(correlation_columns) != len(set(correlation_columns)):
            raise ValueError("correlation_columns cannot contain duplicates")
        invalid_numeric = [column for column in correlation_columns if column not in numeric_features]
        if invalid_numeric:
            raise ValueError(f"Correlation selection must contain numeric feature columns only: {invalid_numeric}")
        checked_numeric_features = list(correlation_columns)
    correlation_pairs: list[tuple[str, str, float]] = []
    if len(checked_numeric_features) >= 2:
        numeric = frame[checked_numeric_features].replace([np.inf, -np.inf], np.nan)
        correlations = numeric.corr(method="pearson", min_periods=2)
        for row_index, left in enumerate(checked_numeric_features):
            for right in checked_numeric_features[row_index + 1:]:
                value = correlations.loc[left, right]
                if pd.notna(value) and abs(float(value)) >= correlation_threshold:
                    correlation_pairs.append((str(left), str(right), float(value)))

    leakage_hints = _leakage_name_hints(feature_columns, target)
    exact_duplicates = int(frame.duplicated().sum()) if rows and frame.shape[1] else 0
    checks: list[dict[str, Any]] = []

    checks.append(_check(
        "target", "Kohdemuuttuja", "informational",
        f"Valittu kohde: {target}." if target is not None else "Kohdemuuttujaa ei ole valittu; luokkakohtaisia tarkistuksia ei tehdä.",
        "Valitse ennustettava kenttä ja määritä tehtävä ennen luokkajakauman tai kohteen soveltuvuuden tulkintaa." if target is None else "Varmista, että kohde vastaa ennustehetkellä tunnettavaa lopputulosta.",
        [str(target)] if target is not None else [],
    ))

    if target is None:
        target_missing_status = "informational"
        target_missing_evidence = "Kohdetta ei valittu; kohteen puuttuvuutta ei arvioida."
    else:
        target_missing_count = int(frame[target].isna().sum())
        target_missing_status = "potential_issue" if target_missing_count else "informational"
        target_missing_evidence = f"Kohteesta puuttuu {target_missing_count} / {rows} arvoa."
    checks.append(_check(
        "target_missing", "Kohteen puuttuvat arvot", target_missing_status, target_missing_evidence,
        "Selvitä puuttuvat kohdearvot. Ohjatussa opetuksessa poista tai käsittele kohteettomat rivit vain perustellulla säännöllä." if target is not None and target_missing_status != "informational" else "",
        [str(target)] if target is not None else [],
    ))

    checks.append(_check(
        "feature_missing", "Piirteiden puuttuvat arvot", "review" if missing_features else "informational",
        ", ".join(f"{column}: {count}" for column, count in missing_features.items()) if missing_features else "Valituissa piirteissä ei havaittu puuttuvia arvoja.",
        "Valitse mallin hyväksymä käsittely. Sovita imputointiarvot vain koulutusosasta ja käytä samoja arvoja holdout-dataan." if missing_features else "Tarkista vielä, ettei sovellus- tai domain-kohtaisia puuttumiskoodeja ole jäänyt tavallisiksi arvoiksi.",
        list(missing_features),
    ))
    checks.append(_check(
        "categorical_encoding", "Kategoristen piirteiden koodaus", "review" if categorical_features else "informational",
        ", ".join(map(str, categorical_features)) if categorical_features else "Kategorisia piirteitä ei tunnistettu.",
        "Valitse mallille sopiva koodaus ja määritä tuntemattomien luokkien toiminta. Korkeakardinaliteettiset piirteet voivat vaatia muuta kuin one-hot-koodausta." if categorical_features else "Ei koodausehdotusta nykyisestä profiilista.",
        list(map(str, categorical_features)),
    ))

    if model_family in {"linear", "distance"} and numeric_features:
        scale_status = "review"
        scale_evidence = f"{model_family}-malliperhe on yleensä herkkä numeeristen piirteiden mittakaavalle: {', '.join(map(str, numeric_features))}."
        scale_recommendation = "Arvioi Standard-, Robust- tai MinMax-skaalaus. Sovita parametrit vain koulutusosasta."
    elif model_family == "tree" and numeric_features:
        scale_status = "informational"
        scale_evidence = "Puupohjaiset menetelmät eivät yleensä tarvitse numeeristen piirteiden skaalausta; nykyinen data ei osoita tarvetta pakolliselle skaalaukselle."
        scale_recommendation = "Skaalaa vain, jos muu jatkokäsittely tai valittu algoritmi sitä edellyttää."
    elif numeric_features:
        scale_status = "informational"
        scale_evidence = f"Numeerisia piirteitä: {len(numeric_features)}; malliperhe ei ole valittu tai yleistä skaalaustarvetta ei päätellä."
        scale_recommendation = "Päätä skaalaus malliperheen ja piirteiden mittayksiköiden perusteella."
    else:
        scale_status = "informational"
        scale_evidence = "Skaalattavia numeerisia piirteitä ei tunnistettu."
        scale_recommendation = "Tarkista epäilyttävästi tekstiksi tallennetut numerot sarakeprofiilista."
    checks.append(_check("feature_scaling", "Numeeristen piirteiden skaalaus", scale_status, scale_evidence, scale_recommendation, list(map(str, numeric_features))))

    checks.append(_check(
        "constant_features", "Vakiopiirteet", "potential_issue" if constants else "informational",
        ", ".join(constants) if constants else "Vakiopiirteitä ei havaittu valituissa syötepiirteissä.",
        "Tarkista, ovatko sarakkeet tyhjiä tai vakioita lähdevirheen vuoksi; harkitse poistamista mallin piirrejoukosta, älä schema-tasolta automaattisesti.",
        constants,
    ))
    checks.append(_check(
        "high_cardinality", "Korkea kardinaliteetti", "review" if high_cardinality else "informational",
        (f"Käyttäjän tarkasteluraja ≥ {cardinality_threshold} uniikkia luokkaa: " + ", ".join(high_cardinality)) if high_cardinality else f"Yksikään kategorinen piirre ei saavuta käyttäjän rajaa ≥ {cardinality_threshold} luokkaa.",
        "Raja on konfiguroitava tarkasteluvihje, ei yleispätevä ongelmaraja. Tarkista harvinaiset luokat, tunnisteet ja encoding-vaihtoehdot.",
        high_cardinality,
        review_threshold=cardinality_threshold,
    ))

    correlation_scope = f"Tarkasteltiin {len(checked_numeric_features)} / {len(numeric_features)} numeerista piirrettä."
    if correlation_pairs:
        correlation_evidence = "; ".join(f"{left} / {right}: {value:.3f}" for left, right, value in correlation_pairs)
    elif len(checked_numeric_features) >= 2:
        correlation_evidence = f"Valitut piirreparit eivät ylittäneet käyttäjän |r| ≥ {correlation_threshold:g} tarkastelurajaa."
    else:
        correlation_evidence = "Valitse vähintään kaksi numeerista piirrettä korrelaatiovertailuun."
    checks.append(_check(
        "correlated_features", "Vahvasti korreloivat numeeriset piirteet", "review" if correlation_pairs else "informational",
        f"{correlation_scope} {correlation_evidence}",
        "Tarkista multikollineaarisuus ja piirteiden semantiikka mallikohtaisesti. Korrelaatio ei osoita syy-seuraussuhdetta eikä yksin edellytä sarakkeen poistoa.",
        sorted({name for pair in correlation_pairs for name in pair[:2]}),
        pairs=[(left, right) for left, right, _ in correlation_pairs],
        review_threshold=correlation_threshold,
        columns_checked=list(map(str, checked_numeric_features)),
        columns_omitted=[str(column) for column in numeric_features if column not in checked_numeric_features],
    ))
    checks.append(_check(
        "identifier_candidates", "Mahdolliset tunnistesarakkeet", "review" if id_candidates else "informational",
        "; ".join(f"{column}: {reason}" for column, reason in id_candidates.items()) if id_candidates else f"Tunnistenimiä ei havaittu; yksilöllisyysraja ≥ {identifier_unique_ratio_threshold:.1%} vähintään {identifier_min_rows} rivillä ei täyttynyt.",
        "Varmista, pitäisikö tunnistetta käyttää ryhmittelyyn eikä mallipiirteenä. Tunnisteheuristiikka voi ohittaa tai väärin liputtaa sarakkeita.",
        id_columns,
        reasons=id_candidates,
        unique_ratio_threshold=identifier_unique_ratio_threshold,
        min_rows=identifier_min_rows,
    ))

    if target is not None and task_type == "classification":
        labels = frame[target].dropna()
        class_counts = labels.value_counts(dropna=False)
        if class_counts.empty:
            imbalance_status = "potential_issue"
            imbalance_evidence = "Kohteessa ei ole yhtään ei-puuttuvaa luokkamerkintää."
            class_shares: dict[str, float] = {}
        elif len(class_counts) < 2:
            imbalance_status = "potential_issue"
            imbalance_evidence = f"Havaittiin vain {len(class_counts)} kohdeluokka; luokittelun vertailu ei ole määritettävissä."
            class_shares = {str(key): float(value / len(labels)) for key, value in class_counts.items()}
        else:
            class_shares = {str(key): float(value / len(labels)) for key, value in class_counts.items()}
            minority_share = float(class_counts.min() / len(labels))
            imbalance_status = "review" if minority_share < minority_share_threshold else "informational"
            imbalance_evidence = f"Luokkia {len(class_counts)}; pienimmän luokan osuus {minority_share:.1%}; käyttäjän tarkasteluraja < {minority_share_threshold:.1%}."
        imbalance_recommendation = "Vertaa stratified-jakoa ja luokkakohtaisia mittareita; tasapainotus on sovitettava vain koulutusosassa." if imbalance_status != "informational" else "Tarkista edelleen, vastaako valittu mittari virheiden liiketoimintakustannuksia."
    elif target is not None and task_type == "regression":
        class_shares = {}
        if not pd.api.types.is_numeric_dtype(frame[target]):
            imbalance_status = "potential_issue"
            imbalance_evidence = f"Regressiokohteen tallennustyyppi on {frame[target].dtype}, ei numeerinen."
            imbalance_recommendation = "Tarkista, onko tehtävä luokittelu vai regressio ja muunna kohde vain määritellyn semantiikan perusteella."
        else:
            imbalance_status = "informational"
            imbalance_evidence = "Luokkatasapaino ei koske regressiokohdetta."
            imbalance_recommendation = "Tarkastele kohteen jakaumaa, ääriarvoja ja arviointimittaria tehtävän mukaan."
    else:
        class_shares = {}
        imbalance_status = "informational"
        imbalance_evidence = "Luokkatasapainoa ei arvioida ilman valittua luokittelukohdetta."
        imbalance_recommendation = "Valitse luokittelukohde ja tehtävä, jos luokkajakauman arviointi on tarpeen."
    checks.append(_check(
        "class_imbalance", "Kohteen luokkajakauma", imbalance_status, imbalance_evidence,
        imbalance_recommendation, [str(target)] if target is not None and task_type == "classification" else [],
        class_shares=class_shares, review_threshold=minority_share_threshold,
    ))

    if leakage_hints:
        leakage_evidence = "Nimivihjeitä tarkistettavaksi heuristiikalla (ei todiste vuodoista): " + ", ".join(leakage_hints)
    else:
        leakage_evidence = "Nimivihjeitä ei löytynyt; schema ei pysty sulkemaan pois ajallista, yksikkö- tai prosessivuotoa. Tarkistus on heuristinen."
    if exact_duplicates:
        leakage_evidence += f" Täsmällisiä duplikaattirivejä: {exact_duplicates}; satunnainen rivi-jako voi jakaa niitä eri osiin."
    checks.append(_check(
        "leakage_risks", "Mahdolliset datavuodon vihjeet", "review", leakage_evidence,
        "Tarkista ennustehetken tietojen saatavuus, tapahtumien aikaleimat ja entiteettiryhmitys. Tämä schema-pohjainen tarkistus ei todista vuotoa eikä sen puuttumista.",
        leakage_hints,
        exact_duplicate_rows=exact_duplicates,
    ))

    if comparison_frame is None:
        schema_status = "review"
        schema_evidence = "Erillistä validointi-/testiskeemaa ei annettu; yhden datasetin perusteella train/test-yhteensopivuutta ei voi todentaa."
        schema_details = None
    else:
        schema_details = compare_dataset_schemas(frame, comparison_frame)
        if schema_details["missing_columns"]:
            schema_status = "potential_issue"
        elif schema_details["unexpected_columns"] or schema_details["dtype_mismatches"]:
            schema_status = "review"
        else:
            schema_status = "informational"
        schema_evidence = (
            f"Puuttuvat: {schema_details['missing_columns'] or 'ei yhtään'}; "
            f"ylimääräiset: {schema_details['unexpected_columns'] or 'ei yhtään'}; "
            f"tietotyyppiperheen erot: {schema_details['dtype_mismatches'] or 'ei yhtään'}."
        )
    checks.append(_check(
        "train_test_consistency", "Train/test-skeeman yhteensopivuus", schema_status, schema_evidence,
        "Sovita muunnokset koulutusdataan ja käytä samoja parametreja; käsittele puuttuvat, ylimääräiset ja tyyppieroavat sarakkeet eksplisiittisesti.",
        (schema_details or {}).get("missing_columns", []),
        schema=schema_details,
    ))

    checks.append(_check(
        "limitations", "Tulkinnan rajat", "informational",
        "Valmiusarvio käyttää vain nykyisen DataFramen skeemaa ja arvoja. Se ei kouluta mallia eikä takaa mallin suorituskykyä tai yleistymistä.",
        "Vahvista suositukset domain-asiantuntemuksella ja arvioi valittu pipeline erillisellä, tarkoitukseen sopivalla validointi-/testiasetelmalla.",
    ))

    summary = {status: sum(item["status"] == status for item in checks) for status in ("informational", "review", "potential_issue")}
    return {
        "rows": rows,
        "columns": int(frame.shape[1]),
        "target": target,
        "task_type": task_type,
        "model_family": model_family,
        "checks": checks,
        "summary": summary,
        "recommendations": [item for item in checks if item["status"] in {"review", "potential_issue"}],
        "thresholds": {
            "cardinality_threshold": int(cardinality_threshold),
            "correlation_threshold": float(correlation_threshold),
            "minority_share_threshold": float(minority_share_threshold),
            "max_correlation_columns": int(max_correlation_columns),
            "identifier_unique_ratio_threshold": float(identifier_unique_ratio_threshold),
            "identifier_min_rows": int(identifier_min_rows),
        },
    }
