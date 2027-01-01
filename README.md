# Data Quality & Preparation Studio

Finnish-language Streamlit workspace for data profiling, cleaning, exploratory analysis, and preprocessing. The application keeps an immutable uploaded dataset beside an active working dataset and gives every committed transformation an ordered, replayable history. Before/After comparisons are used throughout the profiling, cleaning, correlation, and outlier workflows.

## Start the app

Requires Python 3.11 or newer.

```bash
cd "/Users/timorautio/Desktop/Projektit/Data_Cleaning_Tool"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open <http://localhost:8501> if Streamlit does not open a browser. The compatibility command `streamlit run cleaning_tool.py` forwards to the current app.

## Workflow

1. Upload a `.csv` or `.xlsx` file (maximum 100 MB). CSV delimiter detection supports comma, semicolon, tab, and pipe; common Windows CSV encodings are handled. Excel import reads the first worksheet.
2. **Etusivu**, **Sarakeprofiili**, **Profiilikaaviot**, **Korrelaatioanalyysi**, and **Poikkeamat** provide data-backed profiling and Before/After analysis. Metric explanations are available on demand; chart sampling is labeled and never used for cleaning calculations.
3. **Puhdistus** previews and confirms missing-value handling, deterministic text formatting, duplicate removal, and numeric transformations. Standardization (Z-score), MinMax normalization, and categorical harmonization are separate operations/history types. No rows are removed automatically.
4. **Kategorioiden harmonisointi** groups deterministic formatting variants and bounded fuzzy candidates. Every mapping starts pending; users can edit, accept, reject, merge, split, or add manual rules, then preview and explicitly apply them. JSON/CSV dictionaries preserve mapping provenance; imported approvals are returned to pending review.
5. **ML-valmius** checks actual missingness, feature types, constants, configurable cardinality/correlation/class-imbalance thresholds, identifier clues, leakage-name clues, model-family scaling needs, and optional holdout schema compatibility. It is a recommendation dashboard, not a model-performance guarantee.
6. **Esikäsittelyputket** saves/imports versioned JSON recipes, fits parameters on an explicitly designated training dataset, and transforms validation/test/new data with those stored parameters. It reports schema differences and unknown categories and can preview/apply a fitted pipeline to the working dataset as one history step.
7. **Vienti ja raportit** exports the active working dataset as CSV or Excel (Excel is enabled only within spreadsheet limits), along with a JSON profile report and transformation configuration. **ML-esikäsittely** retains the older separate one-hot workspace. **AI-laatuanalyysi** remains optional and requires consent.

## Comparison and history model

- `original_df` / legacy alias `source_df`: the immutable upload retained in session memory.
- `df`: the working DataFrame. It is a separate copy at upload; transformation functions create new results rather than mutating the original.
- `transformation_history`: ordered operation records with target columns, parameters (including fitted scaling/outlier parameters), order, and affected row/column/cell counts.
- `comparison_engine.py` applies operations only from explicit user actions. It replays the sequence from the original for undo, selected-history reset, deterministic reapplication, and whole-dataset reset. Reset-selected-columns is itself a history step and restores original values for rows still present.
- Harmonization mappings enter history only with `approval_status="approved"`; the similarity score is a string-comparison score, not a calibrated probability. Unknown categories remain unchanged unless the user explicitly chooses an error policy in a reusable pipeline.
- A fitted `pipeline_transform` history step embeds its versioned, JSON-safe fitted definition. Undo/reset replays it without refitting. Pipeline imports use an allowlist of operations and validated parameters; Python code and pickle are never executed or loaded.
- Preview calculations do not change the working dataset or history. Applying a preview recomputes and commits the recorded operation once; ordinary Streamlit reruns do not replay or append operations.

The original upload is never sent to an external service. Optional AI analysis sends a metadata-only summary (schema and quality counts), not rows or cell values; column names may still be sensitive, so inspect and consent before use.

## Data Quality Score

The 0–100 score uses only dimensions currently measurable without user-defined rules:

- **Completeness:** non-missing cells / all cells.
- **Uniqueness:** 1 − exact duplicate rows / row count.

The default completeness weight is 70%, with the remaining 30% on uniqueness; the completeness weight is configurable in the overview and export report. Validity and consistency are excluded because no validation/consistency rules are configured. Outliers and low-cardinality columns are not penalized. The score is deterministic and application-specific, not a universal measure of dataset quality. Empty datasets without measurable rows/cells have no score.

## Preprocessing definitions

Numeric scaling is implemented with explicit, tested pandas/numpy formulas so fitted parameters can be recorded and replayed without adding scikit-learn as a dependency:

- Standard/z-score: `(x - mean) / population_std` (`ddof=0`)
- MinMax: map finite values to a configurable range (default 0–1)
- Robust: `(x - median) / IQR`
- MaxAbs: `x / max(abs(x))`

Missing and infinite values are retained by scaling; constant finite columns become zero (MinMax uses the selected lower bound). Potential identifier columns are not preselected for scaling. Outlier thresholds use finite numeric values; detected outliers are candidates for review, not presumed data defects.

## Explainable profiling and ML readiness

`metric_explanations.py` stores structured definitions (definition, calculation, interpretation, concerns, ML relevance, and suggested actions) and renders them in a compact popover. Contextual status labels avoid treating skewness, outliers, correlations, or the Data Quality Score as universally good/bad. Threshold-based checks are shown with their configurable review value and are not statistical significance tests.

The readiness dashboard does not train a model. It separates measured evidence from name-based identifier/leakage clues, exposes a user-selected target/task/model family, and explicitly says that temporal or business-process leakage cannot be inferred from schema alone. Numeric correlation checks examine at most 50 selected numeric features per run; the chosen scope is reported. Identifier-like-name clues are separate from the configurable uniqueness heuristic (default 98% distinct with at least 10 rows).

## Harmonization and mapping dictionaries

The matching engine uses Unicode/whitespace/case normalization plus punctuation/accent review and bounded `difflib` fuzzy candidate generation (no RapidFuzz or heavyweight model dependency). It considers up to 300 frequent unique strings by default (user-configurable), and a fixed 20,000-pair generation cap is shown in the UI. Similarity thresholds are configurable; counts still use the complete column. Similarity is not probability, no fuzzy or semantic suggestion is auto-approved, and synonyms/abbreviations that are not string-similar require a manual mapping. Ambiguous labels such as `Unknown`, `Other`, `Missing`, `Mercedes`, and `Mercedes-AMG` are not assumed equivalent.

Mapping dictionaries use a versioned JSON container or CSV rows (CSV schema version 1 is implicit) with column, original value, canonical value, method, and approval state. An optional domain tag is metadata only; no vehicle/country/municipality synonym dictionaries are bundled. Imported mappings are parsed and validated, displayed for review, and never applied merely by upload.

## Reusable pipelines and leakage controls

The portable executor in `preprocessing_pipelines.py` supports fitted imputation, z-score/MinMax/robust/MaxAbs scaling, IQR/Z-score capping, approved harmonization, text formatting, dtype conversion, one-hot encoding, row/column missing handling, and duplicate removal. `fit_pipeline` learns only from the explicitly supplied training frame; `transform_pipeline` reuses those exact values and does not refit. Fitted values, schema, operation order, and unknown-category policy are exported as validated JSON. Extra columns are either preserved with a warning or rejected according to the saved schema policy; missing columns and incompatible dtype families fail loudly.

The app does not split data automatically. The user must designate a training partition before fitting and keep validation/test data separate. Fitting on the full dataset before a later split can leak information. One-hot encoding defaults to a configurable per-column category cap of 200 (UI range 1–5,000) and a 10,000-output-column safety cap. The executor intentionally uses tested pandas/numpy formulas rather than scikit-learn serialization so fitted pipelines remain portable JSON without pickle; it does not guarantee model compatibility or performance. Position-based outlier removal and selected-column resets cannot be converted to portable pipelines because they depend on row identity/history context.

## Tests

Run with the project environment:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

Tests cover upload/profile/cleaning flows; metric explanations and statuses; ML readiness recommendations; bounded harmonization suggestions, approval/rejection and dictionary round trips; pipeline JSON validation, fit/transform separation, reproducibility, unknown categories, schema validation, leakage protections, and history undo/reset; plus ML task inference, algorithm fitting, leakage-safe splits/pipelines, all supported metrics, learning curves, tuning budgets, model comparison, reproducibility manifests, and Streamlit training/evaluation flows.

## Operational notes and current limits

- Uploaded and prepared data stays in Streamlit session memory and is not saved to disk or shared with another session. The app keeps both original and working DataFrames, so memory use is roughly at least two in-memory copies plus temporary calculation space.
- CSV/XLSX exports are generated only when requested. Excel export follows Excel's row/column limits; CSV is the option for larger outputs.
- Detailed profile tables show all columns, but rich per-column charts are on demand; multi-variable and distribution charts use deterministic sampling at configured limits.
- The correlation page caps selection at 25 columns for readability. ML readiness allows up to 50 selected numeric features per run. Histograms and distribution plots use full-data descriptive metrics and sampled chart data when large.
- Selected-column reset relies on unique source row indexes (the CSV/XLSX loader provides them) so it can map current rows back to the original; manually constructed frames with duplicate indexes are rejected for that operation. Removing an earlier row-filter step is blocked when a later outlier-removal step stores positions that would shift; remove the dependent outlier step too.
- The legacy one-hot workspace still produces a separate encoded result; reusable preprocessing pipelines are the leakage-aware fit/transform path and can be applied to the main history explicitly.
- The SQL tab generates a MySQL-oriented suggestion, not a migration. Review schema and constraints before using it.
- The fuzzy engine deliberately does not infer domain synonyms; domain dictionaries are generic imported mappings with optional metadata, not bundled knowledge bases. Data remains in local Streamlit session memory; no dataset rows are sent externally by profiling, harmonization, or pipelines.
- No live AI request, external service call, database execution, or deployment was performed during this enhancement. The optional AI page remains user-enabled and, after consent, sends only the metadata described above.

## ML Model Advisor & Evaluation Studio

Open **ML-mallistudio** for a staged workflow: define target/features/task/metric; review dataset evidence and candidate algorithms; train selected baselines; inspect validation diagnostics and learning curves; tune; then lock one model before evaluating the final holdout and interpreting it. Numeric low-cardinality targets may be suggested as classification, but the user can always override the suggestion. The suitability panel reports missingness, target/class balance, duplicate rows, constant/high-cardinality/identifier-like features, leakage-name clues, dimensions, and limitations. It flags evidence for review; it never declares the dataset universally suitable.

The advisor compares candidates rather than choosing a universal winner. Classification includes Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting, SVM, K-Nearest Neighbors, and Gaussian Naive Bayes. Regression includes Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, and HistGradientBoosting regressors. Each guide describes use cases, trade-offs, limitations, and key controls. `scikit-learn>=1.6,<2` is now a required dependency.

Preprocessing is inside an sklearn `Pipeline`/`ColumnTransformer`: numeric medians, categorical one-hot encoding with unknown categories ignored, and scaling for scale-sensitive estimators. Every fold fits its own preprocessing; no preprocessing is fitted on the reserved test rows. Classification supports stratified, ordinary K-fold, group-aware, and time-series-aware evaluation; regression supports K-fold, group, and time-series modes. Time-series mode preserves row order (or a user-selected sort column) and never shuffles; group mode keeps groups apart. Missing target rows are excluded with a count, unsupported feature types fail with guidance, and repeated/grouped observations still require domain judgement.

Model comparison uses cross-validation means/standard deviations, training-fold scores, a simple dummy baseline, generalization gaps, selected settings, and training time. Hyperparameter tuning uses `GridSearchCV` or `RandomizedSearchCV` on development data only, with a maximum of five candidate models, five folds, 50 search candidates, and one worker. The final holdout is reserved until the user acknowledges model selection and evaluates one locked candidate; it cannot be used for tuning or subsequent model comparisons. After the holdout is used, the UI blocks further training on that source fingerprint during the same Streamlit session, including after working-data revisions.

Classification diagnostics include accuracy, weighted and macro precision/recall/F1, balanced accuracy, ROC-AUC, average precision (PR-AUC), log loss when probabilities exist, per-class scores, confusion matrix, ROC/PR curves, class distribution, and probability distribution where available. Regression diagnostics include MAE, MSE, RMSE, R², median absolute error, and MAPE only when actual values contain no zero; plots show actual/predicted values and residuals. Metric panels explain formulas, units, imbalance effects, misleading interpretations, and context. No R² value or training/validation gap is treated as universally good.

Learning curves and model interpretation run only when requested. Linear coefficients and supported tree importances describe fitted associations, not causes; permutation importance uses the locked final test data and can be distorted by correlated features. The downloadable JSON manifest records settings, split positions, model metrics, dependency versions, and an optional upload fingerprint, but contains no dataset rows or fitted estimator. The app does not persist models, publish them, or send data to an external service.
