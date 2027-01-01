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
2. **Etusivu** profiles the dataset and compares rows, columns, missingness, duplicates, memory, detected types, and the application-specific Data Quality Score.
3. **Puhdistus** previews and confirms missing-value handling, whitespace trimming, duplicate removal, numeric scaling, and selected-column reset. **Poikkeamat** supports IQR/Z-score inspection, explicit row removal, and value capping. No rows are removed automatically.
4. **Sarakeprofiili** shows Before/After column-level type, cardinality, missingness, numeric descriptive statistics, identifier candidates, suspicious types, constants, and SQL suggestions.
5. **Profiilikaaviot** renders one selected column at a time: comparable histograms, density/box/violin plots, category/boolean frequencies, datetime counts, missingness summaries and matrices, plus scatter, grouped-box, and line comparisons. Large chart inputs are sampled deterministically and labeled; descriptive statistics use all records.
6. **Korrelaatioanalyysi** compares original, working, and difference matrices with Pearson, Spearman, or Kendall methods. Pearson normally remains unchanged by standardization or positive linear scaling.
7. **Vienti ja raportit** exports the active working dataset as CSV or Excel (Excel is enabled only within spreadsheet limits), along with a JSON profile report and replayable transformation configuration. CSV/Excel generation is explicit to avoid doing heavy work on every rerun.
8. **ML-esikäsittely** retains the existing one-hot encoding workspace and its CSV/Excel downloads; this output is separate from the main working dataset. **AI-laatuanalyysi** is optional and requires consent.

## Comparison and history model

- `original_df` / legacy alias `source_df`: the immutable upload retained in session memory.
- `df`: the working DataFrame. It is a separate copy at upload; transformation functions create new results rather than mutating the original.
- `transformation_history`: ordered operation records with target columns, parameters (including fitted scaling/outlier parameters), order, and affected row/column/cell counts.
- `comparison_engine.py` applies operations only from explicit user actions. It replays the sequence from the original for undo, selected-history reset, deterministic reapplication, and whole-dataset reset. Reset-selected-columns is itself a history step and restores original values for rows still present.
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

## Tests

Run with the project environment:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

Tests cover CSV/XLSX loading, duplicate headers, type profiling, missing-value operations, all scaling methods, outlier detection/removal/capping, correlation matrices and differences, score methodology, deterministic replay/undo/reset, visualization data and sampling, page interactions, and export contents.

## Operational notes and current limits

- Uploaded and prepared data stays in Streamlit session memory and is not saved to disk or shared with another session. The app keeps both original and working DataFrames, so memory use is roughly at least two in-memory copies plus temporary calculation space.
- CSV/XLSX exports are generated only when requested. Excel export follows Excel's row/column limits; CSV is the option for larger outputs.
- Detailed profile tables show all columns, but rich per-column charts are on demand; multi-variable and distribution charts use deterministic sampling at configured limits.
- Correlation selection is capped at 25 columns for readability. Histograms and distribution plots use full-data descriptive metrics and sampled chart data when large.
- Selected-column reset relies on unique source row indexes (the CSV/XLSX loader provides them) so it can map current rows back to the original; manually constructed frames with duplicate indexes are rejected for that operation. Removing an earlier row-filter step is blocked when a later outlier-removal step stores positions that would shift; remove the dependent outlier step too.
- The existing one-hot workspace produces a separate encoded result rather than appending it to the main transformation history; numeric scaling and cleaning operations are fully replayable in the main comparison engine.
- The SQL tab generates a MySQL-oriented suggestion, not a migration. Review schema and constraints before using it.
- No live AI request, external service call, database execution, or deployment was performed during this enhancement. The optional AI page remains user-enabled and, after consent, sends only the metadata described above.
