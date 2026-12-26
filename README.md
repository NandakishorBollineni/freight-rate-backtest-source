# Freight rate prediction

Predict a posted dollar rate for each of 12,000 future loads and price a fixed Lexington-to-Fort Wayne shipment on each day of December 2025. The benchmark compares Ridge regression, histogram gradient boosting, CatBoost and the direct distance-times-quote estimate.

## Architecture

```mermaid
flowchart TD
    A["48,000 labeled loads · January–October"] --> B["Compare candidates on May–June and July–August folds"]
    B --> C["Select one model per task by pooled dollar MAE"]
    C --> D["Evaluate frozen choices on September–October"]
    C --> E["Refit selected models on all labeled loads"]
    E --> F["Ridge · full shipment features"]
    E --> G["Histogram gradient boosting · six scenario inputs"]
    V["12,000 November–December loads"] --> F
    T["Prediction template"] --> J["Join rates by load ID"]
    F --> J
    X["31 dates · fixed Lexington to Fort Wayne load"] --> G
    J --> P["validation_predictions.csv"]
    G --> Q["Completed december_chart_inputs.csv"]
    P --> S["score.py validates both files and draws the December chart"]
    Q --> S
    D --> R["PDF report"]
    S --> R
```

## Reproduce

Use Python 3.13 in a fresh virtual environment. Place the supplied `score.py` beside `run.py`. Put Spotter's four original CSV attachments in a separate input directory. The runner accepts the hyphenated attachment names and their underscore equivalents.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --input-dir ../assessment-inputs
```

Run from the project directory. The runner copies inputs into `data/`, creates the predictions, invokes the supplied scorer and renders the report. For an existing run, the scorer can be invoked independently:

```sh
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

| Output | Contents |
|---|---|
| `validation_predictions.csv` | Predictions joined to the 12,000 template IDs in template order |
| `data/december_chart_inputs.csv` | All 31 fixed-lane predictions in the original schema |
| `scorer_results/candidate_december.png` | Chart produced by the assessment scorer |
| `freight_report.pdf` | Validation, data quality, error analysis, lane support and December chart |
| `results/metrics.csv` | Model, feature set, sample size, MAE, RMSE and signed bias by split |
| `results/selection.csv` | Development winners for the two inference tasks |
| `results/holdout.csv` | Row-level historical predictions for error analysis |

## Model selection

1. Fit on January-April and predict May-June. Expand through June and predict July-August.
2. On each fold, fit each model with all features, all except the quote, and the six scenario fields. Compare with the direct quote baseline on identical loads. Pool absolute dollar error across the two validation blocks.
3. Select the lowest-MAE configuration for the 12,000 loads and the lowest-MAE six-input configuration for the fixed chart. Evaluate those decisions on September-October with training through August. Report the same-family feature comparisons alongside the frozen decisions.
4. Refit the selected configurations through October. Join final predictions by ID. The scorer validates the output contracts and generates the chart. Final accuracy on November-December requires Spotter's labels.

## Code walkthrough

On 19,367 development loads the best pooled MAEs were $112.46 for Ridge (full), $112.93 for CatBoost (full), $113.45 for histogram boosting (no quote), and $306.20 for the direct quote. The chart-specific development winner was histogram boosting ($153.11).

On the subsequent 9,523 loads, full-feature Ridge achieved $160.82 MAE, $648.64 RMSE and -$125.11 mean signed error. The quote baseline averaged $246.02 absolute error. The chart-specific model achieved $99.41 MAE on this period. The ranking changed across periods, so a single score gives an incomplete view. The predictions retain the choices made before this last backtest. See [benchmark.csv](benchmark.csv) for every comparison.

- `train.py::features` constructs a directed lane, distance transforms and calendar features. The chart path can run using just its six supplied fields.
- `train.py::model` defines each estimator. Ridge uses one-hot categories. Histogram boosting uses native categorical splits on endpoints and equipment. CatBoost receives categorical strings.
- `train.py::predict` trains on dollars per mile, using training-fold target caps for unusually large and small values. Multiplication by distance restores dollar units before evaluation.
- `train.py::main` separates development selection from the final backtest and constructs both submission CSVs.
- `report.py` builds the PDF from the predictions, fold metrics and the original scorer image.

The original assessment inputs and row-level outputs are distributed separately from the public code. Raw labels and hidden-test predictions are unnecessary for inspecting the implementation.
