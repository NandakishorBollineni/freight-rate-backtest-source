# Freight rate prediction

Take-home submission for Spotter Labs' Machine Learning Engineer assessment: a time-ordered model comparison plus a reproducible pipeline that prices freight. It predicts a posted dollar rate for each of 12,000 unlabelled November-December loads using Spotter's labelled January-October data, and prices one fixed Lexington-to-Fort Wayne shipment on every day of December 2025. The benchmark compares Ridge regression, histogram gradient boosting, CatBoost and the direct distance-times-quote estimate.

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
    G --> Q["Completed december-chart-inputs.csv"]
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

Run from the project directory. The runner copies inputs into `data/`, creates both prediction files at the repository root, invokes the supplied scorer and renders the PDF report. Every output and where it lands:

| Output | Location and contents |
|---|---|
| `validation_predictions.csv` | Repository root. Predictions joined to the 12,000 template IDs in template order |
| `december-chart-inputs.csv` | Repository root. All 31 fixed-lane predictions in the original schema |
| `freight_report.pdf` | Repository root. Validation, data quality, error analysis, lane support and December chart |
| `scorer_results/candidate_december.png` | Chart produced by the assessment scorer |
| `results/metrics.csv` | Model, feature set, sample size, MAE, RMSE and signed bias by split |
| `results/selection.csv` | Development winners for the two inference tasks |
| `results/holdout.csv` | Row-level historical predictions for error analysis |

For an existing run, the scorer can be invoked independently:

```sh
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
```

`data/` holds Spotter's original assessment CSVs and `results/` holds row-level fold output; neither is redistributed. The two submission files and the PDF are committed at the repository root.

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

## Known limitations

- **The model under-predicts, and I did not correct it.** Mean signed error on the September-October backtest is -$125.11 per load, so the submitted model prices roughly $125 below the posted rate on average. The offset only became visible once the holdout was scored, and adding a correction after seeing it would have turned the holdout into part of the fit.
- **It is fitted on error per mile but scored on error in dollars.** Training minimises absolute error in dollars per mile and multiplies by distance at prediction time. That weights every load equally per mile, so a per-mile miss on a 200-mile load counts the same as the same per-mile miss on a 2,000-mile load, while dollar MAE cares about the long one ten times as much. Long loads are therefore under-weighted.
- **The submitted model was not the best one measured on the holdout.** Full-feature Ridge scored $160.82 MAE on September-October. Two alternatives on the same rows scored lower: Ridge on the six chart inputs at $110.12 and histogram boosting on the six chart inputs at $99.41. The selection was fixed on the May-June and July-August folds before the holdout was touched, and I kept it rather than switching afterwards. Changing the model once the holdout score was known would have made that score a selection result instead of a test of the selection rule.
