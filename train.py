# Copyright (c) 2026 Bollineni Nanda Kishor. All rights reserved.
# No permission is granted to copy, modify, distribute or use this file, in
# whole or in part, without prior written permission from the copyright holder.
# Contact: kishorboll2004@gmail.com

"""Time-ordered freight pricing benchmark and final prediction pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

DATA = Path("data")
OUT = Path("results")
DECEMBER_OUT = Path("december-chart-inputs.csv")
CATEGORIES = ["pickup", "delivery", "equipment", "lane", "weekday"]
FAMILIES = ["Ridge", "HistGradientBoosting", "CatBoost"]
VIEWS = ["full", "no_quote", "chart"]
SPLITS = [("May-Jun", "2025-05-01", "2025-07-01"),
          ("Jul-Aug", "2025-07-01", "2025-09-01"),
          ("Sep-Oct", "2025-09-01", "2025-11-01")]


def features(frame, view):
    date = pd.to_datetime(frame.date, errors="raise")
    distance = frame.distance
    weight = frame.weight.where(frame.weight > 0)
    x = frame[["pickup", "delivery", "equipment"]].copy()
    x["lane"] = x.pickup + ">" + x.delivery
    x["weekday"] = date.dt.dayofweek.astype(str)
    x["distance"] = distance
    x["inverse_distance"] = 1 / distance
    x["log_distance"] = np.log(distance)
    x["weight"] = weight
    x["weight_unknown"] = weight.isna().astype(int)
    x["week_of_month"] = (date.dt.day - 1) // 7
    if view != "chart":
        x["market_index"] = frame.market_index
        for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
            x[col] = frame[col]
    if view == "full":
        x["quote_signal"] = frame.quote_signal
    return x


def model(family, x):
    numeric = [c for c in x if c not in CATEGORIES]
    if family == "CatBoost":
        return CatBoostRegressor(iterations=420, depth=6, learning_rate=0.1,
                                 loss_function="MAE", cat_features=CATEGORIES,
                                 random_seed=17, thread_count=4, verbose=False,
                                 allow_writing_files=False)
    if family == "Ridge":
        numeric_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        pre = ColumnTransformer([("num", numeric_pipe, numeric),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIES)])
        return make_pipeline(pre, Ridge(alpha=12, solver="lsqr", tol=1e-6))
    # A directed lane has thousands of levels. Use its two endpoints individually.
    cats = [c for c in CATEGORIES if c != "lane"]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    pre = ColumnTransformer([("cat", encoder, cats), ("num", "passthrough", numeric)])
    estimator = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200,
                                               categorical_features=list(range(len(cats))),
                                               early_stopping=False, random_state=17)
    return make_pipeline(pre, estimator)


def predict(train, test, family, view):
    x = features(train, view)
    estimator = model(family, x)
    rpm = train.posted_rate / train.distance
    # Bound extreme training labels using training-only percentiles.
    target = rpm.clip(*rpm.quantile([0.005, 0.995]))
    with threadpool_limits(limits=4):
        estimator.fit(x, target)
        pred = estimator.predict(features(test, view))
    return np.maximum(0.01, pred * test.distance.to_numpy())


def metrics(actual, predicted):
    error = np.asarray(predicted) - actual.to_numpy()
    return dict(n=len(error), mae=np.abs(error).mean(),
                rmse=np.sqrt(np.mean(error ** 2)), bias=error.mean())


def score_split(train, test, label, specs, records):
    details = test.copy()
    details["quote_baseline"] = test.distance * test.quote_signal
    records.append(dict(split=label, family="Quote baseline", view="full",
                        **metrics(test.posted_rate, details.quote_baseline)))
    for family, view in specs:
        forecast = predict(train, test, family, view)
        details[family + "_" + view] = forecast
        records.append(dict(split=label, family=family, view=view,
                            **metrics(test.posted_rate, forecast)))
    return details


def main():
    OUT.mkdir(exist_ok=True)
    a = pd.read_csv(DATA / "train_test.csv")
    b = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    fixed = pd.read_csv(DATA / "december_chart_inputs.csv")
    for frame in (a, b):
        if not frame.load_id.is_unique or frame.load_id.isna().any():
            raise ValueError("Missing or duplicate ID")
        if not frame.distance.gt(0).all():
            raise ValueError("Invalid distance")
    if not a.posted_rate.gt(0).all() or a.date.max() >= b.date.min():
        raise ValueError("Invalid target or overlapping train and prediction periods")
    records = []
    candidates = [(f, v) for f in FAMILIES for v in VIEWS]
    for label, start, end in SPLITS[:2]:
        print("Development fold", label, flush=True)
        score_split(a[a.date < start], a[a.date.between(start, end, inclusive="left")],
                    label, candidates, records)
    dev = pd.DataFrame(records)
    dev["absolute_error_sum"] = dev.mae * dev.n
    ranks = dev.groupby(["family", "view"])[["absolute_error_sum", "n"]].sum()
    ranks["mae"] = ranks.absolute_error_sum / ranks.n
    ranks = ranks.reset_index().sort_values("mae")
    winner = ranks.iloc[0]
    chart = ranks[ranks.view == "chart"].iloc[0]
    selections = pd.DataFrame([winner, chart], index=["validation", "december"])
    selections.to_csv(OUT / "selection.csv", index_label="task")
    print(selections[["family", "view", "mae"]], flush=True)
    family = winner.family if winner.family in FAMILIES else "Ridge"
    specs = list(dict.fromkeys([(family, v) for v in VIEWS] + [(chart.family, "chart")]))
    label, start, end = SPLITS[-1]
    held = score_split(a[a.date < start], a[a.date.between(start, end, inclusive="left")],
                       label, specs, records)
    held.to_csv(OUT / "holdout.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "metrics.csv", index=False)
    pred = (b.distance * b.quote_signal if winner.family == "Quote baseline"
            else predict(a, b, winner.family, winner["view"]))
    mapping = pd.Series(np.asarray(pred), index=b.load_id)
    if not template.load_id.is_unique or set(template.load_id) != set(mapping.index):
        raise ValueError("Template and validation IDs differ")
    template["predicted_rate"] = template.load_id.map(mapping).round(2)
    template.to_csv("validation_predictions.csv", index=False)
    fixed["predicted_rate"] = predict(a, fixed, chart.family, "chart").round(2)
    fixed.to_csv(DECEMBER_OUT, index=False)


if __name__ == "__main__":
    main()
