"""Predict product prices from DummyJSON data with scikit-learn.

Run:  python run_project.py --train          (starts bundled product API)
      python ml_pipeline.py --data x.json   (uses a saved JSON file)
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import ecommerce_pipeline as etl

NUMERIC = ["rating", "discount_pct", "stock"]
CATEGORICAL = ["category", "brand", "availability"]
TIERS = ["Low", "Medium", "High"]
SEED = 42


# ---------- ETL (your Project 1 functions) ----------
def load_data(path=None):
    """Extract, transform and validate with ecommerce_pipeline.py."""
    if path:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
            products = payload["products"] if isinstance(payload, dict) else payload
    else:
        products = etl.extract()
    raw = pd.DataFrame(products)
    clean, rejected = etl.validate(etl.transform(products))
    data = clean[NUMERIC + CATEGORICAL + ["price"]].reset_index(drop=True)
    # count blanks in the raw data, because your ETL already fills missing brands
    source = {"discount_pct": "discountPercentage", "availability": "availabilityStatus"}
    data.attrs["missing"] = {c: int(raw[source.get(c, c)].isna().sum())
                             for c in NUMERIC + CATEGORICAL}
    return data, len(rejected)


# ---------- preprocessing + model ----------
def make_pipeline(model):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([("num", numeric, NUMERIC),
                                    ("cat", categorical, CATEGORICAL)])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def log_target(model):
    """Prices are very skewed, so regressors learn log(price)."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def search(candidates, X, y, cv, scoring):
    """cross_val_score with defaults, then GridSearchCV; pick the best by CV score."""
    table, best = [], None
    for name, (model, grid) in candidates.items():
        pipe = make_pipeline(model)
        default = cross_val_score(pipe, X, y, cv=cv, scoring=scoring).mean()
        gs = GridSearchCV(pipe, grid or {}, cv=cv, scoring=scoring).fit(X, y)
        table.append({"model": name, "default_cv": float(default), "tuned_cv": float(gs.best_score_)})
        # the baseline is only for comparison, never selected
        if name != "Baseline" and (best is None or gs.best_score_ > best[1].best_score_):
            best = (name, gs)
    return table, best[0], best[1]


def classifiers():
    return {
        "Baseline": (DummyClassifier(strategy="most_frequent"), None),
        "Logistic Regression": (LogisticRegression(max_iter=5000),
                                {"model__C": [0.1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED),
                          {"model__n_estimators": [100, 300], "model__max_depth": [None, 5, 10]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]}),
    }


def regressors():
    p = "model__regressor__"
    return {
        "Baseline": (log_target(DummyRegressor()), None),
        "Ridge Regression": (log_target(Ridge()), {p + "alpha": [0.1, 1, 10]}),
        "Random Forest": (log_target(RandomForestRegressor(random_state=SEED)),
                          {p + "n_estimators": [100, 300], p + "max_depth": [None, 5, 10]}),
        "Gradient Boosting": (log_target(GradientBoostingRegressor(random_state=SEED)),
                              {p + "learning_rate": [0.05, 0.1], p + "max_depth": [2, 3]}),
    }


def to_tier(prices, edges):
    return np.array(TIERS)[np.searchsorted(edges, prices)]


def train(df, rejected):
    X, price = df[NUMERIC + CATEGORICAL], df["price"]
    X_train, X_test, p_train, p_test = train_test_split(
        X, price, test_size=0.2, random_state=SEED,
        stratify=pd.qcut(price, 3, labels=False))
    # tier limits come from TRAINING prices only, so nothing leaks from the test set
    edges = np.quantile(p_train, [1 / 3, 2 / 3])
    y_train, y_test = to_tier(p_train, edges), to_tier(p_test, edges)
    print("Training class balance:", pd.Series(y_train).value_counts().to_dict())
    print("Test class balance:", pd.Series(y_test).value_counts().to_dict())

    c_table, c_name, clf = search(classifiers(), X_train, y_train,
                                  StratifiedKFold(5, shuffle=True, random_state=SEED), "accuracy")
    r_table, r_name, reg = search(regressors(), X_train, p_train,
                                  KFold(5, shuffle=True, random_state=SEED),
                                  "neg_root_mean_squared_error")
    for row in r_table:  # sklearn returns negative errors; show them as positive RMSE
        row["default_cv"], row["tuned_cv"] = -row["default_cv"], -row["tuned_cv"]

    tier_pred, price_pred = clf.predict(X_test), reg.predict(X_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    mse = mean_squared_error(p_test, price_pred)

    # data for the charts on the Model Results page (drawn in the browser)
    importance = permutation_importance(reg, X_test, p_test, n_repeats=10, random_state=SEED,
                                        scoring="neg_mean_absolute_error").importances_mean
    importance = np.clip(importance, 0, None)
    importance = importance / importance.sum() if importance.sum() else importance
    counts, edges_h = np.histogram(df["price"], bins=12)
    charts = {
        "price_hist": {"labels": [f"{edges_h[i]:.0f}-{edges_h[i + 1]:.0f}" for i in range(len(counts))],
                       "counts": [int(c) for c in counts]},
        "actual_vs_pred": [{"x": round(float(a), 2), "y": round(float(b), 2)}
                           for a, b in zip(p_test, price_pred)],
        "importance": sorted(({"feature": c, "value": round(float(v), 4)}
                              for c, v in zip(NUMERIC + CATEGORICAL, importance)),
                             key=lambda d: -d["value"]),
    }

    results = {
        "charts": charts,
        "ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in NUMERIC},
        "brand_by_category": {cat: sorted(g["brand"].dropna().unique().tolist())
                              for cat, g in X_train.groupby("category")},
        "dataset": {"rows": len(df), "columns": df.shape[1], "rejected": int(rejected),
                    "train_rows": len(X_train), "test_rows": len(X_test),
                    "tier_limits": [round(float(e), 2) for e in edges]},
        "preprocessing": [
            {"column": c, "missing": df.attrs["missing"][c],
             "handling": ("median fill, then StandardScaler" if c in NUMERIC
                          else "fill 'Unknown', then OneHotEncoder")}
            for c in NUMERIC + CATEGORICAL],
        "classification": {
            "comparison": c_table, "best_model": c_name, "best_params": clf.best_params_,
            "cv_score": float(clf.best_score_),
            "test_accuracy": float(accuracy_score(y_test, tier_pred)),
            "baseline_accuracy": float(accuracy_score(y_test, baseline.predict(X_test))),
            "confusion_matrix": confusion_matrix(y_test, tier_pred, labels=TIERS).tolist(),
            "report": classification_report(y_test, tier_pred, labels=TIERS, zero_division=0)},
        "regression": {
            "comparison": r_table, "best_model": r_name, "best_params": reg.best_params_,
            "cv_rmse": float(-reg.best_score_), "test_mse": float(mse),
            "test_rmse": float(np.sqrt(mse)),
            "test_mae": float(mean_absolute_error(p_test, price_pred)),
            "test_r2": float(r2_score(p_test, price_pred))},
        "options": {c: sorted(X_train[c].dropna().unique().tolist()) for c in CATEGORICAL},
        "defaults": {**{c: float(X_train[c].median()) for c in NUMERIC},
                     **{c: str(X_train[c].mode()[0]) for c in CATEGORICAL}},
    }
    return {"classifier": clf.best_estimator_, "regressor": reg.best_estimator_, "results": results}


def predict(bundle, product):
    row = pd.DataFrame([product], columns=NUMERIC + CATEGORICAL)
    clf = bundle["classifier"]
    probs = dict(zip(clf.classes_, clf.predict_proba(row)[0]))
    return {"tier": str(clf.predict(row)[0]),
            "probabilities": {t: float(probs.get(t, 0)) for t in TIERS},
            "price": float(bundle["regressor"].predict(row)[0])}


def numeric_ranges(bundle):
    """Min/max for each numeric input (older saved models: estimated from the scaler)."""
    r = bundle["results"].get("ranges")
    if r:
        return r
    scaler = bundle["regressor"].named_steps["preprocess"].named_transformers_["num"].named_steps["scale"]
    out = {}
    for c, m, sd in zip(NUMERIC, scaler.mean_, scaler.scale_):
        lo, hi = max(0.0, m - 2 * sd), m + 2 * sd
        out[c] = [lo, min(hi, 5.0) if c == "rating" else hi]
    return out


def random_product(bundle, rng=None):
    """Pick every input at random (a brand that really sells in the chosen category)."""
    rng = rng or np.random.default_rng()
    res = bundle["results"]
    category = str(rng.choice(res["options"]["category"]))
    brands = res.get("brand_by_category", {}).get(category) or res["options"]["brand"]
    rg = numeric_ranges(bundle)
    return {"category": category,
            "brand": str(rng.choice(brands)),
            "availability": str(rng.choice(res["options"]["availability"])),
            "rating": round(float(rng.uniform(*rg["rating"])), 1),
            "discount_pct": round(float(rng.uniform(*rg["discount_pct"])), 1),
            "stock": int(round(rng.uniform(*rg["stock"])))}


def print_report(r, example, prediction):
    d, c, g = r["dataset"], r["classification"], r["regression"]
    line = lambda title: print(f"\n=== {title} ===")
    line("DATASET INFORMATION")
    print(f"Rows: {d['rows']}  Columns: {d['columns']}  Rejected: {d['rejected']}")
    print(f"Train: {d['train_rows']}  Test: {d['test_rows']}")
    print(f"Low <= {d['tier_limits'][0]} < Medium <= {d['tier_limits'][1]} < High")
    line("PREPROCESSING SUMMARY")
    print(pd.DataFrame(r["preprocessing"]).to_string(index=False))
    line("MODEL COMPARISON: price tier (accuracy)")
    print(pd.DataFrame(c["comparison"]).round(3).to_string(index=False))
    line("BEST MODEL / PARAMETERS / CV SCORE")
    print(f"Model: {c['best_model']}\nParameters: {c['best_params']}")
    print(f"Mean 5-fold CV accuracy: {c['cv_score']:.3f}")
    line("TEST ACCURACY")
    print(f"{c['test_accuracy']:.3f}  (baseline {c['baseline_accuracy']:.3f})")
    print(c["report"])
    line("CONFUSION MATRIX (rows = actual, columns = predicted)")
    print(pd.DataFrame(c["confusion_matrix"], index=TIERS, columns=TIERS))
    line("PRICE REGRESSION")
    print(pd.DataFrame(g["comparison"]).round(2).to_string(index=False), "  <- CV RMSE")
    print(f"Model: {g['best_model']}\nParameters: {g['best_params']}")
    print(f"CV RMSE: {g['cv_rmse']:.2f}  Test MSE: {g['test_mse']:.2f}  "
          f"RMSE: {g['test_rmse']:.2f}  MAE: {g['test_mae']:.2f}  R2: {g['test_r2']:.3f}")
    line("PREDICTION FOR NEW INPUT")
    print(example)
    print(f"Predicted tier: {prediction['tier']}  Predicted price: {prediction['price']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="saved DummyJSON file instead of the live API")
    bundle = train(*load_data(parser.parse_args().data))
    joblib.dump(bundle, "model.joblib")
    example = bundle["results"]["defaults"]
    print_report(bundle["results"], example, predict(bundle, example))
    print("\nSaved model.joblib")
