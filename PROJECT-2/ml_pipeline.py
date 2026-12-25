
"""Highly Rated Products — Machine Learning Pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import ecommerce_pipeline as etl


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

NUMERIC = (
    "price",
    "log_price",
    "price_outlier",
    "category_relative_price",
)

CATEGORICAL = (
    "category",
    "availability",
)

FEATURES = list(NUMERIC + CATEGORICAL)
TARGET = "highly_rated"


def get_clean_data():
    """Get validated product data from Project 1 ETL."""
    extracted = etl.extract()
    transformed = etl.transform(extracted)
    clean, rejected = etl.validate(transformed)

    if clean.empty:
        raise ValueError("No clean products available for ML training.")

    required = {"price", "rating", "category", "availability"}
    missing = required - set(clean.columns)

    if missing:
        raise ValueError(
            f"Required columns missing from ETL data: {sorted(missing)}"
        )

    return clean.copy()


def prepare_features(data, category_means=None, global_mean=None,
                     lower_bound=None, upper_bound=None):
    """Create model features using training-data statistics."""

    df = data.copy()

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    if category_means is None:
        category_means = df.groupby("category")["price"].mean()

    if global_mean is None:
        global_mean = df["price"].mean()

    if lower_bound is None or upper_bound is None:
        q1 = df["price"].quantile(0.25)
        q3 = df["price"].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

    category_average = (
        df["category"].map(category_means).fillna(global_mean)
    )

    df["log_price"] = np.log1p(df["price"].clip(lower=0))

    df["price_outlier"] = (
        (df["price"] < lower_bound) |
        (df["price"] > upper_bound)
    ).astype(int)

    df["category_relative_price"] = (
        df["price"] / category_average.replace(0, np.nan)
    )

    return df, {
        "category_means": category_means.to_dict(),
        "global_mean": float(global_mean),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
    }


def build_pipeline():
    """Create preprocessing and classification pipeline."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, list(NUMERIC)),
        ("categorical", categorical_pipeline, list(CATEGORICAL)),
    ])

    return preprocessing


def get_models(preprocessing):
    """Create baseline and machine learning models."""

    return {
        "Dummy Classifier": Pipeline([
            ("preprocessing", preprocessing),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),

        "Logistic Regression": Pipeline([
            ("preprocessing", preprocessing),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            )),
        ]),

        "Random Forest": Pipeline([
            ("preprocessing", preprocessing),
            ("model", RandomForestClassifier(
                random_state=42,
                class_weight="balanced"
            )),
        ]),

        "Gradient Boosting": Pipeline([
            ("preprocessing", preprocessing),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]),
    }


def evaluate_model(model, X_test, y_test):
    """Calculate all required classification metrics."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }


def train_and_save():
    """Train, tune, evaluate and save the final model."""

    clean = get_clean_data()

    clean[TARGET] = (clean["rating"] >= 4).astype(int)

    class_counts = clean[TARGET].value_counts()

    if len(class_counts) != 2 or class_counts.min() < 5:
        raise ValueError(
            "Both target classes need at least 5 products for "
            "stratified 5-fold cross-validation."
        )

    train_raw, test_raw = train_test_split(
        clean,
        test_size=0.20,
        random_state=42,
        stratify=clean[TARGET],
    )

    train_data, feature_stats = prepare_features(train_raw)

    test_data, _ = prepare_features(
        test_raw,
        category_means=pd.Series(feature_stats["category_means"]),
        global_mean=feature_stats["global_mean"],
        lower_bound=feature_stats["lower_bound"],
        upper_bound=feature_stats["upper_bound"],
    )

    X_train = train_data[FEATURES]
    X_test = test_data[FEATURES]

    y_train = train_data[TARGET]
    y_test = test_data[TARGET]

    preprocessing = build_pipeline()
    models = get_models(preprocessing)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    comparisons = {}
    best_name = None
    best_score = -1
    best_model = None

    for name, model in models.items():

        if name == "Dummy Classifier":
            model.fit(X_train, y_train)
            comparisons[name] = {
                "cv_f1": None,
                "test": evaluate_model(model, X_test, y_test),
            }
            continue

        if name == "Logistic Regression":
            parameters = {
                "model__C": [0.01, 0.1, 1, 10],
            }

        elif name == "Random Forest":
            parameters = {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 5, 10],
            }

        else:
            parameters = {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
            }

        search = GridSearchCV(
            estimator=model,
            param_grid=parameters,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )

        search.fit(X_train, y_train)

        tuned_model = search.best_estimator_
        cv_f1 = float(search.best_score_)
        test_metrics = evaluate_model(tuned_model, X_test, y_test)

        comparisons[name] = {
            "cv_f1": cv_f1,
            "best_parameters": search.best_params_,
            "test": test_metrics,
        }

        if cv_f1 > best_score:
            best_score = cv_f1
            best_name = name
            best_model = tuned_model

    if best_model is None:
        raise RuntimeError("No machine learning model was trained.")

    best_test = evaluate_model(best_model, X_test, y_test)

    try:
        feature_names = (
            best_model.named_steps["preprocessing"]
            .get_feature_names_out()
            .tolist()
        )

        classifier = best_model.named_steps["model"]

        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
        elif hasattr(classifier, "coef_"):
            importances = np.abs(classifier.coef_[0])
        else:
            importances = np.zeros(len(feature_names))

        feature_importance = sorted(
            [
                {"feature": name, "importance": float(value)}
                for name, value in zip(feature_names, importances)
            ],
            key=lambda item: item["importance"],
            reverse=True,
        )

    except (AttributeError, ValueError):
        feature_importance = []

    defaults = {
        "price": float(clean["price"].median()),
        "category": str(clean["category"].mode().iloc[0]),
        "availability": str(clean["availability"].mode().iloc[0]),
    }

    results = {
        "dataset": {
            "total_products": int(len(clean)),
            "train_rows": int(len(train_data)),
            "test_rows": int(len(test_data)),
            "highly_rated_count": int(clean[TARGET].sum()),
            "not_highly_rated_count": int(
                (clean[TARGET] == 0).sum()
            ),
        },
        "defaults": defaults,
        "best_model": best_name,
        "best_cv_f1": float(best_score),
        "final_metrics": best_test,
        "comparisons": comparisons,
        "feature_importance": feature_importance,
    }

    bundle = {
        "model": best_model,
        "results": results,
        "feature_stats": feature_stats,
        "categories": sorted(clean["category"].dropna().astype(str).unique()),
        "availability_values": sorted(
            clean["availability"].dropna().astype(str).unique()
        ),
        "feature_names": FEATURES,
    }

    joblib.dump(bundle, MODEL_PATH)

    print("\nHIGHLY RATED PRODUCT MODEL")
    print("-------------------------")
    print("Best model:", best_name)
    print("Cross-validation F1:", round(best_score, 4))
    print("Test metrics:", best_test)
    print("Saved model:", MODEL_PATH)

    return bundle


def _make_prediction_features(bundle, product):
    """Convert user input into the trained model's feature format."""

    price = float(product["price"])

    if price < 0:
        raise ValueError("Price cannot be negative.")

    stats = bundle["feature_stats"]

    category = str(product["category"])
    availability = str(product["availability"])

    category_average = stats["category_means"].get(
        category,
        stats["global_mean"],
    )

    row = pd.DataFrame([{
        "price": price,
        "log_price": np.log1p(price),
        "price_outlier": int(
            price < stats["lower_bound"] or
            price > stats["upper_bound"]
        ),
        "category_relative_price": (
            price / category_average if category_average else 0
        ),
        "category": category,
        "availability": availability,
    }])

    return row[FEATURES]


def predict(bundle, product):
    """Predict whether a product is highly rated."""

    features = _make_prediction_features(bundle, product)
    model = bundle["model"]

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0, 1])

    return {
        "prediction": prediction,
        "label": (
            "Highly Rated" if prediction == 1
            else "Not Highly Rated"
        ),
        "probability": probability,
        "highly_rated_probability": probability,
    }


def random_product(bundle, rng=None):
    """Generate a random valid product input."""

    rng = rng or np.random.default_rng()
    defaults = bundle["results"]["defaults"]

    categories = bundle["categories"]
    availability_values = bundle["availability_values"]

    return {
        "price": round(
            float(defaults["price"]) * float(rng.uniform(0.5, 1.5)),
            2,
        ),
        "category": str(rng.choice(categories)),
        "availability": str(rng.choice(availability_values)),
    }


if __name__ == "__main__":
    train_and_save()
