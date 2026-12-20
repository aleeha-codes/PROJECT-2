"""Flask routes for the ML page. In app.py:
    from ml_routes import ml
    app.register_blueprint(ml)
Pages / endpoints:
    /ml                       Model results + predict form
    /ml/api/predict  (POST)   JSON prediction for the form values
    /ml/api/random   (GET)    random product + its prediction
    /ml/api/price-distribution  histogram data (only used by models saved
                              before the charts were stored in model.joblib)
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from flask import Blueprint, jsonify, render_template, request

from ml_pipeline import CATEGORICAL, NUMERIC, TIERS, predict, random_product

ml = Blueprint("ml", __name__)
BUNDLE = joblib.load(Path(__file__).with_name("model.joblib"))


def _parse(form):
    """Turn form/JSON values into a product dict (raises ValueError on bad numbers)."""
    return {k: float(form[k]) if k in NUMERIC else str(form[k]) for k in NUMERIC + CATEGORICAL}


@ml.route("/ml", methods=["GET", "POST"])
def ml_page():
    results = BUNDLE["results"]
    values, prediction, error = dict(results["defaults"]), None, None
    if request.method == "POST":  # works even without JavaScript
        values.update({k: request.form.get(k, "") for k in NUMERIC + CATEGORICAL})
        try:
            prediction = predict(BUNDLE, _parse(values))
        except (ValueError, KeyError):
            error = "Please enter a number in every numeric field."
    return render_template("ml.html", r=results, tiers=TIERS, numeric=NUMERIC,
                           categorical=CATEGORICAL, values=values,
                           prediction=prediction, error=error,
                           charts=results.get("charts"))


@ml.route("/ml/api/predict", methods=["POST"])
def api_predict():
    try:
        product = _parse(request.get_json(force=True))
        return jsonify({"input": product, "prediction": predict(BUNDLE, product)})
    except (ValueError, KeyError, TypeError):
        return jsonify({"error": "Please enter a number in every numeric field."}), 400


@ml.route("/ml/api/random")
def api_random():
    product = random_product(BUNDLE, np.random.default_rng())
    return jsonify({"input": product, "prediction": predict(BUNDLE, product)})


@lru_cache(maxsize=1)
def _live_histogram():
    import ecommerce_pipeline as etl
    clean, _ = etl.validate(etl.transform(etl.extract()))
    counts, edges = np.histogram(clean["price"], bins=12)
    return {"labels": [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(len(counts))],
            "counts": [int(c) for c in counts]}


@ml.route("/ml/api/price-distribution")
def api_price_distribution():
    try:
        return jsonify(_live_histogram())
    except Exception as error:  # no internet / API down
        return jsonify({"error": str(error)}), 503
