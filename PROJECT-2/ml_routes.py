
"""Flask routes for the Highly Rated Product Predictor."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from flask import Blueprint, jsonify, render_template, request

from ml_pipeline import NUMERIC, CATEGORICAL, predict, random_product

ml = Blueprint("ml", __name__)

MODEL_PATH = Path(__file__).with_name("model.joblib")
BUNDLE = joblib.load(MODEL_PATH)


def _parse(form):
    """Convert submitted values into the model input format."""

    product = {
        "price": float(form["price"]),
        "category": str(form["category"]),
        "availability": str(form["availability"]),
    }

    if product["price"] < 0:
        raise ValueError("Price cannot be negative.")

    return product


@ml.route("/ml", methods=["GET", "POST"])
def ml_page():
    results = BUNDLE["results"]

    values = dict(results["defaults"])
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values.update({
                "price": request.form.get("price", ""),
                "category": request.form.get("category", ""),
                "availability": request.form.get("availability", ""),
            })

            prediction = predict(BUNDLE, _parse(values))

        except (ValueError, KeyError):
            error = "Please enter valid product details."

    return render_template(
        "ml.html",
        r=results,
        values=values,
        prediction=prediction,
        error=error,
        categories=BUNDLE["categories"],
        availability_values=BUNDLE["availability_values"],
    )


@ml.route("/ml/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        product = _parse(data)
        result = predict(BUNDLE, product)

        return jsonify({
            "input": product,
            "prediction": result,
        })

    except (ValueError, KeyError, TypeError):
        return jsonify({
            "error": "Please enter valid product details."
        }), 400


@ml.route("/ml/api/random", methods=["GET"])
def api_random():
    product = random_product(BUNDLE, np.random.default_rng())

    return jsonify({
        "input": product,
        "prediction": predict(BUNDLE, product),
    })


@lru_cache(maxsize=1)
def _live_histogram():
    import ecommerce_pipeline as etl

    clean, _ = etl.validate(
        etl.transform(etl.extract())
    )

    counts, edges = np.histogram(clean["price"], bins=12)

    return {
        "labels": [
            f"{edges[i]:.0f}-{edges[i + 1]:.0f}"
            for i in range(len(counts))
        ],
        "counts": [int(value) for value in counts],
    }


@ml.route("/ml/api/price-distribution", methods=["GET"])
def api_price_distribution():
    try:
        return jsonify(_live_histogram())

    except Exception as error:
        return jsonify({"error": str(error)}), 503
