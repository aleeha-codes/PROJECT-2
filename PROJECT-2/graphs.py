
"""Visualization functions for the Highly Rated Product ML project."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
GRAPH_DIR = BASE_DIR / "static" / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, filename):
    """Save a chart and close its figure."""
    path = GRAPH_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def model_comparison(scores, metric="F1 Score"):
    """Plot model comparison using F1 scores."""

    names = list(scores.keys())
    values = list(scores.values())

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(names, values)

    ax.set_title("Machine Learning Model Comparison")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    return _save(fig, "model_comparison.png")


def confusion_heatmap(
    y_true,
    y_pred,
    labels=("Not Highly Rated", "Highly Rated"),
):
    """Create a binary classification confusion matrix."""

    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Highly Rated Product Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, rotation=15)
    ax.set_yticklabels(labels)

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="black",
                fontsize=13,
            )

    return _save(fig, "confusion_matrix.png")


def feature_importance_chart(feature_importance):
    """Plot the most important model features."""

    items = feature_importance[:10]

    if not items:
        raise ValueError("No feature importance data available.")

    names = [item["feature"] for item in items]
    values = [item["importance"] for item in items]

    fig, ax = plt.subplots(figsize=(9, 6))

    positions = np.arange(len(names))

    ax.barh(positions, values)
    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    ax.invert_yaxis()

    ax.set_title("Highly Rated Prediction - Feature Importance")
    ax.set_xlabel("Importance")

    return _save(fig, "feature_importance.png")


def price_distribution(prices):
    """Plot the product price distribution."""

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(prices, bins=12, edgecolor="black")

    ax.set_title("Product Price Distribution")
    ax.set_xlabel("Price")
    ax.set_ylabel("Number of Products")
    ax.grid(axis="y", alpha=0.2)

    return _save(fig, "price_distribution.png")
