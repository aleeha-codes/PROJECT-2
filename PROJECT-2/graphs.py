"""Three graphs for Project 2, saved as PNGs in static/graphs/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw without a screen (needed inside Flask/servers)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

OUT = Path(__file__).parent / "static" / "graphs"
BLUE = "#2a78d6"


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    return f"graphs/{name}"


def price_distribution(prices):
    """Graph 1. prices: the price column of the clean data."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pd.Series(prices).dropna(), bins=30, color=BLUE, edgecolor="white")
    ax.set(title="Product Price Distribution", xlabel="Price",
           ylabel="Number of products")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "price_distribution.png")


def model_comparison(scores, metric="CV score"):
    """Graph 2. scores: {model name: score}, e.g. search.best_score_ per model."""
    s = pd.Series(scores).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(s.index, s.values, color=BLUE, height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set(title="Model Comparison", xlabel=metric)
    ax.margins(x=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "model_comparison.png")


def price_bands(prices, train_prices):
    """Turn prices into Low / Medium / High, using cut-offs from TRAINING data."""
    low, high = pd.Series(train_prices).quantile([1 / 3, 2 / 3])
    return ["Low" if p <= low else "Medium" if p <= high else "High"
            for p in prices]


def confusion_heatmap(y_true, y_pred, labels=("Low", "Medium", "High")):
    """Graph 3. y_true / y_pred must be class labels, not raw prices."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=list(labels), cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    return _save(fig, "confusion_matrix.png")
