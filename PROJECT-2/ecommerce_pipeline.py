
"""
E-Commerce Products: ETL Pipeline + Exploratory Data Analysis

Compatible with local execution and Vercel deployment.
"""

import os
import logging
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

from pydantic import BaseModel, Field, ValidationError, field_validator
from settings import get_settings

BASE_DIR = Path(__file__).resolve().parent

# Local and Vercel storage configuration
OUTPUT_DIR = (
    Path("/tmp/output")
    if os.getenv("VERCEL")
    else BASE_DIR / "output"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------
# 1. EXTRACT
# ---------------------------------------------------------------

def extract():
    """Download products from the protected Product API."""

    api_url, api_key = get_settings()

    log.info("Fetching data from API...")

    # Internal API connection for Vercel
    if os.getenv("VERCEL"):

        from product_api import app as product_api_app

        with product_api_app.test_client() as client:

            response = client.get(
                "/products",
                query_string={"limit": 0, "skip": 0},
                headers={"X-API-Key": api_key}
            )

            log.info(
                "API HTTP status: %d",
                response.status_code
            )

            if response.status_code == 401:
                raise RuntimeError(
                    "Missing or invalid API key."
                )

            if response.status_code != 200:
                raise RuntimeError(
                    f"API error: HTTP {response.status_code}"
                )

            products = response.get_json()["products"]

            log.info(
                "Extracted %d products",
                len(products)
            )

            return products

    # Original local API connection
    try:

        response = requests.get(
            api_url,
            params={"limit": 0, "skip": 0},
            headers={"X-API-Key": api_key},
            timeout=15
        )

        log.info(
            "API HTTP status: %d",
            response.status_code
        )

        if response.status_code == 401:
            raise RuntimeError(
                "The API rejected the key (HTTP 401). "
                "Check ECOMMERCE_API_KEY in your .env file."
            )

        response.raise_for_status()

    except requests.ConnectionError:

        raise RuntimeError(
            "Could not connect to the API. "
            "Is product_api.py running?"
        ) from None

    except requests.RequestException as error:

        log.error("API request failed: %s", error)

        raise

    products = response.json()["products"]

    log.info("Extracted %d products", len(products))

    return products


# ---------------------------------------------------------------
# 2. TRANSFORM
# ---------------------------------------------------------------

def transform(products):
    """Turn raw data into a clean DataFrame."""

    df = pd.DataFrame(products)

    log.info("Rows before cleaning: %d", len(df))

    log.info(
        "Missing brand values: %d",
        df["brand"].isna().sum()
        if "brand" in df else len(df)
    )

    columns = [
        "id",
        "title",
        "category",
        "brand",
        "price",
        "discountPercentage",
        "rating",
        "stock",
        "availabilityStatus"
    ]

    df = df.reindex(columns=columns).copy()

    df = df.rename(columns={
        "discountPercentage": "discount_pct",
        "availabilityStatus": "availability",
    })

    # Clean text and handle missing values

    df["title"] = (
        df["title"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["category"] = (
        df["category"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["brand"] = df["brand"].fillna("Unknown")

    df["availability"] = (
        df["availability"].fillna("Unknown")
    )

    # Convert numeric columns

    for col in ["price", "discount_pct", "rating", "stock"]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Feature engineering

    df["final_price"] = (
        df["price"] * (1 - df["discount_pct"] / 100)
    ).round(2)

    df["low_stock"] = df["stock"] < 10

    log.info("Rows after transformation: %d", len(df))

    return df


# ---------------------------------------------------------------
# 3. VALIDATE (Pydantic)
# ---------------------------------------------------------------

class ProductCheck(BaseModel):
    """The rules every product row must follow."""

    id: int | str

    title: str

    price: float = Field(gt=0)

    discount_pct: float = Field(ge=0, le=100)

    rating: float = Field(ge=0, le=5)

    stock: int = Field(ge=0)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, value):

        if not value.strip():
            raise ValueError("missing title")

        return value


def find_problem(row):
    """Return a reason if the row is bad."""

    values = {
        key: (None if pd.isna(value) else value)
        for key, value in row.items()
    }

    try:

        ProductCheck(**{
            name: values.get(name)
            for name in ProductCheck.model_fields
        })

    except ValidationError as error:

        parts = []

        for item in error.errors():

            field = ".".join(
                str(p) for p in item["loc"]
            )

            message = item["msg"].replace(
                "Value error, ", ""
            )

            parts.append(
                f"{field}: {message}"
                if field else message
            )

        return "; ".join(parts)

    return ""


def validate(df):
    """Split data into valid and rejected rows."""

    before = len(df)

    df = df.drop_duplicates(subset="id")

    log.info(
        "Removed %d duplicate rows",
        before - len(df)
    )

    df = df.copy()

    df["problem"] = [
        find_problem(row)
        for row in df.to_dict(orient="records")
    ]

    rejected = df[df["problem"] != ""]

    clean = df[df["problem"] == ""].drop(
        columns="problem"
    )

    log.info(
        "Validation: %d valid, %d rejected",
        len(clean),
        len(rejected)
    )

    return clean, rejected


# ---------------------------------------------------------------
# 4. LOAD
# ---------------------------------------------------------------

def load(clean, rejected):
    """Save results to CSV files and SQLite."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    clean.to_csv(
        OUTPUT_DIR / "clean_products.csv",
        index=False
    )

    rejected.to_csv(
        OUTPUT_DIR / "rejected_products.csv",
        index=False
    )

    # Reload CSV files for verification

    reloaded = pd.read_csv(
        OUTPUT_DIR / "clean_products.csv"
    )

    reloaded_rejected = pd.read_csv(
        OUTPUT_DIR / "rejected_products.csv"
    )

    log.info(
        "CSV reloaded: %d valid, %d rejected, %d duplicate IDs",
        len(reloaded),
        len(reloaded_rejected),
        reloaded["id"].duplicated().sum()
    )

    if (
        len(reloaded) != len(clean)
        or len(reloaded_rejected) != len(rejected)
    ):

        raise RuntimeError(
            "CSV reload row counts do not match "
            "the processed data."
        )

    # Save to SQLite database

    conn = sqlite3.connect(
        OUTPUT_DIR / "products.db"
    )

    try:

        with conn:

            clean.to_sql(
                "products",
                conn,
                if_exists="replace",
                index=False
            )

    finally:

        conn.close()

    log.info(
        "Saved files to the '%s' folder",
        OUTPUT_DIR.name
    )


# ---------------------------------------------------------------
# 5. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------

def run_eda(df):
    """Print key statistics and save charts."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n===== OVERVIEW =====")

    print("Products:", len(df))

    print("Categories:", df["category"].nunique())

    print("Brands:", df["brand"].nunique())

    print("\n===== NUMERIC SUMMARY =====")

    print(
        df[
            ["price", "discount_pct", "rating", "stock"]
        ].describe().round(2)
    )

    print("\n===== PRODUCTS PER CATEGORY =====")

    print(
        df["category"].value_counts().head(10)
    )

    # Group by category

    by_category = df.groupby("category").agg(
        products=("id", "count"),
        avg_price=("price", "mean"),
        avg_rating=("rating", "mean"),
    ).round(2)

    print("\n===== MOST EXPENSIVE CATEGORIES =====")

    print(
        by_category.sort_values(
            "avg_price",
            ascending=False
        ).head(5)
    )

    print("\n===== BEST RATED CATEGORIES =====")

    print(
        by_category.sort_values(
            "avg_rating",
            ascending=False
        ).head(5)
    )

    # Outliers using the IQR rule

    q1 = df["price"].quantile(0.25)

    q3 = df["price"].quantile(0.75)

    upper_limit = q3 + 1.5 * (q3 - q1)

    outliers = df[df["price"] > upper_limit]

    print(
        f"\n===== PRICE OUTLIERS "
        f"(above {upper_limit:.2f}) ====="
    )

    print(
        outliers[
            ["title", "category", "price"]
        ].head(10)
    )

    print("\n===== LOW STOCK PRODUCTS =====")

    print(
        f"{df['low_stock'].sum()} products "
        "have fewer than 10 units"
    )

    print("\n===== CORRELATIONS =====")

    print(
        df[
            ["price", "discount_pct", "rating", "stock"]
        ].corr().round(2)
    )

    save_charts(df, by_category)


# ---------------------------------------------------------------
# 6. SAVE CHARTS
# ---------------------------------------------------------------

def save_charts(df, by_category):
    """Create and save three simple charts."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Chart 1: Price distribution

    plt.figure(figsize=(7, 4))

    plt.hist(
        df["price"],
        bins=30,
        color="steelblue",
        edgecolor="white"
    )

    plt.title("Price Distribution")

    plt.xlabel("Price ($)")

    plt.ylabel("Number of products")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "price_distribution.png"
    )

    plt.close()

    # Chart 2: Average price per category

    top10 = by_category.sort_values(
        "avg_price"
    ).tail(10)

    plt.figure(figsize=(7, 5))

    plt.barh(
        top10.index,
        top10["avg_price"],
        color="darkorange"
    )

    plt.title("Average Price by Category (Top 10)")

    plt.xlabel("Average price ($)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "avg_price_by_category.png"
    )

    plt.close()

    # Chart 3: Price vs rating

    plt.figure(figsize=(7, 4))

    plt.scatter(
        df["price"],
        df["rating"],
        alpha=0.6,
        color="seagreen"
    )

    plt.title("Price vs Rating")

    plt.xlabel("Price ($)")

    plt.ylabel("Rating")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "price_vs_rating.png"
    )

    plt.close()

    log.info("Charts saved")


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------

def main():

    products = extract()

    df = transform(products)

    clean, rejected = validate(df)

    load(clean, rejected)

    run_eda(clean)


if __name__ == "__main__":
    main()
