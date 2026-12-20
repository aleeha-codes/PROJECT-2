"""
E-Commerce Products: ETL Pipeline + Exploratory Data Analysis

Steps:
  1. Extract   - get product data from MY OWN API (product_api.py, needs my API key)
  2. Transform - clean the data with pandas and add useful columns
  3. Validate  - check every row with a Pydantic model (good rows vs bad rows)
  4. Load      - save to CSV and SQLite
  5. EDA       - print statistics and save charts

Install: pip install requests pandas matplotlib pydantic pydantic-settings
Setup:   .env file next to this script with
             ECOMMERCE_API_URL=http://127.0.0.1:5003/products
             ECOMMERCE_API_KEY=your_secret_key
Run:     python run_project.py --pipeline-only (starts the bundled API automatically)
"""

import logging
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files, never open a window
import matplotlib.pyplot as plt
import pandas as pd
import requests
from pydantic import BaseModel, Field, ValidationError, field_validator
from settings import get_settings

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "output"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------
# 1. EXTRACT
# ---------------------------------------------------------------
def extract():
    """Download products from my API (sending the API key) and return a list of dicts."""
    api_url, api_key = get_settings()
    log.info("Fetching data from API...")
    try:
        response = requests.get(
            api_url, params={"limit": 0, "skip": 0},
            headers={"X-API-Key": api_key}, timeout=15
        )
        log.info("API HTTP status: %d", response.status_code)
        if response.status_code == 401:
            raise RuntimeError("The API rejected the key (HTTP 401). Check ECOMMERCE_API_KEY in your .env file.")
        response.raise_for_status()  # raises an error for 404, 500, etc.
    except requests.ConnectionError:
        raise RuntimeError("Could not connect to the API. Is product_api.py running?") from None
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
    """Turn raw data into a clean DataFrame with the columns we need."""
    df = pd.DataFrame(products)
    log.info("Rows before cleaning: %d", len(df))
    log.info("Missing brand values: %d", df["brand"].isna().sum() if "brand" in df else len(df))

    # Keep only useful columns (reindex also tolerates a missing column)
    columns = ["id", "title", "category", "brand", "price",
               "discountPercentage", "rating", "stock", "availabilityStatus"]
    df = df.reindex(columns=columns).copy()

    # Rename to snake_case
    df = df.rename(columns={
        "discountPercentage": "discount_pct",
        "availabilityStatus": "availability",
    })

    # Clean text and handle missing values
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("unknown").astype(str).str.strip().str.lower()
    df["brand"] = df["brand"].fillna("Unknown")
    df["availability"] = df["availability"].fillna("Unknown")

    # Make sure number columns really are numbers
    for col in ["price", "discount_pct", "rating", "stock"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # New columns (feature engineering)
    df["final_price"] = (df["price"] * (1 - df["discount_pct"] / 100)).round(2)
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
    """Return a reason if the row is bad, otherwise an empty string."""
    # Missing numbers (NaN) become None so Pydantic reports them clearly
    values = {key: (None if pd.isna(value) else value) for key, value in row.items()}
    try:
        ProductCheck(**{name: values.get(name) for name in ProductCheck.model_fields})
    except ValidationError as error:
        parts = []
        for item in error.errors():
            field = ".".join(str(p) for p in item["loc"])
            message = item["msg"].replace("Value error, ", "")
            parts.append(f"{field}: {message}" if field else message)
        return "; ".join(parts)
    return ""


def validate(df):
    """Split the data into valid rows and rejected rows."""
    # Remove duplicate ids first
    before = len(df)
    df = df.drop_duplicates(subset="id")
    log.info("Removed %d duplicate rows", before - len(df))

    df = df.copy()
    df["problem"] = [find_problem(row) for row in df.to_dict(orient="records")]

    rejected = df[df["problem"] != ""]
    clean = df[df["problem"] == ""].drop(columns="problem")

    log.info("Validation: %d valid, %d rejected", len(clean), len(rejected))
    return clean, rejected


# ---------------------------------------------------------------
# 4. LOAD
# ---------------------------------------------------------------
def load(clean, rejected):
    """Save the results to CSV files and a SQLite database."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    clean.to_csv(OUTPUT_DIR / "clean_products.csv", index=False)
    rejected.to_csv(OUTPUT_DIR / "rejected_products.csv", index=False)

    # Reload both files immediately to verify that the CSVs were written.
    reloaded = pd.read_csv(OUTPUT_DIR / "clean_products.csv")
    reloaded_rejected = pd.read_csv(OUTPUT_DIR / "rejected_products.csv")
    log.info("CSV reloaded: %d valid, %d rejected, %d duplicate IDs",
             len(reloaded), len(reloaded_rejected), reloaded["id"].duplicated().sum())
    if len(reloaded) != len(clean) or len(reloaded_rejected) != len(rejected):
        raise RuntimeError("CSV reload row counts do not match the processed data.")

    with sqlite3.connect(OUTPUT_DIR / "products.db") as conn:
        clean.to_sql("products", conn, if_exists="replace", index=False)
    conn.close()  # ("with" saves the changes but does not close the file)

    log.info("Saved files to the '%s' folder", OUTPUT_DIR.name)


# ---------------------------------------------------------------
# 5. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------
def run_eda(df):
    """Print key statistics and save charts."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\n===== OVERVIEW =====")
    print("Products:", len(df))
    print("Categories:", df["category"].nunique())
    print("Brands:", df["brand"].nunique())

    print("\n===== NUMERIC SUMMARY =====")
    print(df[["price", "discount_pct", "rating", "stock"]].describe().round(2))

    print("\n===== PRODUCTS PER CATEGORY =====")
    print(df["category"].value_counts().head(10))

    # Group by category: average price and rating
    by_category = df.groupby("category").agg(
        products=("id", "count"),
        avg_price=("price", "mean"),
        avg_rating=("rating", "mean"),
    ).round(2)

    print("\n===== MOST EXPENSIVE CATEGORIES =====")
    print(by_category.sort_values("avg_price", ascending=False).head(5))

    print("\n===== BEST RATED CATEGORIES =====")
    print(by_category.sort_values("avg_rating", ascending=False).head(5))

    # Outliers using the IQR rule
    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    upper_limit = q3 + 1.5 * (q3 - q1)
    outliers = df[df["price"] > upper_limit]
    print(f"\n===== PRICE OUTLIERS (above {upper_limit:.2f}) =====")
    print(outliers[["title", "category", "price"]].head(10))

    print("\n===== LOW STOCK PRODUCTS =====")
    print(f"{df['low_stock'].sum()} products have fewer than 10 units")

    print("\n===== CORRELATIONS =====")
    print(df[["price", "discount_pct", "rating", "stock"]].corr().round(2))

    save_charts(df, by_category)


def save_charts(df, by_category):
    """Create and save three simple charts."""
    # Chart 1: price distribution
    plt.figure(figsize=(7, 4))
    plt.hist(df["price"], bins=30, color="steelblue", edgecolor="white")
    plt.title("Price Distribution")
    plt.xlabel("Price ($)")
    plt.ylabel("Number of products")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_distribution.png")
    plt.close()

    # Chart 2: average price per category (top 10)
    top10 = by_category.sort_values("avg_price").tail(10)
    plt.figure(figsize=(7, 5))
    plt.barh(top10.index, top10["avg_price"], color="darkorange")
    plt.title("Average Price by Category (Top 10)")
    plt.xlabel("Average price ($)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "avg_price_by_category.png")
    plt.close()

    # Chart 3: price vs rating
    plt.figure(figsize=(7, 4))
    plt.scatter(df["price"], df["rating"], alpha=0.6, color="seagreen")
    plt.title("Price vs Rating")
    plt.xlabel("Price ($)")
    plt.ylabel("Rating")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_vs_rating.png")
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
