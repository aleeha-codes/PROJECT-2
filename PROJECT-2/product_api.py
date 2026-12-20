"""
My own Products API (protected by an API key).

It serves the products saved in products.json, and only answers
requests that send the correct key in the "X-API-Key" header.

Setup:   put ECOMMERCE_API_KEY=<your secret key> in the .env file
Run:     python product_api.py        (keep this window open)
Test:    http://127.0.0.1:5003/products   -> 401 without the key, data with it
"""

import json
import os
import secrets
from pathlib import Path

from flask import Flask, jsonify, request
from settings import get_settings

BASE_DIR = Path(__file__).resolve().parent
_, API_KEY = get_settings()
DATA_FILE = BASE_DIR / "products.json"

if not DATA_FILE.exists():
    raise SystemExit("products.json not found. Restore it from the project ZIP.")

with open(DATA_FILE, encoding="utf-8") as file:
    PRODUCTS = json.load(file)  # a JSON array of product dicts

app = Flask(__name__)


@app.before_request
def require_api_key():
    """Reject every request that does not carry the right key."""
    sent_key = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(sent_key.encode(), API_KEY.encode()):
        return jsonify({"error": "Missing or invalid API key"}), 401


@app.route("/products")
def products():
    """Return products like DummyJSON does: ?limit=10&skip=20 (limit=0 means all)."""
    try:
        limit = int(request.args.get("limit", "0"))
        skip = int(request.args.get("skip", "0"))
    except ValueError:
        return jsonify({"error": "limit and skip must be integers"}), 400
    if limit < 0 or skip < 0:
        return jsonify({"error": "limit and skip must be non-negative"}), 400
    chunk = PRODUCTS[skip:] if limit <= 0 else PRODUCTS[skip:skip + limit]
    return jsonify({"products": chunk, "total": len(PRODUCTS), "skip": skip, "limit": limit})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PRODUCT_API_PORT", "5003")), use_reloader=False)
