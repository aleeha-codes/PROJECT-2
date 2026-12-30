PRICELAB — PROJECT 2 (with Project 1 integrated)
===============================================
Open this PROJECT-2 folder in VS Code. Run one command:
    python app.py
(or: python run_project.py)
First run creates .venv and installs requirements; internet is needed.
Open http://127.0.0.1:5002/ after startup.
Project 1: Data Dashboard, Extract/Transform/Pydantic Validate/Load/EDA,
CSV + SQLite + PNG output downloads, original product thumbnails.
Project 2: Price Predictor, classification/regression results, live prediction.
No separate Project 1 folder or terminal is needed. The launcher starts the
local, API-key-protected product API on port 5003 and the web app on 5002.
A local .env with a generated API key is created automatically.
Ctrl+C stops both processes. Close old servers if either port is occupied.
Internet is needed for external product thumbnails and Chart.js browser charts.
Optional commands (stop the running dashboard first):
    python run_project.py --pipeline-only
    python run_project.py --train
The second command retrains and overwrites model.joblib. Not needed for demo.
The original saved ML model is included, using the same product data.
Project 1 reuse: ecommerce_pipeline.py, product_api.py, settings.py, products.json.
Project 2: app.py, ml_pipeline.py, ml_routes.py, model.joblib, graphs.py,
static/, templates/, output/. No redundant Project 1 app or second dashboard.
Contributor: Tehreem Adeel
How to Run (Windows):
1. python -m venv .venv
2. .venv\Scripts\activate
3. pip install -r requirements.txt
4. python run_project.py