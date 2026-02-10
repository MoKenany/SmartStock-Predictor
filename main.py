from flask import Flask, request, jsonify
import pandas as pd
from flask import send_from_directory
import os

from core.feature_engineering import build_features
from core.stock_inference import run_inference


# =============================
# Input Schema (Required Fields)
# =============================
REQUIRED_COLUMNS = {
    "Date",
    "Store ID",
    "Product ID",
    "Units Sold",
    "Inventory Level",
    "Category",
    "Seasonality",
    "Discount"
}


# =============================
# Validation & Prediction Logic
# =============================
def validate_input(records: list) -> None:
    if not records or not isinstance(records, list):
        raise ValueError("Input must be a non-empty list of records")

    missing = REQUIRED_COLUMNS - set(records[0].keys())
    if missing:
        raise ValueError(f"Missing required fields: {missing}")


def run_prediction(records: list) -> list:
    validate_input(records)

    df_raw = pd.DataFrame(records)

    df_features = build_features(df_raw)
    df_result = run_inference(df_features)
    df_result = (
    df_result
    .sort_values("Date")
    .groupby("SKU", as_index=False)
    .tail(1)
    )


    response_df = df_result[
        [
            "SKU",
            "Decision",
            "Dead_Probability",
            "Slow_Probability",
            "Fast_Probability",
            "Recommended_Action"
        ]
    ]

    return response_df.to_dict(orient="records")


# =============================
# Flask App
# =============================
app = Flask(__name__)
@app.route("/me")
def home():
    return "Welcome to the Stock Prediction API! Made By Mohamded El-Kenany "

@app.route("/")
def index():
    return "StockSense API is running"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        records = request.get_json()
        result = run_prediction(records)
        return jsonify(result), 200

    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    except Exception:
        return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(debug=True)
