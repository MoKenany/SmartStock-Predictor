import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Tuple

# ================= Paths =================
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "Models"


# ================= Artifact Loading =================
def load_artifacts() -> Tuple[object, list, dict]:
    """
    Load trained model and preprocessing artifacts.
    """
    model = joblib.load(MODEL_DIR / "xgb_dead_stock_model.pkl")
    feature_cols = joblib.load(MODEL_DIR / "feature_columns.pkl")
    preproc = joblib.load(MODEL_DIR / "preprocessing_artifacts.pkl")
    return model, feature_cols, preproc


# ================= Preprocessing =================
def preprocess_input(
    df: pd.DataFrame,
    feature_cols: list,
    preproc: dict
) -> pd.DataFrame:
    """
    Apply the same preprocessing steps used during training.
    """
    X = df[feature_cols].copy().replace([np.inf, -np.inf], np.nan)

    # Clip weeks of supply using the training-time cap
    X["Weeks_of_Supply"] = X["Weeks_of_Supply"].clip(
        upper=preproc["weeks_of_supply_cap"]
    )

    # Median imputation using saved statistics
    for col, median in preproc["median_values"].items():
        if col in X.columns:
            X[col] = X[col].fillna(median)

    return X


# ================= Prediction Core =================
def predict_dead_probability(
    df: pd.DataFrame,
    model,
    feature_cols: list,
    preproc: dict
) -> pd.DataFrame:
    X = preprocess_input(df, feature_cols, preproc)
    probs = model.predict_proba(X)

    df = df.copy()

    # TSI-aware dynamic guardrail
    tsi = df["Time_Sensitivity_Index"].fillna(0.5)

    # Dynamic patience calculation
    df["Dynamic_Patience"] = 12 / (tsi + 0.1)

    rule_overstock = (
        (df["Days_Since_Last_Sale"] >= df["Dynamic_Patience"]) &
        (df["Weeks_of_Supply"] >= 1.0)
    )

    rule_zombie = (
        df["Days_Since_Last_Sale"] >= (df["Dynamic_Patience"] * 2.0)
    )

    rule_dead_mask = rule_overstock | rule_zombie

    df["Dead_Probability"] = 0.0
    df["Slow_Probability"] = probs[:, 1]
    df["Fast_Probability"] = probs[:, 2]

    df.loc[rule_dead_mask, "Dead_Probability"] = 1.0
    df.loc[rule_dead_mask, "Slow_Probability"] = 0.0
    df.loc[rule_dead_mask, "Fast_Probability"] = 0.0

    return df


# ================= Decision Logic =================
def apply_decision_logic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert probabilities into business decisions.
    """

    def decision(row):
        p_dead = row["Dead_Probability"]
        p_slow = row["Slow_Probability"]
        p_fast = row["Fast_Probability"]

        p_normal = 1.0 - (p_dead + p_slow + p_fast)

        if p_dead >= 0.5:
            return "CRITICAL"

        if p_fast >= 0.7:
            return "TRENDING"

        if p_slow >= 0.75 and p_slow > (p_normal + 0.1):
            return "WATCHLIST"

        return "NORMAL"

    action_map = {
        "CRITICAL": "Immediate discount (30-50%) / Supplier return",
        "TRENDING": "Restock immediately / Check pricing elasticity",
        "WATCHLIST": "Monitor daily + Mild promotion (10-15%)",
        "NORMAL": "No action required"
    }

    df = df.copy()
    df["Decision"] = df.apply(decision, axis=1)
    df["Recommended_Action"] = df["Decision"].map(action_map)
    return df


# ================= Public Entry Point =================
def run_inference(df: pd.DataFrame) -> pd.DataFrame:
    """
    Safe entry point for API or batch usage.
    """
    model, feature_cols, preproc = load_artifacts()

    df_probs = predict_dead_probability(
        df,
        model,
        feature_cols,
        preproc
    )

    df_final = apply_decision_logic(df_probs)
    return df_final
