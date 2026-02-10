import pandas as pd
import numpy as np

# =========================================================
# Helper Functions
# =========================================================
def _safe_divide(a, b):
    """
    Safe division to avoid division by zero.
    Returns NaN instead of inf when denominator is zero.
    """
    return np.where(b == 0, np.nan, a / b)


# =========================================================
# Feature Engineering Pipeline
# =========================================================
def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build feature matrix from raw transactional data.
    Features cover time sensitivity, sales stability, and demand trends.
    """

    df = raw_df.copy()

    # -------------------------
    # Date & SKU Preparation
    # -------------------------
    df["Date"] = pd.to_datetime(df["Date"])
    df["SKU"] = df["Store ID"].astype(str) + "_" + df["Product ID"].astype(str)

    df.sort_values(["SKU", "Date"], inplace=True)

    # -------------------------
    # Days Since Last Sale & Recency
    # -------------------------
    df["Last_Sale_Date"] = df["Date"].where(df["Units Sold"] > 0)
    df["Last_Sale_Date"] = df.groupby("SKU")["Last_Sale_Date"].ffill()

    df["Days_Since_Last_Sale"] = (
        df["Date"] - df["Last_Sale_Date"]
    ).dt.days

    first_seen = df.groupby("SKU")["Date"].transform("min")
    days_since_start = (df["Date"] - first_seen).dt.days
    df["Days_Since_Last_Sale"] = df["Days_Since_Last_Sale"].fillna(days_since_start)

    df["Recency_Log"] = np.log1p(df["Days_Since_Last_Sale"])

    # -------------------------
    # Weeks of Supply (Capped)
    # -------------------------
    avg_daily_sales = (
        df.groupby("SKU")["Units Sold"]
        .rolling(window=28, min_periods=7)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["Avg_Weekly_Sales"] = avg_daily_sales * 7

    df["Weeks_of_Supply"] = _safe_divide(
        df["Inventory Level"],
        df["Avg_Weekly_Sales"]
    )

    df["Weeks_of_Supply"] = df["Weeks_of_Supply"].clip(upper=52)

    # -------------------------
    # Sales Volatility (Coefficient of Variation)
    # -------------------------
    rolling_std = (
        df.groupby("SKU")["Units Sold"]
        .rolling(window=28, min_periods=7)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["Sales_CV"] = _safe_divide(rolling_std, avg_daily_sales)

    # -------------------------
    # Demand Trend (Slope)
    # -------------------------
    def _trend(series):
        if len(series) < 10:
            return np.nan
        x = np.arange(len(series))
        return np.polyfit(x, series, 1)[0]

    df["Demand_Trend"] = (
        df.groupby("SKU")["Units Sold"]
        .rolling(window=30, min_periods=10)
        .apply(_trend, raw=False)
        .reset_index(level=0, drop=True)
    )

    # -------------------------
    # Category Z-Score
    # -------------------------
    cat_mean = df.groupby("Category")["Units Sold"].transform("mean")
    cat_std = df.groupby("Category")["Units Sold"].transform("std")

    df["Category_Z_Score"] = _safe_divide(
        df["Units Sold"] - cat_mean,
        cat_std
    )

    # -------------------------
    # Stock Maturity Index
    # -------------------------
    df["Days_Since_First_Appearance"] = (df["Date"] - first_seen).dt.days

    lifecycle_map = {
        "Groceries": 30,
        "Clothing": 120,
        "Toys": 180,
        "Electronics": 365,
        "Furniture": 730
    }

    df["Expected_Lifecycle_Days"] = df["Category"].map(lifecycle_map)

    df["Stock_Maturity_Index"] = _safe_divide(
        df["Days_Since_First_Appearance"],
        df["Expected_Lifecycle_Days"]
    )

    # -------------------------
    # Discount Dependency
    # -------------------------
    discounted_sales = df["Units Sold"].where(df["Discount"] > 0)

    df["Discount_Dependency"] = _safe_divide(
        discounted_sales.groupby(df["SKU"]).transform("mean"),
        df.groupby("SKU")["Units Sold"].transform("mean")
    )

    # -------------------------
    # Time Sensitivity Index (TSI)
    # -------------------------
    category_sensitivity = {
        "Groceries": 0.9,
        "Clothing": 0.6,
        "Toys": 0.5,
        "Electronics": 0.3,
        "Furniture": 0.1
    }

    seasonality_sensitivity = {
        "Summer": 0.7,
        "Autumn": 0.4,
        "Winter": 0.8,
        "Spring": 0.5
    }

    df["Category_Sensitivity"] = df["Category"].map(category_sensitivity)
    df["Seasonality_Sensitivity"] = df["Seasonality"].map(seasonality_sensitivity)

    df["Time_Sensitivity_Index"] = (
        0.7 * df["Category_Sensitivity"] +
        0.3 * df["Seasonality_Sensitivity"]
    )

    df["Time_Sensitivity_Index"] = df["Time_Sensitivity_Index"].fillna(0.5)

    # -------------------------
    # Return Feature Matrix
    # -------------------------
    return df
