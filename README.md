# 📦 StockSense – AI-Powered Inventory Intelligence

StockSense is an **AI-driven decision support system** designed to help **small and medium retail businesses** detect inventory risks early, optimize stock levels, and improve cash flow.

Instead of relying on gut feeling or static rules, StockSense analyzes **sales behavior over time** and translates it into **clear, actionable business decisions**.

---

## 🚨 The Problem

Retail businesses suffer from two major (and costly) issues:

- **Overstock**: Capital locked in slow-moving or dead inventory.
- **Stockouts**: Lost sales when fast-selling items run out.

Most stores ask the same question:
> *“Which products should I reorder, discount, monitor, or liquidate?”*

StockSense answers this question **before it becomes a problem**.

---

## 💡 The Solution

StockSense connects to historical sales and inventory data and outputs **four clear decisions per product**:

| Decision   | Meaning |
|-----------|--------|
| **NORMAL** | Product is healthy – no action needed |
| **TRENDING** | Fast-moving – increase reorder / capitalize on demand |
| **WATCHLIST** | Early warning – monitor closely or apply mild promotion |
| **CRITICAL** | High risk of dead stock – immediate action required |

The system is designed as a **Decision Support System**, not just a classifier.

---

## 🧠 How It Works (High-Level)

### 1️⃣ Feature Engineering (Behavioral)
Raw transactional data is transformed into behavioral signals such as:
- Recency of sales
- Inventory coverage (Weeks of Supply)
- Sales volatility (CV)
- Demand trend
- Category-relative performance
- Discount dependency
- Time sensitivity

These features describe **how a product behaves**, not just how much it sells.

---

### 2️⃣ Machine Learning Model
- **Model**: XGBoost (multiclass)
- **Classes learned by the model**:
  - Normal
  - Slow
  - Fast (Trending)
- **Dead stock** is intentionally handled **outside the model** using rule-based guardrails.

Why?
> Dead stock is a rare anomaly, not a regular behavioral class.

---

### 3️⃣ Decision Layer (Business Logic)
Model probabilities are converted into decisions using carefully tuned thresholds:
- Prevents false alarms
- Avoids “model paranoia”
- Prioritizes actionable risk

This separation ensures:
- Robust ML
- Transparent decisions
- Easy business interpretation

---

## 📊 Example Output

Each product receives:

```text
SKU: S003_P0012
Decision: WATCHLIST
Recommended Action: Monitor weekly + mild promotion
Probabilities:
- Fast: 0.32
- Slow: 0.58
- Dead: 0.05
