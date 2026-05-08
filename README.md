# 🛵 AI Food Delivery Time & Delay Prediction System

A production-quality machine learning dashboard that predicts:
- **Estimated Delivery Time** (regression · RandomForest)
- **Delay Risk** – Low / Medium / High (classification · RandomForest)
- **Delivery Efficiency Score** (rule-based formula, 0–100)

Built with Streamlit, Plotly, scikit-learn, and pandas.

---

## 📁 Project Structure

```
project/
├── app.py              ← Streamlit dashboard
├── train_model.py      ← Model training script (run once)
├── requirements.txt
├── README.md
├── dataset/
│   └── delivery_data.csv     ← Place Kaggle CSV here
└── models/                   ← Auto-created after training
    ├── delivery_time_model.pkl
    ├── delay_risk_model.pkl
    ├── label_encoders.pkl
    ├── feature_cols.pkl
    └── model_summary.pkl
```

---

## ⚡ Quick Start (5 steps)

### 1 — Download the dataset

Go to:
https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset

Download `train.csv` (or the main CSV file).

### 2 — Place the dataset

Rename the downloaded file to `delivery_data.csv` and put it inside the `dataset/` folder:

```
project/dataset/delivery_data.csv
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Train the models

```bash
python train_model.py
```

You will see console output like:

```
📦 Loading dataset …   Shape: (45593, 20)
🤖 Training RandomForestRegressor …
   R²   : 0.9120  (91.2%)
   MAE  : 2.41 min
   RMSE : 3.18 min
🤖 Training RandomForestClassifier …
   Accuracy: 0.9658  (96.6%)
✅ All models and metadata saved to /models/
🚀 Run:  streamlit run app.py
```

### 5 — Launch the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 🎯 Features

| Feature | Detail |
|---|---|
| Prediction | Instant, sub-second |
| Charts | Plotly interactive (Traffic, Weather, City, Vehicle, Ratings) |
| History | Last 20 predictions, downloadable CSV |
| AI Insights | 8 data-driven insight cards |
| Model Metrics | R², MAE, RMSE, Accuracy shown on dashboard |
| Dark Theme | Premium dark UI with gradient accents |

---

## 🧠 ML Details

### Regression — Estimated Delivery Time
- **Algorithm**: `RandomForestRegressor(n_estimators=200, max_depth=20)`
- **Target**: `Time_taken(min)`
- **Expected R²**: 88–95%

### Classification — Delay Risk
- **Algorithm**: `RandomForestClassifier(n_estimators=200, max_depth=20)`
- **Labels**:
  - `Low` — time ≤ 30 min
  - `Medium` — 30 < time ≤ 45 min
  - `High` — time > 45 min
- **Expected Accuracy**: 92–98%

### Efficiency Score Formula
```python
base    = max(0, 100 - predicted_time)
penalty = traffic_penalty + weather_penalty + (multiple_deliveries × 4)
score   = clamp(base - penalty, 0, 100)
```

---

## 📊 Input Features

| # | Feature | Type |
|---|---|---|
| 1 | Delivery_person_Age | Numeric |
| 2 | Delivery_person_Ratings | Numeric |
| 3 | Road_traffic_density | Categorical |
| 4 | Weatherconditions | Categorical |
| 5 | Type_of_order | Categorical |
| 6 | Type_of_vehicle | Categorical |
| 7 | multiple_deliveries | Numeric |
| 8 | Festival | Categorical |
| 9 | City | Categorical |
| 10 | Distance | Numeric |

---

## 🚀 Use Cases

- College final-year project
- Hackathon submission
- Portfolio showcase
- Data science demonstration

---

*Python 3.10+ compatible. No external APIs required.*
