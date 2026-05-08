"""
AI Food Delivery Time & Delay Prediction System
================================================
train_model.py - Model training script
Run this ONCE before launching the Streamlit app.
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "dataset", "delivery_data.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
print("📦 Loading dataset …")
df = pd.read_csv(DATA_PATH)
print(f"   Shape: {df.shape}")

# ─── 2. Clean Column Names ────────────────────────────────────────────────────
df.columns = df.columns.str.strip()

# ─── 3. Strip Whitespace from String Columns ─────────────────────────────────
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()

# ─── 4. Parse Target: Time_taken(min) ─────────────────────────────────────────
# Raw values look like "(min) 30" — extract the integer part
def parse_time(val):
    val = str(val).strip()
    nums = re.findall(r'\d+', val)
    return int(nums[-1]) if nums else np.nan

df["Time_taken(min)"] = df["Time_taken(min)"].apply(parse_time)

# ─── 5. Compute Distance from Lat/Lon (if present) ───────────────────────────
lat_cols = {"Restaurant_latitude", "Restaurant_longitude",
            "Delivery_location_latitude", "Delivery_location_longitude"}
if lat_cols.issubset(df.columns):
    from math import radians, cos, sin, asin, sqrt
    def haversine(row):
        try:
            lat1, lon1 = radians(float(row["Restaurant_latitude"])),  radians(float(row["Restaurant_longitude"]))
            lat2, lon2 = radians(float(row["Delivery_location_latitude"])), radians(float(row["Delivery_location_longitude"]))
            dlat, dlon = lat2 - lat1, lon2 - lon1
            a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
            return 6371 * 2 * asin(sqrt(a))
        except Exception:
            return np.nan
    df["Distance"] = df.apply(haversine, axis=1)
    print("   ✅ Distance computed from lat/lon")
elif "Distance" not in df.columns:
    df["Distance"] = np.random.uniform(1, 20, len(df))
    print("   ⚠️  No distance data found — using synthetic distances")

# ─── 6. Feature Selection ─────────────────────────────────────────────────────
FEATURES = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Road_traffic_density",
    "Weatherconditions",
    "Type_of_order",
    "Type_of_vehicle",
    "multiple_deliveries",
    "Festival",
    "City",
    "Distance",
]

TARGET = "Time_taken(min)"

# Keep only what we need
keep_cols = FEATURES + [TARGET]
available = [c for c in keep_cols if c in df.columns]
df = df[available].copy()

# ─── 7. Drop Rows With Missing Targets ───────────────────────────────────────
df.dropna(subset=[TARGET], inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# ─── 8. Numeric Coercion ─────────────────────────────────────────────────────
for col in ["Delivery_person_Age", "Delivery_person_Ratings",
            "multiple_deliveries", "Distance"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill numeric NaNs with median
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical NaNs with mode
cat_cols = df.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# ─── 9. Label Encode Categoricals ────────────────────────────────────────────
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
print("   ✅ Label encoders saved")

# ─── 10. Delay Risk Label ─────────────────────────────────────────────────────
def delay_label(t):
    if t <= 30:   return 0   # Low
    elif t <= 45: return 1   # Medium
    else:         return 2   # High

df["Delay_Risk"] = df[TARGET].apply(delay_label)

# ─── 11. Build Feature Matrix ─────────────────────────────────────────────────
feature_cols = [f for f in FEATURES if f in df.columns]
X = df[feature_cols]
y_reg = df[TARGET]
y_clf = df["Delay_Risk"]

# Save feature column order for app.py
joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))

# ─── 12. Train / Test Split ───────────────────────────────────────────────────
X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)

# ─── 13. Train Regression Model ──────────────────────────────────────────────
print("\n🤖 Training RandomForestRegressor …")
reg = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)
reg.fit(X_train, yr_train)
yr_pred = reg.predict(X_test)

r2   = r2_score(yr_test, yr_pred)
mae  = mean_absolute_error(yr_test, yr_pred)
rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))

print(f"   R²   : {r2:.4f}  ({r2*100:.1f}%)")
print(f"   MAE  : {mae:.2f} min")
print(f"   RMSE : {rmse:.2f} min")

joblib.dump(reg, os.path.join(MODEL_DIR, "delivery_time_model.pkl"))
print("   ✅ Regressor saved")

# ─── 14. Train Classifier ────────────────────────────────────────────────────
print("\n🤖 Training RandomForestClassifier …")
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)
clf.fit(X_train, yc_train)
yc_pred = clf.predict(X_test)
acc = accuracy_score(yc_test, yc_pred)

print(f"   Accuracy: {acc:.4f}  ({acc*100:.1f}%)")

joblib.dump(clf, os.path.join(MODEL_DIR, "delay_risk_model.pkl"))
print("   ✅ Classifier saved")

# ─── 15. Save Summary ─────────────────────────────────────────────────────────
summary = {
    "r2": round(r2, 4),
    "mae": round(mae, 2),
    "rmse": round(rmse, 2),
    "accuracy": round(acc, 4),
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "feature_cols": feature_cols,
    "encoders": {col: list(le.classes_) for col, le in encoders.items()},
}
joblib.dump(summary, os.path.join(MODEL_DIR, "model_summary.pkl"))
print("\n✅ All models and metadata saved to /models/")
print("🚀 Run:  streamlit run app.py")
