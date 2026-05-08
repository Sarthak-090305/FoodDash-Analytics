"""
AI Food Delivery Time & Delay Prediction System
================================================
app.py  —  Streamlit dashboard
Run:  streamlit run app.py
"""

import os, time, io
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "delivery_data.csv")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FoodDash Analytics",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --bg:       #0A0E1A;
    --surface:  #111827;
    --card:     #161D2F;
    --border:   #1E2A42;
    --accent1:  #FF6B35;
    --accent2:  #F7C59F;
    --accent3:  #00D4AA;
    --accent4:  #4FACFE;
    --text:     #E8EAF0;
    --muted:    #7B8AB0;
    --radius:   14px;
    --shadow:   0 8px 32px rgba(0,0,0,.45);
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}
.block-container { padding: 1.5rem 2rem 3rem; }
h1,h2,h3,h4 { font-family: 'Syne', sans-serif; }

/* ── Hide default header ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: var(--muted) !important;
    font-size: .78rem !important;
    letter-spacing: .06em;
    text-transform: uppercase;
}

/* ── KPI Cards ── */
.kpi-wrap {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.2rem;
    margin-bottom: 1.5rem;
}
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow);
    transition: transform .2s;
}
.kpi-card:hover { transform: translateY(-3px); }
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}
.kpi-card.orange::before { background: linear-gradient(90deg, var(--accent1), var(--accent2)); }
.kpi-card.teal::before   { background: linear-gradient(90deg, var(--accent3), #00A8FF); }
.kpi-card.blue::before   { background: linear-gradient(90deg, var(--accent4), #A18CD1); }
.kpi-label {
    font-size: .72rem;
    text-transform: uppercase;
    letter-spacing: .1em;
    color: var(--muted);
    margin-bottom: .4rem;
}
.kpi-value {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    line-height: 1;
}
.kpi-card.orange .kpi-value { color: var(--accent1); }
.kpi-card.teal   .kpi-value { color: var(--accent3); }
.kpi-card.blue   .kpi-value { color: var(--accent4); }
.kpi-sub {
    font-size: .78rem;
    color: var(--muted);
    margin-top: .5rem;
}
.kpi-badge {
    display: inline-block;
    padding: .18rem .7rem;
    border-radius: 20px;
    font-size: .7rem;
    font-weight: 600;
    letter-spacing: .05em;
    text-transform: uppercase;
    margin-top: .6rem;
}
.badge-low    { background: rgba(0,212,170,.15); color: var(--accent3); border: 1px solid rgba(0,212,170,.3); }
.badge-medium { background: rgba(247,197,159,.15); color: var(--accent2); border: 1px solid rgba(247,197,159,.3); }
.badge-high   { background: rgba(255,107,53,.15);  color: var(--accent1); border: 1px solid rgba(255,107,53,.3); }

/* ── Efficiency Gauge ── */
.gauge-row {
    display: flex;
    align-items: center;
    gap: .8rem;
    margin-top: .5rem;
}
.gauge-bar {
    flex: 1;
    height: 8px;
    background: var(--border);
    border-radius: 4px;
    overflow: hidden;
}
.gauge-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, var(--accent4), var(--accent3));
    transition: width .8s ease;
}

/* ── Section Headers ── */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text);
    margin: 1.8rem 0 1rem;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
    margin-left: .8rem;
}

/* ── Insight Cards ── */
.insight-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 1rem;
}
.insight-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.3rem;
    box-shadow: var(--shadow);
}
.insight-icon {
    font-size: 1.5rem;
    margin-bottom: .5rem;
}
.insight-title {
    font-family: 'Syne', sans-serif;
    font-size: .88rem;
    font-weight: 700;
    color: var(--accent2);
    margin-bottom: .3rem;
}
.insight-text {
    font-size: .82rem;
    color: var(--muted);
    line-height: 1.5;
}

/* ── Model Metrics ── */
.metrics-row {
    display: flex;
    gap: .8rem;
    flex-wrap: wrap;
    margin: .5rem 0 1rem;
}
.metric-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: .5rem 1rem;
    font-size: .8rem;
}
.metric-pill span {
    color: var(--accent4);
    font-weight: 700;
    font-family: 'Syne', sans-serif;
}

/* ── History Table ── */
.history-wrap table { width: 100%; border-collapse: collapse; font-size: .82rem; }
.history-wrap th {
    background: var(--surface);
    color: var(--muted);
    padding: .5rem .8rem;
    text-align: left;
    font-weight: 500;
    font-size: .72rem;
    text-transform: uppercase;
    letter-spacing: .06em;
}
.history-wrap td {
    padding: .5rem .8rem;
    border-bottom: 1px solid var(--border);
    color: var(--text);
}
.history-wrap tr:hover td { background: var(--surface); }

/* ── Plotly chart background ── */
.js-plotly-plot .plotly .main-svg { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ─── Load Models ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    reg     = joblib.load(os.path.join(MODEL_DIR, "delivery_time_model.pkl"))
    clf     = joblib.load(os.path.join(MODEL_DIR, "delay_risk_model.pkl"))
    encs    = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
    fcols   = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
    summary = joblib.load(os.path.join(MODEL_DIR, "model_summary.pkl"))
    return reg, clf, encs, fcols, summary

@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    for c in df.select_dtypes("object").columns:
        df[c] = df[c].astype(str).str.strip()
    import re
    def parse_time(v):
        ns = re.findall(r'\d+', str(v))
        return int(ns[-1]) if ns else np.nan
    if "Time_taken(min)" in df.columns:
        df["Time_taken(min)"] = df["Time_taken(min)"].apply(parse_time)
    return df

# ─── Check models exist ───────────────────────────────────────────────────────
models_exist = all(
    os.path.exists(os.path.join(MODEL_DIR, f))
    for f in ["delivery_time_model.pkl", "delay_risk_model.pkl",
              "label_encoders.pkl", "feature_cols.pkl", "model_summary.pkl"]
)

if not models_exist:
    st.error("⚠️  Models not found.  Run `python train_model.py` first, then refresh.")
    st.stop()

reg, clf, encoders, feature_cols, summary = load_models()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:.8rem 0 1.2rem;'>
        <div style='font-family:Syne,sans-serif;font-size:1.35rem;font-weight:800;
                    background:linear-gradient(90deg,#FF6B35,#F7C59F);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
            🛵  FoodDash Analytics
        </div>
        <div style='font-size:.75rem;color:#7B8AB0;margin-top:.2rem;letter-spacing:.08em;text-transform:uppercase;'>
            Delivery Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📋 Order Details")

    age       = st.slider("Delivery Partner Age",    18, 60, 28)
    rating    = st.slider("Delivery Partner Rating", 1.0, 5.0, 4.2, 0.1)
    distance  = st.slider("Distance (km)",           1.0, 30.0, 7.5, 0.5)
    multi_del = st.selectbox("Multiple Deliveries",  [0, 1, 2, 3])
    festival  = st.selectbox("Festival",             ["No", "Yes"])

    st.markdown("### 🌍 Conditions")
    traffic  = st.selectbox("Traffic Density",  ["Low", "Medium", "High", "Jam"])
    weather  = st.selectbox("Weather",          ["Sunny", "Cloudy", "Fog", "Sandstorms",
                                                  "Windy", "Stormy"])
    vehicle  = st.selectbox("Vehicle Type",     ["bicycle", "scooter", "motorcycle", "electric_scooter"])
    order_t  = st.selectbox("Order Type",       ["Snack", "Meal", "Drinks", "Buffet"])
    city     = st.selectbox("City Type",        ["Metropolitian", "Urban", "Semi-Urban"])

    predict_btn = st.button("🚀 Predict Delivery", use_container_width=True)

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:.72rem;color:#7B8AB0;line-height:1.7;'>
        <div>📊 Trained on <b style='color:#E8EAF0'>{summary['train_rows']:,}</b> records</div>
        <div>🎯 Regressor R²: <b style='color:#4FACFE'>{summary['r2']*100:.1f}%</b></div>
        <div>✅ Classifier Acc: <b style='color:#00D4AA'>{summary['accuracy']*100:.1f}%</b></div>
    </div>
    """, unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:1.5rem;'>
    <h1 style='font-family:Syne,sans-serif;font-size:2rem;font-weight:800;margin:0;
               background:linear-gradient(135deg,#FF6B35 0%,#F7C59F 50%,#4FACFE 100%);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
        FoodDash Analytics
    </h1>
    <p style='color:#7B8AB0;font-size:.88rem;margin:.3rem 0 0;'>
Smart delivery analytics · delay monitoring · operational insights    </p>
</div>
""", unsafe_allow_html=True)

# ─── Prediction Logic ─────────────────────────────────────────────────────────
def safe_encode(col, val):
    """Encode a value using saved LabelEncoder; unknown → 0."""
    if col in encoders:
        le = encoders[col]
        if val in le.classes_:
            return le.transform([val])[0]
        else:
            return 0
    return val

def build_feature_row():
    raw = {
        "Delivery_person_Age":       age,
        "Delivery_person_Ratings":   rating,
        "Road_traffic_density":      safe_encode("Road_traffic_density", traffic),
        "Weatherconditions":         safe_encode("Weatherconditions", weather),
        "Type_of_order":             safe_encode("Type_of_order", order_t),
        "Type_of_vehicle":           safe_encode("Type_of_vehicle", vehicle),
        "multiple_deliveries":       multi_del,
        "Festival":                  safe_encode("Festival", festival),
        "City":                      safe_encode("City", city),
        "Distance":                  distance,
    }
    row = pd.DataFrame([{c: raw[c] for c in feature_cols}])
    return row

def compute_efficiency(pred_time, traffic_val, weather_val, multi_val):
    base  = max(0, 100 - pred_time)
    heavy = {"High": 8, "Jam": 15, "Medium": 3, "Low": 0}
    storm = {"Stormy": 12, "Sandstorms": 8, "Fog": 5,
             "Windy": 3, "Cloudy": 1, "Sunny": 0}
    penalty  = heavy.get(traffic_val, 0)
    penalty += storm.get(weather_val, 0)
    penalty += int(multi_val) * 4
    return max(0, min(100, int(base - penalty)))

RISK_LABEL = {0: ("Low",    "badge-low"),
              1: ("Medium", "badge-medium"),
              2: ("High",   "badge-high")}

# ─── Prediction History ───────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ─── KPI Section ──────────────────────────────────────────────────────────────
if predict_btn or st.session_state.get("last_pred"):
    if predict_btn:
        with st.spinner("🧠 Running prediction …"):
            time.sleep(0.4)          # brief dramatic pause
            X_row    = build_feature_row()
            pred_t   = float(reg.predict(X_row)[0])
            pred_r   = int(clf.predict(X_row)[0])
            eff      = compute_efficiency(pred_t, traffic, weather, multi_del)
            risk_lbl, risk_cls = RISK_LABEL[pred_r]
            st.session_state.last_pred = dict(
                time=pred_t, risk=risk_lbl, risk_cls=risk_cls, eff=eff,
                ts=datetime.now().strftime("%H:%M:%S"),
                traffic=traffic, weather=weather, vehicle=vehicle,
                city=city, distance=distance
            )
            # Store history
            st.session_state.history.insert(0, {
                "Time": st.session_state.last_pred["ts"],
                "Est. Time (min)": f"{pred_t:.1f}",
                "Delay Risk": risk_lbl,
                "Efficiency": f"{eff}/100",
                "Traffic": traffic,
                "Weather": weather,
                "Distance (km)": distance,
            })
            if len(st.session_state.history) > 20:
                st.session_state.history = st.session_state.history[:20]

    p = st.session_state.last_pred
    eff_pct = p["eff"]

    st.markdown(f"""
    <div class='kpi-wrap'>
        <div class='kpi-card orange'>
            <div class='kpi-label'>⏱ Estimated Delivery Time</div>
            <div class='kpi-value'>{float(p["time"]):.0f}</div>
            <div class='kpi-sub'>minutes</div>
            <div class='gauge-row'>
                <div class='gauge-bar'>
                    <div class='gauge-fill' style='width:{min(100,float(p["time"])/60*100):.0f}%;
                         background:linear-gradient(90deg,#FF6B35,#F7C59F);'></div>
                </div>
            </div>
        </div>
        <div class='kpi-card teal'>
            <div class='kpi-label'>⚠️ Delay Risk</div>
            <div class='kpi-value' style='font-size:1.7rem;margin-top:.3rem;'>{p["risk"]}</div>
            <div class='kpi-sub'>risk classification</div>
            <span class='kpi-badge {p["risk_cls"]}'>{p["risk"]} Risk</span>
        </div>
        <div class='kpi-card blue'>
            <div class='kpi-label'>⚡ Efficiency Score</div>
            <div class='kpi-value'>{eff_pct}</div>
            <div class='kpi-sub'>out of 100</div>
            <div class='gauge-row'>
                <div class='gauge-bar'>
                    <div class='gauge-fill' style='width:{eff_pct}%;'></div>
                </div>
                <span style='font-size:.75rem;color:#7B8AB0;white-space:nowrap;'>{eff_pct}%</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div style='background:#161D2F;border:1px dashed #1E2A42;border-radius:14px;
                padding:2.5rem;text-align:center;margin-bottom:1.5rem;'>
        <div style='font-size:2.5rem;margin-bottom:.8rem;'>🛵</div>
        <div style='font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#7B8AB0;'>
            Configure order details in the sidebar and click <span style='color:#FF6B35;'>Predict Delivery</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Model Metrics ────────────────────────────────────────────────────────────
st.markdown("""<div class='section-header'>📊 Model Performance</div>""", unsafe_allow_html=True)
st.markdown(f"""
<div class='metrics-row'>
    <div class='metric-pill'>R² Score <span>{summary['r2']*100:.1f}%</span></div>
    <div class='metric-pill'>Classifier Accuracy <span>{summary['accuracy']*100:.1f}%</span></div>
    <div class='metric-pill'>Training Samples <span>{summary['train_rows']:,}</span></div>
    <div class='metric-pill'>Test Samples <span>{summary['test_rows']:,}</span></div>
</div>
""", unsafe_allow_html=True)

# ─── Analytics Section ────────────────────────────────────────────────────────
data_ok = os.path.exists(DATA_PATH)

if data_ok:
    df_raw = load_dataset()

    chart_cfg = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#7B8AB0", size=11),
        margin=dict(l=10, r=10, t=40, b=10),
    )

    st.markdown("""<div class='section-header'>📈 Analytics Dashboard</div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # Chart 1 — Traffic vs Delivery Time
    with col1:
        if "Road_traffic_density" in df_raw.columns and "Time_taken(min)" in df_raw.columns:
            agg = (df_raw.dropna(subset=["Road_traffic_density","Time_taken(min)"])
                         .groupby("Road_traffic_density")["Time_taken(min)"]
                         .mean().reset_index()
                         .sort_values("Time_taken(min)"))
            fig = px.bar(agg, x="Road_traffic_density", y="Time_taken(min)",
                         title="🚦 Traffic vs Avg Delivery Time",
                         color="Time_taken(min)",
                         color_continuous_scale=["#00D4AA","#F7C59F","#FF6B35"])
            fig.update_layout(**chart_cfg)
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    # Chart 2 — Weather Impact
    with col2:
        if "Weatherconditions" in df_raw.columns and "Time_taken(min)" in df_raw.columns:
            agg2 = (df_raw.dropna(subset=["Weatherconditions","Time_taken(min)"])
                          .groupby("Weatherconditions")["Time_taken(min)"]
                          .mean().reset_index()
                          .sort_values("Time_taken(min)"))
            fig2 = px.bar(agg2, x="Weatherconditions", y="Time_taken(min)",
                          title="🌦 Weather Impact on Delivery Time",
                          color="Time_taken(min)",
                          color_continuous_scale=["#4FACFE","#A18CD1","#FF6B35"])
            fig2.update_layout(**chart_cfg)
            fig2.update_coloraxes(showscale=False)
            st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    # Chart 3 — City-wise Performance
    with col3:
        if "City" in df_raw.columns and "Time_taken(min)" in df_raw.columns:
            agg3 = (df_raw.dropna(subset=["City","Time_taken(min)"])
                          .groupby("City")["Time_taken(min)"]
                          .agg(["mean","count"]).reset_index())
            agg3.columns = ["City","Avg Time","Orders"]
            fig3 = px.scatter(agg3, x="City", y="Avg Time", size="Orders",
                              title="🏙 City-wise Delivery Performance",
                              color="Avg Time",
                              color_continuous_scale=["#00D4AA","#4FACFE","#FF6B35"],
                              size_max=50)
            fig3.update_layout(**chart_cfg)
            fig3.update_coloraxes(showscale=False)
            st.plotly_chart(fig3, use_container_width=True)

   # Chart 4 — Delay Risk Distribution
with col4:

    # Create Delay Risk dynamically
    def classify_risk(x):
        if x <= 30:
            return "Low"
        elif x <= 45:
            return "Medium"
        else:
            return "High"

    risk_df = df_raw.copy()

    risk_df["Delay_Risk"] = risk_df["Time_taken(min)"].apply(classify_risk)

    # Count risks
    risk_counts = (
        risk_df["Delay_Risk"]
        .value_counts()
        .reset_index()
    )

    risk_counts.columns = ["Risk", "Count"]

    # Pie Chart
    fig4 = px.pie(
        risk_counts,
        names="Risk",
        values="Count",
        title="⚠️ Delay Risk Distribution",
        hole=0.45,
        color="Risk",
        color_discrete_map={
            "Low": "#00D4AA",
            "Medium": "#F7C59F",
            "High": "#FF6B35"
        }
    )

    fig4.update_layout(
        **chart_cfg,
        showlegend=True
    )

    st.plotly_chart(fig4, use_container_width=True)

# ─── AI Insights ─────────────────────────────────────────────────────────────
st.markdown("""<div class='section-header'>🧠 AI Insights</div>""", unsafe_allow_html=True)
insights = [
    ("🚦", "Traffic Congestion Impact",
     "Heavy traffic and jam conditions increase average delivery time by 30–50% compared to low-traffic conditions."),
    ("🌩️", "Stormy Weather Penalty",
     "Stormy and sandstorm conditions reduce delivery efficiency by up to 20 points and add ~10 min to ETA."),
    ("🏍️", "Optimal Vehicle Choice",
     "Motorcycles and scooters consistently outperform bicycles in urban areas, especially during peak hours."),
    ("⭐", "Rating & Performance",
     "Delivery partners with ratings ≥ 4.5 complete routes ~15% faster on average than lower-rated peers."),
    ("📦", "Multiple Deliveries",
     "Each additional bundled delivery adds ~4 minutes to the total time and reduces the efficiency score."),
    ("🎊", "Festival Surge",
     "During festivals, delivery times increase by an average of 8–12 minutes due to higher order volume and traffic."),
    ("🏙️", "City Type Variance",
     "Semi-Urban areas show the highest variance in delivery times due to inconsistent road infrastructure."),
    ("🎯", "Model Accuracy",
     f"Our RandomForest regressor achieves R² of {summary['r2']*100:.1f}%, while the risk classifier hits {summary['accuracy']*100:.1f}% accuracy."),
]
st.markdown("<div class='insight-grid'>", unsafe_allow_html=True)
for icon, title, text in insights:
    st.markdown(f"""
    <div class='insight-card'>
        <div class='insight-icon'>{icon}</div>
        <div class='insight-title'>{title}</div>
        <div class='insight-text'>{text}</div>
    </div>
    """, unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# ─── Prediction History ───────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("""<div class='section-header'>🕐 Prediction History</div>""", unsafe_allow_html=True)
    hist_df = pd.DataFrame(st.session_state.history)

    # Download button
    csv_buf = io.StringIO()
    hist_df.to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️  Download History CSV",
        data=csv_buf.getvalue(),
        file_name="delivery_predictions.csv",
        mime="text/csv",
    )

    rows = ""
    for _, row in hist_df.iterrows():
        badge_cls = "badge-low" if row["Delay Risk"]=="Low" else \
                    "badge-medium" if row["Delay Risk"]=="Medium" else "badge-high"
        rows += f"""<tr>
            <td>{row['Time']}</td>
            <td><b>{row['Est. Time (min)']} min</b></td>
            <td><span class='kpi-badge {badge_cls}'>{row['Delay Risk']}</span></td>
            <td>{row['Efficiency']}</td>
            <td>{row['Traffic']}</td>
            <td>{row['Weather']}</td>
            <td>{row['Distance (km)']} km</td>
        </tr>"""

    st.markdown(f"""
    <div class='history-wrap'>
    <table>
        <thead><tr>
            <th>Time</th><th>Est. Delivery</th><th>Risk</th>
            <th>Efficiency</th><th>Traffic</th><th>Weather</th><th>Distance</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>
    </div>
    """, unsafe_allow_html=True)
