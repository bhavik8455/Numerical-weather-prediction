import streamlit as st
import pandas as pd
import numpy as np

from modules.preprocessing import load_and_preview, get_feature_options, preprocess
from modules.models import train_random_forest, predict_single
from modules.visualizations import (
    plot_actual_vs_predicted, plot_feature_importance,
    plot_temp_trend, plot_rain_vs_prcp
)

st.set_page_config(page_title="Seattle Numerical Weather Prediction", page_icon="🌧️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; background-color: #f5f5f0; color: #1a1a1a; }
.main { background-color: #f5f5f0; }

.hero-title { font-family: 'Space Mono', monospace; font-size: 2.2rem; font-weight: 700; color: #2563EB; letter-spacing: -1px; }
.hero-sub { font-size: 0.95rem; color: #888; margin-top: 6px; }
.step-header { font-family: 'Space Mono', monospace; font-size: 0.85rem; color: #E8724A; text-transform: uppercase; letter-spacing: 2px; border-left: 3px solid #E8724A; padding-left: 10px; margin: 2rem 0 1rem 0; }
.info-box { background: #ffffff; border: 1px solid #e0e0e0; border-radius: 10px; padding: 1rem 1.4rem; margin-bottom: 1rem; font-size: 0.88rem; color: #555; box-shadow: 0 1px 4px rgba(0,0,0,0.06); }
.prediction-box { background: linear-gradient(135deg, #eff6ff, #dbeafe); border: 1px solid #93c5fd; border-radius: 14px; padding: 2.5rem 2rem; text-align: center; margin-top: 1.5rem; }
.pred-value { font-family: 'Space Mono', monospace; font-size: 3.5rem; font-weight: 700; color: #2563EB; }
.pred-label { font-size: 0.85rem; color: #888; margin-top: 0.4rem; }
.stButton > button { background: linear-gradient(90deg, #2563EB, #1d4ed8); color: white; border: none; border-radius: 8px; padding: 0.6rem 1.5rem; font-family: 'Space Mono', monospace; font-size: 0.85rem; width: 100%; }
.stButton > button:hover { background: linear-gradient(90deg, #1d4ed8, #1e40af); }
div[data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e5e7eb; }
</style>
""", unsafe_allow_html=True)

# Session state
for key in ["df", "enriched_df", "X_train", "X_test", "y_train", "y_test",
            "scaler", "feature_cols", "target_col", "rf_model",
            "y_pred_rf", "metrics_rf", "summary"]:
    if key not in st.session_state:
        st.session_state[key] = None

# Sidebar
with st.sidebar:
    st.markdown("### 🌧️ Seattle Numerical Weather Prediction")
    st.markdown("---")
    st.markdown("**Steps**")
    st.markdown("1. 📂 Upload CSV\n2. ⚙️ Configure\n3. 🔄 Train\n4. 📊 Results\n5. 🔮 Predict")
    st.markdown("---")
    st.markdown("**Dataset Columns**")
    st.markdown("`DATE` `PRCP` `TMAX` `TMIN` `RAIN`")
    st.markdown("---")
    st.markdown("**Model**")
    st.markdown("🌲 Random Forest Regressor")

# Header
st.markdown('<div class="hero-title">🌧️ Weather Prediction Using Numerical Weather Prediction Models</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Data Science Case Study &nbsp;·&nbsp; Seattle Weather 1951–2017 &nbsp;·&nbsp; Random Forest Forecasting</div>', unsafe_allow_html=True)
st.markdown("---")

# ── STEP 1: Upload ───────────────────────────────────────────────────────────
st.markdown('<div class="step-header">Step 01 — Upload Dataset</div>', unsafe_allow_html=True)
# st.markdown('<div class="info-box">📥 Upload <b>seattleWeather_1951-2017.csv</b><br>Columns: DATE, PRCP, TMAX, TMIN, RAIN</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = load_and_preview(uploaded_file)
    st.session_state["df"] = df

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Date Range", "1951 → 2017")
    c4.metric("Missing Values", int(df.isnull().sum().sum()))

    st.dataframe(df.head(8), use_container_width=True)

# ── STEP 2: Configure ────────────────────────────────────────────────────────
if st.session_state["df"] is not None:
    df = st.session_state["df"]
    numeric_cols, enriched_df = get_feature_options(df)

    st.markdown("---")
    st.markdown('<div class="step-header">Step 02 — Feature Engineering & Configuration</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    🔧 <b>Auto-derived features:</b><br>
    &nbsp;&nbsp;• <b>MONTH</b>, <b>DAY_OF_YEAR</b>, <b>YEAR</b>, <b>SEASON</b> — from DATE<br>
    &nbsp;&nbsp;• <b>TEMP_RANGE</b> — TMAX minus TMIN<br>
    &nbsp;&nbsp;• <b>RAIN_ENCODED</b> — True/False → 1/0
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        default_features = [c for c in ["PRCP", "TMIN", "RAIN_ENCODED", "MONTH", "SEASON", "TEMP_RANGE"]
                            if c in numeric_cols]
        feature_cols = st.multiselect("Feature Columns", options=numeric_cols, default=default_features)
    with col2:
        remaining = [c for c in numeric_cols if c not in feature_cols]
        target_col = st.selectbox(
            "Target Column",
            options=remaining if remaining else numeric_cols,
            index=remaining.index("TMAX") if "TMAX" in remaining else 0
        )

    test_size = st.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)

    if st.button("⚙️  Preprocess & Train Model"):
        if len(feature_cols) < 1:
            st.error("Select at least one feature.")
        else:
            with st.spinner("Training Random Forest..."):
                X_train, X_test, y_train, y_test, scaler, summary, enriched = preprocess(
                    df, target_col, feature_cols, test_size
                )
                rf_model, y_pred_rf, metrics_rf = train_random_forest(X_train, X_test, y_train, y_test)

                st.session_state.update({
                    "X_train": X_train, "X_test": X_test,
                    "y_train": y_train, "y_test": y_test,
                    "scaler": scaler, "summary": summary,
                    "feature_cols": feature_cols, "target_col": target_col,
                    "rf_model": rf_model,
                    "y_pred_rf": y_pred_rf,
                    "metrics_rf": metrics_rf,
                    "enriched_df": enriched,
                })
            st.success("✅ Random Forest trained!")

# ── STEP 3: Preprocessing Summary ───────────────────────────────────────────
if st.session_state["summary"] is not None:
    summary = st.session_state["summary"]
    st.markdown("---")
    st.markdown('<div class="step-header">Step 03 — Preprocessing Summary</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", f"{summary['total_rows']:,}")
    c2.metric("Rows Dropped", summary["dropped_rows"])
    c3.metric("Training Samples", f"{summary['train_size']:,}")
    c4.metric("Test Samples", f"{summary['test_size']:,}")
    st.caption(f"🎯 Predicting: **{summary['target']}** | Features: {', '.join(summary['features'])}")

# ── STEP 4: Metrics + Visualizations ────────────────────────────────────────
if st.session_state["metrics_rf"] is not None:
    metrics_rf = st.session_state["metrics_rf"]

    st.markdown("---")
    st.markdown('<div class="step-header">Step 04 — Model Performance</div>', unsafe_allow_html=True)

    st.markdown("#### 🌲 Random Forest")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", metrics_rf["MAE"])
    m2.metric("RMSE", metrics_rf["RMSE"])
    m3.metric("R²", metrics_rf["R²"])

    st.markdown("---")
    st.markdown('<div class="step-header">Step 05 — Visualizations</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "📈 Actual vs Predicted",
        "🌲 Feature Importance",
        "🌡️ Temperature Trend"
    ])

    with tab1:
        fig = plot_actual_vs_predicted(
            st.session_state["y_test"],
            st.session_state["y_pred_rf"],
            st.session_state["target_col"]
        )
        st.pyplot(fig, use_container_width=True)
        st.caption("Points closer to the dashed line = more accurate predictions.")

    with tab2:
        fig = plot_feature_importance(st.session_state["rf_model"], st.session_state["feature_cols"])
        st.pyplot(fig, use_container_width=True)
        st.caption("Highlighted bar = most influential feature.")

    with tab3:
        fig = plot_temp_trend(st.session_state["enriched_df"])
        if fig:
            st.pyplot(fig, use_container_width=True)
            st.caption("70 years of monthly avg temperatures — clear seasonal pattern.")


# ── STEP 5: Live Prediction ──────────────────────────────────────────────────
if st.session_state["rf_model"] is not None:
    st.markdown("---")
    st.markdown('<div class="step-header">Step 05 — Live Prediction</div>', unsafe_allow_html=True)

    feature_cols = st.session_state["feature_cols"]
    enriched_df = st.session_state["enriched_df"]

    labels = {
        "PRCP": "Precipitation (inches)",
        "TMIN": "Min Temp (°F)",
        "TMAX": "Max Temp (°F)",
        "RAIN_ENCODED": "Raining? (1=Yes, 0=No)",
        "MONTH": "Month (1–12)",
        "DAY_OF_YEAR": "Day of Year (1–365)",
        "YEAR": "Year",
        "SEASON": "Season (0=Win 1=Spr 2=Sum 3=Aut)",
        "TEMP_RANGE": "Temp Range (°F)",
    }

    input_dict = {}
    cols = st.columns(min(len(feature_cols), 3))
    for i, feat in enumerate(feature_cols):
        col_data = enriched_df[feat].dropna()
        with cols[i % len(cols)]:
            input_dict[feat] = st.number_input(
                labels.get(feat, feat),
                min_value=float(col_data.min()),
                max_value=float(col_data.max()),
                value=round(float(col_data.mean()), 2),
                step=round((float(col_data.max()) - float(col_data.min())) / 100, 3),
                key=f"input_{feat}"
            )

    if st.button("🔮  Predict"):
        result = predict_single(
            st.session_state["rf_model"],
            st.session_state["scaler"],
            feature_cols, input_dict
        )
        target = st.session_state["target_col"]
        st.markdown(f"""
        <div class="prediction-box">
            <div class="pred-label">Predicted {target} · Random Forest</div>
            <div class="pred-value">{result} °F</div>
            <div class="pred-label" style="margin-top:0.6rem">Based on your input conditions</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")
st.caption("NWP Weather Prediction · Seattle 1951–2017 · Random Forest · Streamlit")