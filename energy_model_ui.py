import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


# ------------------------------------------------------------------ page setup
st.set_page_config(page_title="Appliance Energy Predictor", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(120deg, #4f46e5 0%, #06b6d4 100%);
        padding: 1.6rem 2rem; border-radius: 16px; color: white; margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; color: white; }
    .hero p  { margin: .3rem 0 0; opacity: .9; }
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.2);
        padding: 14px 18px; border-radius: 14px;
    }
    </style>
    <div class="hero">
        <h1>⚡ Appliance Energy Predictor</h1>
        <p>Estimate household appliance energy use (Wh) from weather, lighting and time of day.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

FEATURES = ["Windspeed", "Visibility", "lights", "Hour", "Average_Temperature", "Average_Humidity"]


# ------------------------------------------------------------------ data + model
@st.cache_data
def load_data():
    df = pd.read_csv("energydata_complete.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Hour"] = df["Date"].dt.hour
    df["Average_Temperature"] = df[[f"T{i}" for i in range(1, 10)]].mean(axis=1)
    df["Average_Humidity"] = df[[f"RH_{i}" for i in range(1, 10)]].mean(axis=1)
    return df


@st.cache_resource
def train(model_name: str):
    df = load_data()
    x, y = df[FEATURES], df["Appliances"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    if model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        model = LinearRegression()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return model, r2_score(y_test, pred), mean_absolute_error(y_test, pred)


try:
    df = load_data()
except FileNotFoundError:
    st.error("Could not find `energydata_complete.csv`. Put it in the same folder as this app.")
    st.stop()

# ------------------------------------------------------------------ sidebar inputs
with st.sidebar:
    st.header("🎛️ Inputs")
    model_name = st.radio("Model", ["Random Forest", "Linear Regression"], horizontal=True)
    st.divider()

    def slider(label, col, step, help_=None):
        lo, hi, med = float(df[col].min()), float(df[col].max()), float(df[col].median())
        return st.slider(label, lo, hi, med, step=step, help=help_)

    windspeed = slider("💨 Windspeed (m/s)", "Windspeed", 0.1)
    visibility = slider("👁️ Visibility (km)", "Visibility", 0.5)
    lights = slider("💡 Lights energy (Wh)", "lights", 10.0)
    hour = st.slider("🕒 Hour of day", 0, 23, 12)
    temp = slider("🌡️ Avg. temperature (°C)", "Average_Temperature", 0.1, "Mean of T1–T9")
    humidity = slider("💧 Avg. humidity (%)", "Average_Humidity", 0.5, "Mean of RH_1–RH_9")

model, r2, mae = train(model_name)
inputs = pd.DataFrame(
    [[windspeed, visibility, lights, hour, temp, humidity]], columns=FEATURES
)
prediction = float(max(model.predict(inputs)[0], 0))
avg_use = float(df["Appliances"].mean())

# ------------------------------------------------------------------ KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted usage", f"{prediction:,.0f} Wh", f"{prediction - avg_use:+.0f} vs average")
c2.metric("Dataset average", f"{avg_use:,.0f} Wh")
c3.metric("Model R²", f"{r2:.3f}")
c4.metric("Mean abs. error", f"{mae:.1f} Wh")

# ------------------------------------------------------------------ tabs
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Prediction", "🕒 24h what-if", "📊 Feature impact", "🔎 Data explorer"])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        gauge_max = float(df["Appliances"].quantile(0.99))
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=prediction,
                number={"suffix": " Wh"},
                delta={"reference": avg_use, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#22c55e"}},
                gauge={
                    "axis": {"range": [0, gauge_max]},
                    "bar": {"color": "#4f46e5"},
                    "steps": [
                        {"range": [0, gauge_max * 0.33], "color": "#dcfce7"},
                        {"range": [gauge_max * 0.33, gauge_max * 0.66], "color": "#fef9c3"},
                        {"range": [gauge_max * 0.66, gauge_max], "color": "#fee2e2"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": avg_use},
                },
            )
        )
        fig.update_layout(height=340, margin=dict(t=30, b=10, l=30, r=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Black line = dataset average. Green / yellow / red = low / medium / high usage.")

    with right:
        pct = (df["Appliances"] < prediction).mean() * 100
        level = "Low 🟢" if pct < 33 else "Medium 🟡" if pct < 66 else "High 🔴"
        st.subheader(f"Usage level: {level}")
        st.write(f"This is higher than **{pct:.0f}%** of the readings in the dataset.")
        st.markdown("**Your inputs**")
        st.dataframe(inputs.T.rename(columns={0: "Value"}).round(2), use_container_width=True)

with tab2:
    sweep = pd.concat([inputs] * 24, ignore_index=True)
    sweep["Hour"] = range(24)
    sweep["Predicted"] = model.predict(sweep[FEATURES])
    actual = df.groupby("Hour")["Appliances"].mean().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep["Hour"], y=sweep["Predicted"], mode="lines+markers",
                             name="Predicted (your other inputs)", line=dict(color="#4f46e5", width=3)))
    fig.add_trace(go.Scatter(x=actual["Hour"], y=actual["Appliances"], mode="lines",
                             name="Historical average", line=dict(color="#94a3b8", dash="dash")))
    fig.add_trace(go.Scatter(x=[hour], y=[prediction], mode="markers", name="Selected hour",
                             marker=dict(size=16, color="#ef4444", symbol="star")))
    fig.update_layout(xaxis_title="Hour of day", yaxis_title="Appliances (Wh)", height=420,
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Holds every input fixed except the hour, so you can see when usage peaks.")

with tab3:
    if model_name == "Random Forest":
        imp = pd.Series(model.feature_importances_, index=FEATURES)
        title = "Random Forest feature importance"
    else:
        imp = pd.Series(np.abs(model.coef_) * df[FEATURES].std().values, index=FEATURES)
        imp = imp / imp.sum()
        title = "Linear model: standardized coefficient magnitude"
    imp = imp.sort_values()
    fig = px.bar(imp, orientation="h", title=title, labels={"value": "Importance", "index": ""},
                 color=imp.values, color_continuous_scale="Viridis")
    fig.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    feat = st.selectbox("Compare against Appliances usage", FEATURES, index=4)
    sample = df.sample(min(3000, len(df)), random_state=1)
    #fig = px.scatter(sample, x=feat, y="Appliances", opacity=0.35, trendline="lowess",
    #                 color_discrete_sequence=["#06b6d4"])
    fig.add_vline(x=float(inputs[feat].iloc[0]), line_dash="dot", line_color="#ef4444",
                  annotation_text="your input")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Show raw data"):
        st.dataframe(df[FEATURES + ["Appliances"]].head(200), use_container_width=True)