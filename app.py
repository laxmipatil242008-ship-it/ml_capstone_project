"""GridLumen AI — city-scale distribution operations cockpit."""
from pathlib import Path
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

# --- Page Configuration ---
st.set_page_config(
    page_title="GridLumen AI | ML-Energy", 
    page_icon="⚡", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- Custom CSS Styling ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
    --ink:#eaf0fa; --muted:#9aabc2; --navy:#071424; --panel:#0d2035; 
    --line:#26405b; --cyan:#3ee6c5; --amber:#ffba54; --red:#ff6374;
}
.stApp {
    background: radial-gradient(circle at 75% -10%, #173c58 0, transparent 31%), #071424;
    color: var(--ink);
    font-family: Manrope, sans-serif;
}
[data-testid="stSidebar"] {
    background: #091a2d;
    border-right: 1px solid #1e3851;
}
[data-testid="stSidebar"] * { color: #dce8f8; }
.block-container { padding-top: 2rem; max-width: 1440px; }
.hero {
    padding: 1.25rem 1.5rem;
    border: 1px solid #2a526d;
    border-radius: 18px;
    background: linear-gradient(110deg, rgba(19,62,84,.92), rgba(12,31,53,.88));
    margin-bottom: 1rem;
}
.eyebrow {
    color: #3ee6c5;
    letter-spacing: .15em;
    font-family: 'DM Mono', monospace;
    font-size: .72rem;
    font-weight: 500;
}
.hero h1 { font-size: 2.25rem; letter-spacing: -.06em; margin: .3rem 0; color: #fff; }
.hero p { color: #bfd0e2; margin: 0; }
div[data-testid="stMetric"] {
    background: #0d2035;
    border: 1px solid #24445d;
    border-radius: 14px;
    padding: 1rem;
}
div[data-testid="stMetric"] label { color: #9aabc2; font-size: .75rem; }
div[data-testid="stMetricValue"] { color: #f5f9ff; }
.section-title { margin: 1.6rem 0 .55rem; color: #fff; font-size: 1.15rem; font-weight: 700; }
.insight {
    background: linear-gradient(90deg, rgba(62,230,197,.13), rgba(62,230,197,.03));
    border-left: 3px solid #3ee6c5;
    padding: .9rem 1rem;
    border-radius: 0 10px 10px 0;
    color: #cfe1ee;
}
.footer {
    border-top: 1px solid #24445d;
    margin-top: 2rem;
    padding: 1.2rem 0 2rem;
    color: #91a8bf;
    font-size: .82rem;
}
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #0d2035;
    border: 1px solid #24445d;
    border-radius: 9px;
    padding: 8px 16px;
}
.stTabs [aria-selected="true"] { background: #17445a !important; border-color: #3ee6c5 !important; }
</style>
""", unsafe_allow_html=True)

# --- Data Tables ---
AREAS = pd.DataFrame([
    ["Central Business District", 238000, 142, 151, 95.2, "Elevated", "PST-01"],
    ["North Residential", 196000, 101, 108, 84.1, "Guarded", "PST-02"],
    ["East Industrial Corridor", 143000, 126, 138, 91.8, "Elevated", "PST-03"],
    ["South Metro & University", 177000, 88, 94, 78.5, "Stable", "PST-04"],
    ["West Tech & Healthcare", 164000, 112, 119, 88.7, "Guarded", "PST-05"],
    ["Harbor & Logistics", 82000, 76, 83, 92.4, "Critical", "PST-06"]
], columns=["Area", "Population", "Forecast MW", "Firm Capacity MW", "Asset Health", "Risk", "Primary Station"])

ASSETS = pd.DataFrame([
    ["TR-101", "CBD North", "Central Business District", 40, 38.4, 96, 74, "Inspect cooling", 18, 66],
    ["TR-102", "CBD South", "Central Business District", 40, 35.7, 89, 91, "Normal", 8, 61],
    ["TR-201", "North Ridge", "North Residential", 50, 41.2, 82, 86, "Shift EV charging", 9, 53],
    ["TR-301", "East Foundry", "East Industrial Corridor", 63, 58.0, 92, 68, "Curtail flexible load", 22, 72],
    ["TR-401", "Metro South", "South Metro & University", 40, 31.4, 79, 94, "Normal", 5, 39],
    ["TR-501", "West MedTech", "West Tech & Healthcare", 50, 44.3, 89, 83, "Stage battery", 11, 58],
    ["TR-601", "Harbor Gate", "Harbor & Logistics", 40, 37.2, 93, 62, "Defer cold storage", 25, 78]
], columns=["Transformer", "Name", "Area", "Rated MW", "Load MW", "Loading %", "Health", "Recommended action", "Failure risk %", "Thermal index"])

# --- Machine Learning Demand Forecast ---
@st.cache_data
def forecast_profile():
    possible_data_paths = [
        Path(__file__).resolve().parent / "building_demand_data.csv",
        Path(__file__).resolve().parents[1] / "building_demand_data.csv",
        Path("building_demand_data.csv"),
        Path("data/building_demand_data.csv")
    ]
    
    file_path = next((p for p in possible_data_paths if p.exists()), None)
    
    features = ["Hour", "DayOfWeek", "Is_Weekend", "Outside_Temp_C", "Occupancy_Rate"]
    
    if file_path:
        frame = pd.read_csv(file_path)
    else:
        # Fallback synthetic training dataset if csv is not present locally
        np.random.seed(42)
        n_samples = 1000
        frame = pd.DataFrame({
            "Hour": np.random.randint(0, 24, n_samples),
            "DayOfWeek": np.random.randint(0, 7, n_samples),
            "Is_Weekend": np.random.randint(0, 2, n_samples),
            "Outside_Temp_C": np.random.uniform(15, 40, n_samples),
            "Occupancy_Rate": np.random.uniform(0.1, 1.0, n_samples),
        })
        frame["Demand_kW"] = (
            frame["Hour"] * 25 + 
            frame["Outside_Temp_C"] * 15 + 
            frame["Occupancy_Rate"] * 300 + 
            np.random.normal(0, 50, n_samples)
        )
    
    model = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
    model.fit(frame[features], frame["Demand_kW"])
    
    sim = pd.DataFrame({
        "Hour": np.arange(24),
        "DayOfWeek": 2,
        "Is_Weekend": 0,
        "Outside_Temp_C": [22,21,20,20,21,23,26,29,31,33,34,35,36,36,35,34,33,31,29,27,25,24,23,22],
        "Occupancy_Rate": [.1,.1,.1,.1,.1,.2,.5,.8,.9,.9,.9,.9,.8,.9,.9,.9,.8,.6,.3,.1,.1,.1,.1,.1]
    })
    
    raw = model.predict(sim[features])
    sim["Demand MW"] = raw / raw.max() * 671
    sim["Optimized MW"] = sim["Demand MW"] - np.where(sim["Demand MW"] > 600, 27, 0)
    return sim

# --- Network Topology Map ---
def city_map():
    nodes = pd.DataFrame([
        ["Riverbend Generation", "Generation", .9, 6, "#3ee6c5"],
        ["PST-01", "Primary station", 3.3, 6.1, "#ffba54"],
        ["PST-02", "Primary station", 2.4, 8.4, "#ffba54"],
        ["PST-03", "Primary station", 7.1, 7.8, "#ff6374"],
        ["PST-04", "Primary station", 4.6, 3, "#ffba54"],
        ["PST-05", "Primary station", 7.2, 4.4, "#ffba54"],
        ["PST-06", "Primary station", 9.1, 2, "#ff6374"],
        ["CBD", "Load centre", 3.5, 5.7, "#74a7ff"],
        ["North", "Load centre", 2, 9, "#74a7ff"],
        ["Industrial", "Load centre", 7.7, 8.3, "#74a7ff"],
        ["South", "Load centre", 4.2, 2.1, "#74a7ff"],
        ["West", "Load centre", 7.9, 4, "#74a7ff"],
        ["Harbor", "Load centre", 9.6, 1.2, "#74a7ff"]
    ], columns=["Node", "Type", "x", "y", "color"])
    
    fig = go.Figure()
    edges = [(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(1,7),(2,8),(3,9),(4,10),(5,11),(6,12),(1,3),(3,5),(5,6)]
    
    for a, b in edges:
        fig.add_trace(go.Scatter(
            x=[nodes.x[a], nodes.x[b]], 
            y=[nodes.y[a], nodes.y[b]], 
            mode="lines", 
            line=dict(color="#3f6680", width=2), 
            hoverinfo="skip", 
            showlegend=False
        ))
        
    for kind, group in nodes.groupby("Type"):
        fig.add_trace(go.Scatter(
            x=group.x, y=group.y, 
            mode="markers+text", 
            text=group.Node, 
            textposition="top center", 
            name=kind, 
            marker=dict(size=16 if kind=="Generation" else 12, color=group.color, line=dict(color="#d9f7ff", width=1)), 
            hovertemplate="<b>%{text}</b><extra>"+kind+"</extra>"
        ))
        
    return fig.update_layout(
        height=470, 
        margin=dict(l=0, r=0, t=20, b=0), 
        paper_bgcolor="#0d2035", 
        plot_bgcolor="#10273d", 
        font=dict(color="#dce8f8"), 
        xaxis=dict(visible=False, range=[0, 10.4]), 
        yaxis=dict(visible=False, range=[.2, 10]), 
        legend=dict(orientation="h", y=1.04), 
        title="Luminara City • 132 kV distribution topology"
    )

# --- Sidebar Controls ---
st.sidebar.markdown("## ⚡ GridLumen AI")
st.sidebar.caption("ML-ENERGY OPERATIONS SUITE")
st.sidebar.divider()

area = st.sidebar.selectbox("Operational area", ["All Luminara"] + AREAS.Area.tolist())
scenario = st.sidebar.select_slider("Contingency scenario", options=["Normal", "Hot day", "N-1 transformer", "Peak event"], value="Peak event")

st.sidebar.markdown("### Live operating context")
st.sidebar.caption("Wednesday · 17:30 IST")
st.sidebar.metric("Ambient temperature", "36.0 °C", "+2.4 °C")
st.sidebar.metric("Renewable contribution", "23.4%", "+4.1 pp")
st.sidebar.divider()
st.sidebar.caption("Decision support only • operator approval required")

# --- App Execution & Data Prep ---
profile = forecast_profile()

# Filter assets based on selected area
filtered_assets = ASSETS if area == "All Luminara" else ASSETS[ASSETS.Area == area]
at_risk = filtered_assets[filtered_assets["Loading %"] >= 90]

# --- Hero Header ---
st.markdown("""
<div class='hero'>
    <div class='eyebrow'>CITY DISTRIBUTION INTELLIGENCE · LUMINARA / POP. 1,000,000</div>
    <h1>GridLumen AI <span style='color:#3ee6c5'>/ Command Centre</span></h1>
    <p>Forecast demand, protect transformer life, and direct the next best grid action before the peak arrives.</p>
</div>
""", unsafe_allow_html=True)

# --- Top Key Performance Indicators ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("City demand forecast", "645 MW", "+3.8% vs baseline")
k2.metric("Available firm capacity", "693 MW", "22 MW reserve")
k3.metric("Assets requiring action", len(at_risk), "High priority", delta_color="inverse")
k4.metric("Avoidable peak", "27 MW", "via flexible load")
k5.metric("Reliability index", "99.93%", "+0.04 pp")

# --- Dashboard Tabs ---
tabs = st.tabs(["Command centre", "City grid map", "Transformer intelligence", "Energy resilience", "Project presentation"])

with tabs[0]:
    left, right = st.columns([1.65, 1])
    with left:
        st.markdown("<div class='section-title'>24-hour AI demand forecast</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=profile.Hour, y=profile["Demand MW"], name="Unmanaged forecast", line=dict(color="#ff6374", width=3), fill="tozeroy", fillcolor="rgba(255,99,116,.08)"))
        fig.add_trace(go.Scatter(x=profile.Hour, y=profile["Optimized MW"], name="Recommended dispatch", line=dict(color="#3ee6c5", width=3)))
        fig.add_hline(y=650, line_dash="dot", line_color="#ffba54", annotation_text="secure operating envelope")
        fig.update_layout(height=335, margin=dict(l=0, r=0, t=15, b=0), paper_bgcolor="#0d2035", plot_bgcolor="#0d2035", font=dict(color="#dce8f8"), legend=dict(orientation="h", y=1.14), xaxis_title="Hour", yaxis_title="MW", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        
    with right:
        st.markdown("<div class='section-title'>Decision brief · 17:30–20:00</div>", unsafe_allow_html=True)
        st.markdown("""<div class='insight'><b>Dispatch 27 MW of flexible capacity now.</b><br>Stage 12 MW battery support in West MedTech, defer 9 MW industrial batch load, and shift 6 MW of Harbor cold storage. This returns 19 MW of N-1 reserve.</div>""", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Priority actions</div>", unsafe_allow_html=True)
        st.dataframe(filtered_assets.sort_values("Failure risk %", ascending=False)[["Transformer", "Loading %", "Health", "Recommended action"]], hide_index=True, use_container_width=True)

with tabs[1]:
    st.plotly_chart(city_map(), use_container_width=True)
    a, b = st.columns([1.5, 1])
    with a:
        st.markdown("<div class='section-title'>Area operating position</div>", unsafe_allow_html=True)
        st.dataframe(AREAS if area == "All Luminara" else AREAS[AREAS.Area == area], hide_index=True, use_container_width=True)
    with b:
        st.markdown("<div class='section-title'>Network signals</div>", unsafe_allow_html=True)
        st.markdown("""<div class='insight'><b>Harbor & Logistics is constrained.</b><br>Its transformer reserve falls below the preferred 10% under the selected peak-event scenario. Reroute 6 MW through PST‑05 before 18:00.</div>""", unsafe_allow_html=True)

with tabs[2]:
    c1, c2 = st.columns([1.45, 1])
    with c1:
        matrix = px.scatter(filtered_assets, x="Health", y="Loading %", size="Rated MW", color="Failure risk %", text="Transformer", color_continuous_scale=["#3ee6c5", "#ffba54", "#ff6374"], range_x=[50, 100], range_y=[70, 100])
        matrix.update_traces(textposition="top center")
        matrix.update_layout(height=420, margin=dict(l=0, r=0, t=30, b=0), paper_bgcolor="#0d2035", plot_bgcolor="#0d2035", font=dict(color="#dce8f8"), title="Asset risk matrix • loading vs health")
        st.plotly_chart(matrix, use_container_width=True)
    with c2:
        st.markdown("<div class='section-title'>Predictive maintenance queue</div>", unsafe_allow_html=True)
        st.dataframe(filtered_assets.sort_values("Thermal index", ascending=False)[["Transformer", "Thermal index", "Failure risk %", "Recommended action"]], hide_index=True, use_container_width=True)
        st.caption("Health score synthesizes load, thermal behavior, oil test history and service age. Scores are illustrative for the Luminara scenario.")

with tabs[3]:
    st.markdown("<div class='section-title'>From peak response to energy resilience</div>", unsafe_allow_html=True)
    x, y, z = st.columns(3)
    x.markdown("### 01 · Prevent\nForecast feeder pressure 24 hours ahead and execute targeted flexibility before protection limits are approached.")
    y.markdown("### 02 · Protect\nRank transformers by combined thermal and failure risk, focusing maintenance where it protects the most customers.")
    z.markdown("### 03 · Modernize\nOrchestrate rooftop solar, batteries, EV charging and demand response as one dispatchable virtual power plant.")
    st.markdown("<div class='insight'><b>Energy-crisis impact:</b> GridLumen reduces avoidable peaks, makes scarce capacity visible area by area, and prioritizes capital upgrades with evidence—helping defer outages and costly emergency generation while enabling cleaner distributed energy.</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Future expansion</div>", unsafe_allow_html=True)
    st.write("Advanced-meter streaming • outage restoration optimization • weather/renewable nowcasting • digital-twin power flow • citizen demand-response app • carbon-aware dispatch")

with tabs[4]:
    st.markdown("""## GridLumen AI — ML-Energy project presentation
### The challenge
A growing city cannot operate a complex distribution network through delayed reports and isolated asset data. Peak demand, climate stress and aging transformers create avoidable reliability risk.

### The solution
GridLumen combines a machine-learning demand forecast with area capacity, transformer health and practical dispatch recommendations in one operator-ready cockpit.

### How it works
**Inputs** → demand history, weather, occupancy/load behavior and asset telemetry.  
**ML layer** → Random Forest demand forecast and risk prioritization.  
**Decision layer** → recommends flexible-load shifts, battery staging, reconfiguration and maintenance actions.

### Measurable value
Lower peak stress • more secure reserve • longer transformer life • transparent investment planning • a foundation for renewable integration.

---
**laxmi patil** · IT [Student]  
Intern @ Chatake Innoworks Pvt Ltd. · Internship domain: AI–ML  
[chatakeinnoworks.com](https://chatakeinnoworks.com) · [internship.chatakeinnoworks.com](https://internship.chatakeinnoworks.com)
""")

# --- Footer ---
st.markdown("<div class='footer'><b>GRID LUMEN AI</b> · ML‑Energy decision intelligence for resilient cities | Built by Krutika S. Gangonda during AI–ML internship at Chatake Innoworks Pvt Ltd.</div>", unsafe_allow_html=True)