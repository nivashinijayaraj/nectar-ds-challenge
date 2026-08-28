"""
Bonus: Interactive Streamlit dashboard for the Nectar Intelligent Facilities Platform.

Run with:  streamlit run dashboard/app.py
(run from the project root so relative paths resolve correctly)

Covers: site overview, asset health status, failure predictions, energy trends,
anomaly alerts, and asset connectivity visualization - as requested in the challenge
bonus spec.
"""
import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

st.set_page_config(page_title="Nectar Intelligent Facilities Platform", layout="wide", page_icon="🏢")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
OUT = os.path.join(BASE, "outputs")

# ---------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------
@st.cache_data
def load_data():
    telemetry = pd.read_csv(os.path.join(RAW, "sensor_telemetry.csv"), parse_dates=["timestamp"])
    assets = pd.read_csv(os.path.join(RAW, "asset_metadata.csv"))
    conn = pd.read_csv(os.path.join(RAW, "asset_connectivity.csv"))
    return telemetry, assets, conn

@st.cache_data
def load_anomalies():
    path = os.path.join(OUT, "high_confidence_anomalies.csv")
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["timestamp"])
    return pd.DataFrame()

@st.cache_resource
def load_pm_model():
    path = os.path.join(OUT, "model_artifacts", "predictive_maintenance_xgb.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None

try:
    telemetry, assets, conn = load_data()
except FileNotFoundError:
    st.error("Data not found. Run `python data/generate_synthetic_data.py` from the project root first.")
    st.stop()

anomalies = load_anomalies()
pm_bundle = load_pm_model()

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
st.sidebar.title("🏢 Nectar Facilities")
st.sidebar.caption("Intelligent Facilities Platform — Demo Dashboard")
page = st.sidebar.radio("Navigate", [
    "Site Overview", "Asset Health & Predictions", "Energy Trends",
    "Anomaly Alerts", "Asset Connectivity"
])
st.sidebar.divider()
st.sidebar.caption("⚠️ Built on synthetic data (no dataset was provided with the challenge schema).")

# ---------------------------------------------------------------------
# Page: Site Overview
# ---------------------------------------------------------------------
if page == "Site Overview":
    st.title("Site Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sites", telemetry.site_id.nunique())
    col2.metric("Buildings", telemetry.building_id.nunique())
    col3.metric("Assets Monitored", assets.asset_id.nunique())
    col4.metric("Total Telemetry Rows", f"{len(telemetry):,}")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Assets by Type")
        fig = px.pie(assets, names="asset_type", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Avg Power Consumption by Site")
        by_site = telemetry.groupby("site_id").power_consumption.mean().reset_index()
        fig2 = px.bar(by_site, x="site_id", y="power_consumption", color="site_id")
        fig2.update_layout(showlegend=False, yaxis_title="Avg kWh")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Power Consumption Over Time (all sites)")
    hourly = telemetry.groupby([pd.Grouper(key="timestamp", freq="D"), "site_id"]).power_consumption.sum().reset_index()
    fig3 = px.line(hourly, x="timestamp", y="power_consumption", color="site_id")
    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------------
# Page: Asset Health & Predictions
# ---------------------------------------------------------------------
elif page == "Asset Health & Predictions":
    st.title("Asset Health & Failure Predictions")

    fault_counts = telemetry.groupby("asset_id").fault_flag.sum().reset_index()
    fault_counts = fault_counts.merge(assets[["asset_id","asset_name","asset_type","site_id"]], on="asset_id")
    fault_counts["status"] = np.where(fault_counts.fault_flag > 0, "⚠️ Has Fault History", "✅ Healthy")

    c1, c2 = st.columns([1,1])
    c1.metric("Assets with fault history", int((fault_counts.fault_flag > 0).sum()))
    c2.metric("Total historical faults", int(fault_counts.fault_flag.sum()))

    st.subheader("Asset Health Table")
    st.dataframe(
        fault_counts[["asset_id","asset_name","asset_type","site_id","fault_flag","status"]]
        .rename(columns={"fault_flag":"historical_fault_count"})
        .sort_values("historical_fault_count", ascending=False),
        use_container_width=True, hide_index=True
    )

    st.divider()
    st.subheader("Simulate a Failure Prediction")
    st.caption("Pick an asset and a recent hour to see the model's live 24h failure probability.")

    asset_choice = st.selectbox("Asset", assets.asset_id + " — " + assets.asset_name)
    asset_id = asset_choice.split(" — ")[0]

    asset_tel = telemetry[telemetry.asset_id == asset_id].sort_values("timestamp")
    if len(asset_tel) and pm_bundle is not None:
        row = asset_tel.iloc[-1]
        window6 = asset_tel.tail(6)
        window12 = asset_tel.tail(12)
        window24 = asset_tel.tail(24)

        asset_meta = assets[assets.asset_id == asset_id].iloc[0]
        feat = {
            "temperature": row.temperature, "humidity": row.humidity, "pressure": row.pressure,
            "vibration": row.vibration, "power_consumption": row.power_consumption,
            "occupancy_count": row.occupancy_count,
            "temperature_roll6_mean": window6.temperature.mean(), "temperature_roll6_std": window6.temperature.std() or 0,
            "temperature_roll12_mean": window12.temperature.mean(), "temperature_roll12_std": window12.temperature.std() or 0,
            "temperature_roll24_mean": window24.temperature.mean(), "temperature_roll24_std": window24.temperature.std() or 0,
            "vibration_roll6_mean": window6.vibration.mean(), "vibration_roll6_std": window6.vibration.std() or 0,
            "vibration_roll12_mean": window12.vibration.mean(), "vibration_roll12_std": window12.vibration.std() or 0,
            "vibration_roll24_mean": window24.vibration.mean(), "vibration_roll24_std": window24.vibration.std() or 0,
            "power_consumption_roll6_mean": window6.power_consumption.mean(), "power_consumption_roll6_std": window6.power_consumption.std() or 0,
            "power_consumption_roll12_mean": window12.power_consumption.mean(), "power_consumption_roll12_std": window12.power_consumption.std() or 0,
            "power_consumption_roll24_mean": window24.power_consumption.mean(), "power_consumption_roll24_std": window24.power_consumption.std() or 0,
            "temperature_rate_of_change": asset_tel.temperature.diff().iloc[-1] or 0,
            "vibration_rate_of_change": asset_tel.vibration.diff().iloc[-1] or 0,
            "power_consumption_rate_of_change": asset_tel.power_consumption.diff().iloc[-1] or 0,
            "capacity": asset_meta.capacity if pd.notna(asset_meta.capacity) else 0,
            "asset_age_days": 900, "hour": row.timestamp.hour, "dow": row.timestamp.dayofweek,
        }
        model, features = pm_bundle["model"], pm_bundle["features"]
        X = pd.DataFrame([{f: feat.get(f, 0) for f in features}])
        proba = float(model.predict_proba(X)[0, 1])

        colA, colB = st.columns([1,2])
        colA.metric("24h Failure Probability", f"{proba*100:.1f}%")
        if proba > 0.5:
            colB.error("🔴 Recommend scheduling a maintenance inspection.")
        elif proba > 0.2:
            colB.warning("🟡 Monitor closely — elevated risk.")
        else:
            colB.success("🟢 No action needed.")

# ---------------------------------------------------------------------
# Page: Energy Trends
# ---------------------------------------------------------------------
elif page == "Energy Trends":
    st.title("Energy Consumption Trends")

    buildings = sorted(telemetry.building_id.unique())
    sel_building = st.selectbox("Building", buildings)
    bldg_tel = telemetry[telemetry.building_id == sel_building]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Energy (period)", f"{bldg_tel.power_consumption.sum():,.0f} kWh")
    c2.metric("Avg Hourly", f"{bldg_tel.power_consumption.mean():.1f} kWh")
    c3.metric("Peak Hour Draw", f"{bldg_tel.power_consumption.max():.1f} kWh")

    hourly = bldg_tel.groupby("timestamp").power_consumption.sum().reset_index()
    fig = px.line(hourly, x="timestamp", y="power_consumption", title=f"Hourly Power Consumption — {sel_building}")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Load Profile by Hour of Day")
    bldg_tel = bldg_tel.copy()
    bldg_tel["hour"] = bldg_tel.timestamp.dt.hour
    profile = bldg_tel.groupby("hour").power_consumption.mean().reset_index()
    fig2 = px.bar(profile, x="hour", y="power_consumption")
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------
# Page: Anomaly Alerts
# ---------------------------------------------------------------------
elif page == "Anomaly Alerts":
    st.title("Anomaly Alerts")
    if anomalies.empty:
        st.info("No anomaly file found. Run `python src/anomaly_detection.py` first.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("High-confidence anomalies", len(anomalies))
        c2.metric("Assets affected", anomalies.asset_id.nunique())

        st.subheader("Anomaly Timeline")
        fig = px.scatter(anomalies, x="timestamp", y="asset_id", color="iso_score",
                          size="iso_score", hover_data=["vibration","power_consumption","temperature"],
                          color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Flagged Records")
        st.dataframe(anomalies.sort_values("iso_score", ascending=False), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------
# Page: Asset Connectivity
# ---------------------------------------------------------------------
elif page == "Asset Connectivity":
    st.title("Asset Connectivity & Failure Propagation")

    G = nx.DiGraph()
    for _, a in assets.iterrows():
        G.add_node(a.asset_id, asset_type=a.asset_type, site_id=a.site_id, asset_name=a.asset_name)
    for _, a in assets.iterrows():
        if pd.notna(a.parent_asset_id):
            G.add_edge(a.parent_asset_id, a.asset_id)
    for _, c in conn.iterrows():
        if c.source_asset_id in G.nodes and c.target_asset_id in G.nodes:
            G.add_edge(c.source_asset_id, c.target_asset_id)

    site_choice = st.selectbox("Site", sorted(assets.site_id.unique()))
    fail_asset = st.selectbox(
        "Simulate failure of asset",
        assets[assets.site_id == site_choice].asset_id + " — " + assets[assets.site_id == site_choice].asset_name
    )
    fail_id = fail_asset.split(" — ")[0]

    impacted = set(nx.descendants(G, fail_id)) if fail_id in G else set()
    st.metric("Downstream assets impacted", len(impacted))

    site_nodes = [n for n, d in G.nodes(data=True) if d.get("site_id") == site_choice]
    subG = G.subgraph(site_nodes)
    pos = nx.spring_layout(subG, seed=42, k=0.9)

    edge_x, edge_y = [], []
    for e in subG.edges():
        x0, y0 = pos[e[0]]; x1, y1 = pos[e[1]]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color="#888"), hoverinfo="none", mode="lines")

    node_x, node_y, node_color, node_text = [], [], [], []
    for n in subG.nodes():
        x, y = pos[n]
        node_x.append(x); node_y.append(y)
        node_text.append(subG.nodes[n]["asset_name"])
        if n == fail_id:
            node_color.append("red")
        elif n in impacted:
            node_color.append("orange")
        else:
            node_color.append("lightgray")
    node_trace = go.Scatter(x=node_x, y=node_y, mode="markers+text", text=node_text,
                             textposition="top center", marker=dict(size=22, color=node_color, line=dict(width=1)))

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False),
                       title=f"Failure propagation if {fail_id} fails (red=source, orange=impacted)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Data Quality Findings")
    dupes = conn[conn.duplicated(subset=["source_asset_id","target_asset_id","connection_type"], keep=False)]
    orphans = [n for n in G.nodes if G.in_degree(n) == 0 and G.out_degree(n) == 0]
    c1, c2 = st.columns(2)
    c1.metric("Duplicate connections", len(dupes))
    c2.metric("Orphan assets", len(orphans))
