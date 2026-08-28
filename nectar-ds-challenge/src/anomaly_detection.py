"""
Task 4: Anomaly Detection
Identify abnormal equipment behavior (power spikes, excessive vibration, sensor drift)
WITHOUT relying on the fault_flag label (unsupervised, since real anomalies often aren't
pre-labeled).

Approach: combine two complementary methods -
  1. Isolation Forest on rolling-window engineered features (catches multivariate,
     contextual anomalies - e.g. high vibration AND high temp together).
  2. Statistical thresholding (rolling z-score per asset) as an interpretable baseline
     and a sanity check / second opinion on the ML output.
Points flagged by BOTH methods are treated as high-confidence anomalies.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

RAW = "data/raw"
OUT_FIG = "outputs/figures"

print("="*70)
print("TASK 4: ANOMALY DETECTION")
print("="*70)

telemetry = pd.read_csv(f"{RAW}/sensor_telemetry.csv", parse_dates=["timestamp"])
df = telemetry.sort_values(["asset_id","timestamp"]).reset_index(drop=True)

sensor_cols = ["temperature","humidity","pressure","vibration","power_consumption"]
df[sensor_cols] = df.groupby("asset_id")[sensor_cols].transform(lambda s: s.ffill().bfill())
df[sensor_cols] = df[sensor_cols].fillna(df[sensor_cols].median())

# --- Method 1: rolling z-score per asset (statistical thresholding) ---
for col in ["temperature","vibration","power_consumption"]:
    roll_mean = df.groupby("asset_id")[col].transform(lambda s: s.rolling(48, min_periods=6).mean())
    roll_std = df.groupby("asset_id")[col].transform(lambda s: s.rolling(48, min_periods=6).std())
    df[f"{col}_zscore"] = (df[col] - roll_mean) / roll_std.replace(0, np.nan)

df["stat_anomaly"] = (df[["temperature_zscore","vibration_zscore","power_consumption_zscore"]]
                       .abs().max(axis=1) > 3.5).fillna(False)

# --- Method 2: Isolation Forest on engineered features ---
feat_cols = ["temperature","humidity","pressure","vibration","power_consumption"]
X = df[feat_cols].fillna(df[feat_cols].median())
X_scaled = StandardScaler().fit_transform(X)

iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=42, n_jobs=-1)
df["iso_anomaly"] = iso.fit_predict(X_scaled) == -1
df["iso_score"] = -iso.score_samples(X_scaled)  # higher = more anomalous

df["high_confidence_anomaly"] = df["stat_anomaly"] & df["iso_anomaly"]

n_stat = df.stat_anomaly.sum()
n_iso = df.iso_anomaly.sum()
n_both = df.high_confidence_anomaly.sum()
print(f"\nStatistical method flagged: {n_stat} ({n_stat/len(df)*100:.2f}%)")
print(f"Isolation Forest flagged:   {n_iso} ({n_iso/len(df)*100:.2f}%)")
print(f"High-confidence (both):     {n_both} ({n_both/len(df)*100:.2f}%)")

# Cross-check against known fault_flag to sanity-check the unsupervised methods
overlap_with_fault = df[df.fault_flag == 1].iso_anomaly.mean()
print(f"\nSanity check - % of known faults also flagged by IsolationForest: {overlap_with_fault*100:.1f}%")

# --- Visualization: example asset showing flagged anomalies over time ---
example_asset = df[df.asset_type_placeholder if False else df.asset_id == df.asset_id.iloc[0]]
example_asset_id = df[df.high_confidence_anomaly].asset_id.mode().iloc[0] if n_both > 0 else df.asset_id.iloc[0]
ex = df[df.asset_id == example_asset_id].sort_values("timestamp")

fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
axes[0].plot(ex.timestamp, ex.vibration, color="steelblue", label="vibration", linewidth=0.8)
axes[0].scatter(ex[ex.high_confidence_anomaly].timestamp, ex[ex.high_confidence_anomaly].vibration,
                 color="red", s=40, zorder=5, label="High-confidence anomaly")
axes[0].set_title(f"Vibration with flagged anomalies - {example_asset_id}")
axes[0].legend()

axes[1].plot(ex.timestamp, ex.power_consumption, color="darkorange", label="power_consumption", linewidth=0.8)
axes[1].scatter(ex[ex.high_confidence_anomaly].timestamp, ex[ex.high_confidence_anomaly].power_consumption,
                 color="red", s=40, zorder=5, label="High-confidence anomaly")
axes[1].set_title(f"Power consumption with flagged anomalies - {example_asset_id}")
axes[1].legend()
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/12_anomaly_detection.png", dpi=110)
plt.close()

# --- Anomaly score distribution ---
fig, ax = plt.subplots(figsize=(8,5))
ax.hist(df.iso_score, bins=60, color="mediumpurple")
ax.axvline(df[df.iso_anomaly].iso_score.min(), color="red", linestyle="--", label="Anomaly threshold")
ax.set_title("Isolation Forest Anomaly Score Distribution")
ax.set_xlabel("Anomaly score (higher = more anomalous)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/13_anomaly_score_distribution.png", dpi=110)
plt.close()

df[df.high_confidence_anomaly][["timestamp","site_id","building_id","asset_id",
                                  "temperature","vibration","power_consumption","iso_score"]]\
    .to_csv("outputs/high_confidence_anomalies.csv", index=False)

print("\nHigh-confidence anomalies exported to outputs/high_confidence_anomalies.csv")
print("Figures saved to outputs/figures/")
