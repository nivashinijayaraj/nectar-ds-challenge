"""
Task 2: Predictive Maintenance
Predict whether an asset will fail within the next 24 hours.

Approach:
- Label: for every (asset, hour) row, label=1 if ANY fault occurs for that asset in the
  next 24 hours (forward-looking window), else 0. Rows inside an active fault are dropped
  from training (we want to predict BEFORE failure, not during).
- Features: rolling stats (6h, 12h, 24h mean/std) of temperature/vibration/power, rate of
  change, plus static asset metadata (asset_type, capacity, asset age).
- Model: XGBoost classifier (handles imbalance well via scale_pos_weight, no scaling needed).
- Because faults are rare (~0.07% of rows), we evaluate with Precision/Recall/F1/ROC-AUC and
  use scale_pos_weight to counter imbalance instead of naive accuracy.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                              classification_report, confusion_matrix, RocCurveDisplay)
import xgboost as xgb
import joblib

RAW = "data/raw"
OUT_FIG = "outputs/figures"
OUT_MODEL = "outputs/model_artifacts"

print("="*70)
print("TASK 2: PREDICTIVE MAINTENANCE")
print("="*70)

telemetry = pd.read_csv(f"{RAW}/sensor_telemetry.csv", parse_dates=["timestamp"])
assets = pd.read_csv(f"{RAW}/asset_metadata.csv", parse_dates=["installation_date"])

df = telemetry.sort_values(["asset_id", "timestamp"]).reset_index(drop=True)

# --- Handle missing values: forward-fill within asset, then median fallback ---
sensor_cols = ["temperature", "humidity", "pressure", "vibration", "power_consumption"]
df[sensor_cols] = df.groupby("asset_id")[sensor_cols].transform(lambda s: s.ffill().bfill())
df[sensor_cols] = df[sensor_cols].fillna(df[sensor_cols].median())

# --- Forward-looking label: fault within next 24h ---
def label_asset(g):
    g = g.sort_values("timestamp")
    fault_positions = g.index[g.fault_flag == 1]
    label = pd.Series(0, index=g.index)
    for pos in fault_positions:
        loc = g.index.get_loc(pos)
        start = max(0, loc - 24)
        label.iloc[start:loc] = 1  # 24h window BEFORE the fault
    return label

df["label_fail_24h"] = df.groupby("asset_id", group_keys=False).apply(label_asset)
# Drop rows where a fault is already active (we predict before, not during)
df = df[df.fault_flag == 0].copy()

print(f"Positive label rate after windowing: {df.label_fail_24h.mean()*100:.3f}% "
      f"({df.label_fail_24h.sum()} / {len(df)} rows)")

# --- Feature engineering: rolling stats per asset ---
df = df.sort_values(["asset_id", "timestamp"])
for col in ["temperature", "vibration", "power_consumption"]:
    for window in [6, 12, 24]:
        df[f"{col}_roll{window}_mean"] = df.groupby("asset_id")[col].transform(
            lambda s: s.rolling(window, min_periods=1).mean())
        df[f"{col}_roll{window}_std"] = df.groupby("asset_id")[col].transform(
            lambda s: s.rolling(window, min_periods=1).std().fillna(0))
    df[f"{col}_rate_of_change"] = df.groupby("asset_id")[col].diff().fillna(0)

df = df.merge(assets[["asset_id","asset_type","capacity","installation_date"]], on="asset_id", how="left")
df["asset_age_days"] = (df.timestamp - df.installation_date).dt.days
df["capacity"] = df["capacity"].fillna(df["capacity"].median())
df["hour"] = df.timestamp.dt.hour
df["dow"] = df.timestamp.dt.dayofweek
df = pd.get_dummies(df, columns=["asset_type", "operating_mode"], drop_first=True)

feature_cols = [c for c in df.columns if c not in
                 ["timestamp","site_id","building_id","asset_id","fault_flag",
                  "label_fail_24h","installation_date"]]

X = df[feature_cols]
y = df["label_fail_24h"]

# --- Time-based split (avoid leakage: train on first 70% of time, test on last 30%) ---
split_time = df.timestamp.quantile(0.7)
train_mask = df.timestamp <= split_time
X_train, X_test = X[train_mask], X[~train_mask]
y_train, y_test = y[train_mask], y[~train_mask]
print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}, "
      f"Train positive rate: {y_train.mean()*100:.3f}%, Test positive rate: {y_test.mean()*100:.3f}%")

scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model = xgb.XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, subsample=0.8, colsample_bytree=0.8,
    eval_metric="aucpr", random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n--- Evaluation ---")
print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.3f}")
print(f"F1:        {f1_score(y_test, y_pred, zero_division=0):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.3f}")
print("\n", classification_report(y_test, y_pred, zero_division=0))

# --- Confusion matrix plot ---
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5,4))
import seaborn as sns
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Fail","Fail"], yticklabels=["No Fail","Fail"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/07_pm_confusion_matrix.png", dpi=110)
plt.close()

# --- ROC curve ---
fig, ax = plt.subplots(figsize=(5.5,5))
RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
ax.set_title("ROC Curve - Predictive Maintenance")
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/08_pm_roc_curve.png", dpi=110)
plt.close()

# --- Feature importance ---
importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8,6))
importance.iloc[::-1].plot(kind="barh", ax=ax, color="teal")
ax.set_title("Top 15 Feature Importances - Predictive Maintenance")
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/09_pm_feature_importance.png", dpi=110)
plt.close()

print("\n--- Top 10 features ---")
print(importance.head(10))

joblib.dump({"model": model, "features": feature_cols}, f"{OUT_MODEL}/predictive_maintenance_xgb.pkl")
print("\nModel saved to outputs/model_artifacts/predictive_maintenance_xgb.pkl")
