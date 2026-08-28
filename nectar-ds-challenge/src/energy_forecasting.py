"""
Task 3: Energy Consumption Forecasting
Predict next-24h energy consumption per building.

Approach: aggregate telemetry to building-hourly power totals, engineer time/lag/rolling
features, and train one XGBoost regressor across all buildings (building_id as a categorical
feature) rather than one model per building - this shares patterns across buildings while
still letting the model learn per-building offsets.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import joblib

RAW = "data/raw"
OUT_FIG = "outputs/figures"
OUT_MODEL = "outputs/model_artifacts"

print("="*70)
print("TASK 3: ENERGY CONSUMPTION FORECASTING")
print("="*70)

telemetry = pd.read_csv(f"{RAW}/sensor_telemetry.csv", parse_dates=["timestamp"])

# --- Aggregate to building-hourly total power ---
bldg = telemetry.groupby(["building_id", "timestamp"], as_index=False).power_consumption.sum()
bldg = bldg.sort_values(["building_id", "timestamp"])
bldg["power_consumption"] = bldg.groupby("building_id").power_consumption.transform(lambda s: s.interpolate().ffill().bfill())

# --- Feature engineering: lags, rolling stats, calendar ---
for lag in [1, 2, 3, 24, 48, 168]:  # 168 = 1 week
    bldg[f"lag_{lag}"] = bldg.groupby("building_id").power_consumption.shift(lag)
for window in [24, 168]:
    bldg[f"roll_mean_{window}"] = bldg.groupby("building_id").power_consumption.transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())

bldg["hour"] = bldg.timestamp.dt.hour
bldg["dow"] = bldg.timestamp.dt.dayofweek
bldg["is_weekend"] = (bldg.dow >= 5).astype(int)
bldg = bldg.dropna().reset_index(drop=True)
bldg = pd.get_dummies(bldg, columns=["building_id"], drop_first=True)

feature_cols = [c for c in bldg.columns if c not in ["timestamp", "power_consumption"]]
X, y = bldg[feature_cols], bldg["power_consumption"]

# --- Time-based split: last 14 days = test (forecast horizon evaluation) ---
split_time = bldg.timestamp.max() - pd.Timedelta(days=14)
train_mask = bldg.timestamp <= split_time
X_train, X_test = X[train_mask], X[~train_mask]
y_train, y_test = y[train_mask], y[~train_mask]

model = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.04,
                          subsample=0.8, colsample_bytree=0.8, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
mape = (np.abs((y_test - y_pred) / y_test.replace(0, np.nan))).mean() * 100

print(f"\nMAE:  {mae:.3f} kWh")
print(f"RMSE: {rmse:.3f} kWh")
print(f"MAPE: {mape:.2f}%")

# --- Forecast plot: pick one building, last 7 days actual vs predicted ---
test_df = bldg[~train_mask].copy()
test_df["y_pred"] = y_pred
building_cols = [c for c in test_df.columns if c.startswith("building_id_")]
if building_cols:
    example_col = building_cols[0]
    example = test_df[test_df[example_col] == 1].sort_values("timestamp").tail(24*7)
else:
    example = test_df.sort_values("timestamp").tail(24*7)

fig, ax = plt.subplots(figsize=(13,5))
ax.plot(example.timestamp, example.power_consumption, label="Actual", color="black")
ax.plot(example.timestamp, example.y_pred, label="Predicted", color="crimson", linestyle="--")
ax.set_title("Energy Forecast: Actual vs Predicted (example building, last 7 days of test set)")
ax.set_ylabel("kWh"); ax.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/10_energy_forecast.png", dpi=110)
plt.close()

# --- Feature importance ---
importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(8,5))
importance.iloc[::-1].plot(kind="barh", ax=ax, color="darkorange")
ax.set_title("Top Feature Importances - Energy Forecasting")
plt.tight_layout()
plt.savefig(f"{OUT_FIG}/11_energy_feature_importance.png", dpi=110)
plt.close()

print("\nTop features:\n", importance.head(8))

joblib.dump({"model": model, "features": feature_cols}, f"{OUT_MODEL}/energy_forecast_xgb.pkl")
print("\nModel saved to outputs/model_artifacts/energy_forecast_xgb.pkl")
