"""Task 1: Exploratory Data Analysis on sensor telemetry."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
OUT = "outputs/figures"

telemetry = pd.read_csv("data/raw/sensor_telemetry.csv", parse_dates=["timestamp"])
assets = pd.read_csv("data/raw/asset_metadata.csv")

df = telemetry.merge(assets[["asset_id","asset_type","site_id"]].rename(columns={"site_id":"site_id_meta"}),
                      on="asset_id", how="left")

print("="*70)
print("TASK 1: EXPLORATORY DATA ANALYSIS")
print("="*70)

# --- Missing values ---
print("\n--- Missing value % by column ---")
print((telemetry.isna().mean()*100).round(2))

# --- Class imbalance ---
print("\n--- Fault rate ---")
print(f"Total rows: {len(telemetry):,} | Faults: {telemetry.fault_flag.sum()} "
      f"({telemetry.fault_flag.mean()*100:.3f}%)")

# --- Distribution plots ---
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flat, ["temperature","humidity","pressure","vibration","power_consumption","occupancy_count"]):
    sns.histplot(telemetry[col].dropna(), kde=True, ax=ax, color="steelblue")
    ax.set_title(f"Distribution: {col}")
plt.tight_layout()
plt.savefig(f"{OUT}/01_distributions.png", dpi=110)
plt.close()

# --- Temporal patterns: avg power by hour of day / day of week ---
telemetry["hour"] = telemetry.timestamp.dt.hour
telemetry["dow"] = telemetry.timestamp.dt.day_name()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
telemetry.groupby("hour").power_consumption.mean().plot(ax=axes[0], marker="o", color="darkorange")
axes[0].set_title("Avg Power Consumption by Hour of Day")
axes[0].set_ylabel("kWh")
order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
telemetry.groupby("dow").power_consumption.mean().reindex(order).plot(kind="bar", ax=axes[1], color="seagreen")
axes[1].set_title("Avg Power Consumption by Day of Week")
plt.tight_layout()
plt.savefig(f"{OUT}/02_temporal_patterns.png", dpi=110)
plt.close()

# --- Asset type comparison ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=df, x="asset_type", y="power_consumption", ax=axes[0])
axes[0].set_title("Power Consumption by Asset Type")
axes[0].tick_params(axis='x', rotation=30)
sns.boxplot(data=df[df.asset_type.isin(["Chiller","Pump","AHU"])], x="asset_type", y="vibration", ax=axes[1])
axes[1].set_title("Vibration by Asset Type (mechanical assets)")
plt.tight_layout()
plt.savefig(f"{OUT}/03_asset_type_comparison.png", dpi=110)
plt.close()

# --- Site comparison ---
fig, ax = plt.subplots(figsize=(8,5))
site_power = df.groupby("site_id_meta").power_consumption.mean()
site_power.plot(kind="bar", ax=ax, color="slateblue")
ax.set_title("Avg Power Consumption by Site")
plt.tight_layout()
plt.savefig(f"{OUT}/04_site_comparison.png", dpi=110)
plt.close()

# --- Pre-fault behavior: vibration/temp/power in the 24h before a fault vs normal ---
telemetry_sorted = telemetry.sort_values(["asset_id","timestamp"]).reset_index(drop=True)
telemetry_sorted["hours_to_fault"] = np.nan
fault_idx = telemetry_sorted.index[telemetry_sorted.fault_flag == 1]
pre_fault_rows = []
for idx in fault_idx:
    asset = telemetry_sorted.loc[idx, "asset_id"]
    window = telemetry_sorted[(telemetry_sorted.asset_id == asset) &
                               (telemetry_sorted.index <= idx) &
                               (telemetry_sorted.index > idx - 24)].copy()
    window["hours_before_fault"] = idx - window.index
    pre_fault_rows.append(window)
pre_fault_df = pd.concat(pre_fault_rows) if pre_fault_rows else pd.DataFrame()

if len(pre_fault_df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col in zip(axes, ["vibration","temperature","power_consumption"]):
        pre_fault_df.groupby("hours_before_fault")[col].mean().sort_index(ascending=False).plot(ax=ax, marker="o", color="crimson")
        ax.set_title(f"{col} in 24h leading to fault")
        ax.set_xlabel("Hours before fault")
        ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(f"{OUT}/05_pre_fault_degradation.png", dpi=110)
    plt.close()

# --- Correlation heatmap ---
fig, ax = plt.subplots(figsize=(7,6))
corr = telemetry[["temperature","humidity","pressure","vibration","power_consumption","occupancy_count","fault_flag"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{OUT}/06_correlation_heatmap.png", dpi=110)
plt.close()

print("\nFigures saved to outputs/figures/")
print("\n--- Key observations (auto-generated stats) ---")
print(f"Peak power hour: {telemetry.groupby('hour').power_consumption.mean().idxmax()}:00")
print(f"Highest fault correlation feature: {corr['fault_flag'].drop('fault_flag').abs().idxmax()}")
print(f"Weekday vs weekend avg power: "
      f"{telemetry[telemetry.timestamp.dt.weekday<5].power_consumption.mean():.2f} vs "
      f"{telemetry[telemetry.timestamp.dt.weekday>=5].power_consumption.mean():.2f} kWh")
