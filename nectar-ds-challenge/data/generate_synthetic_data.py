"""
Synthetic data generator for the Nectar Intelligent Facilities Platform challenge.

ASSUMPTION: Nectar did not provide real datasets, only schemas. This script
generates realistic synthetic data matching the three specified tables:
  1. sensor_telemetry.csv
  2. asset_metadata.csv
  3. asset_connectivity.csv

Design choices (documented for the README):
- 3 sites, 2 buildings per site, ~6 assets per building (chiller -> AHUs -> sensors, pump -> flow sensor/energy meter)
- 90 days of hourly telemetry per asset
- Daily + weekly seasonality (higher load on weekdays / daytime, cooling load peaks midday)
- Faults are NOT random: they are preceded by a gradual degradation window (rising vibration,
  temperature drift, power creep) over 6-24 hours before fault_flag=1, so the predictive
  maintenance task has real learnable signal.
- ~2% missing values injected across sensor columns (MCAR) to simulate sensor dropout.
- A handful of anomalies injected independent of faults (sudden power spikes, sensor drift)
  to give Task 4 (anomaly detection) genuine unsupervised signal.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. Define site / building / asset hierarchy
# ---------------------------------------------------------------------------
SITES = ["SITE_A", "SITE_B", "SITE_C"]
BUILDINGS_PER_SITE = 2
ASSET_TYPES = ["Chiller", "AHU", "Pump", "EnergyMeter", "FlowSensor", "EnvSensor"]

assets = []          # for asset_metadata
connectivity = []    # for asset_connectivity

asset_counter = 1
for site in SITES:
    for b in range(1, BUILDINGS_PER_SITE + 1):
        building_id = f"{site}_BLD{b}"

        chiller_id = f"AST{asset_counter:04d}"; asset_counter += 1
        assets.append(dict(asset_id=chiller_id, site_id=site, building_id=building_id,
                            asset_name=f"Chiller-{building_id}", asset_type="Chiller",
                            manufacturer=rng.choice(["Carrier", "Trane", "Daikin"]),
                            installation_date=(datetime(2019,1,1) + timedelta(days=int(rng.integers(0,1500)))).date(),
                            capacity=round(rng.uniform(200,600),1), parent_asset_id=None))

        pump_id = f"AST{asset_counter:04d}"; asset_counter += 1
        assets.append(dict(asset_id=pump_id, site_id=site, building_id=building_id,
                            asset_name=f"Pump-{building_id}", asset_type="Pump",
                            manufacturer=rng.choice(["Grundfos", "Wilo", "KSB"]),
                            installation_date=(datetime(2019,1,1) + timedelta(days=int(rng.integers(0,1500)))).date(),
                            capacity=round(rng.uniform(20,80),1), parent_asset_id=None))

        # 2 AHUs per chiller
        ahu_ids = []
        for i in range(1, 3):
            ahu_id = f"AST{asset_counter:04d}"; asset_counter += 1
            ahu_ids.append(ahu_id)
            assets.append(dict(asset_id=ahu_id, site_id=site, building_id=building_id,
                                asset_name=f"AHU-{building_id}-{i}", asset_type="AHU",
                                manufacturer=rng.choice(["Carrier", "York", "Daikin"]),
                                installation_date=(datetime(2019,1,1) + timedelta(days=int(rng.integers(0,1500)))).date(),
                                capacity=round(rng.uniform(10,50),1), parent_asset_id=chiller_id))
            connectivity.append(dict(source_asset_id=chiller_id, target_asset_id=ahu_id,
                                      connection_type="Supplies", relationship_strength=round(rng.uniform(0.7,1.0),2)))

        # Flow sensor + energy meter under pump
        flow_id = f"AST{asset_counter:04d}"; asset_counter += 1
        assets.append(dict(asset_id=flow_id, site_id=site, building_id=building_id,
                            asset_name=f"FlowSensor-{building_id}", asset_type="FlowSensor",
                            manufacturer="Siemens",
                            installation_date=(datetime(2019,1,1) + timedelta(days=int(rng.integers(0,1500)))).date(),
                            capacity=np.nan, parent_asset_id=pump_id))
        connectivity.append(dict(source_asset_id=pump_id, target_asset_id=flow_id,
                                  connection_type="Monitors", relationship_strength=round(rng.uniform(0.7,1.0),2)))

        em_id = f"AST{asset_counter:04d}"; asset_counter += 1
        assets.append(dict(asset_id=em_id, site_id=site, building_id=building_id,
                            asset_name=f"EnergyMeter-{building_id}", asset_type="EnergyMeter",
                            manufacturer="Schneider Electric",
                            installation_date=(datetime(2019,1,1) + timedelta(days=int(rng.integers(0,1500)))).date(),
                            capacity=np.nan, parent_asset_id=pump_id))
        connectivity.append(dict(source_asset_id=pump_id, target_asset_id=em_id,
                                  connection_type="Monitors", relationship_strength=round(rng.uniform(0.7,1.0),2)))

        # Env sensors monitor AHUs
        for ahu_id in ahu_ids:
            env_id = f"AST{asset_counter:04d}"; asset_counter += 1
            assets.append(dict(asset_id=env_id, site_id=site, building_id=building_id,
                                asset_name=f"EnvSensor-{ahu_id}", asset_type="EnvSensor",
                                manufacturer="Honeywell",
                                installation_date=(datetime(2019,1,1) + timedelta(days=int(rng.integers(0,1500)))).date(),
                                capacity=np.nan, parent_asset_id=ahu_id))
            connectivity.append(dict(source_asset_id=ahu_id, target_asset_id=env_id,
                                      connection_type="Monitors", relationship_strength=round(rng.uniform(0.7,1.0),2)))

        connectivity.append(dict(source_asset_id=chiller_id, target_asset_id=pump_id,
                                  connection_type="Controls", relationship_strength=round(rng.uniform(0.5,0.9),2)))

# Add a couple of orphan assets (no connections) + one duplicate connection -> data quality issues on purpose
orphan_id = f"AST{asset_counter:04d}"; asset_counter += 1
assets.append(dict(asset_id=orphan_id, site_id="SITE_A", building_id="SITE_A_BLD1",
                    asset_name="SpareSensor-Unassigned", asset_type="EnvSensor",
                    manufacturer="Honeywell", installation_date=datetime(2021,3,1).date(),
                    capacity=np.nan, parent_asset_id=None))

# duplicate an existing connection
connectivity.append(dict(**connectivity[0]))

asset_df = pd.DataFrame(assets)
conn_df = pd.DataFrame(connectivity)

asset_df.to_csv("data/raw/asset_metadata.csv", index=False)
conn_df.to_csv("data/raw/asset_connectivity.csv", index=False)

print(f"Assets: {len(asset_df)}, Connections: {len(conn_df)}")

# ---------------------------------------------------------------------------
# 2. Generate hourly telemetry, 90 days, per asset (excluding orphan)
# ---------------------------------------------------------------------------
START = datetime(2025, 1, 1)
HOURS = 90 * 24
timestamps = [START + timedelta(hours=h) for h in range(HOURS)]

records = []
fault_prone_types = {"Chiller", "Pump", "AHU"}

for _, a in asset_df[asset_df.asset_id != orphan_id].iterrows():
    asset_id = a.asset_id
    is_mechanical = a.asset_type in fault_prone_types

    base_temp = rng.uniform(18, 24) if a.asset_type != "EnvSensor" else rng.uniform(20, 26)
    base_power = rng.uniform(15, 60) if a.asset_type in {"Chiller","Pump","AHU"} else rng.uniform(0.5, 3)
    base_vibration = rng.uniform(0.2, 0.6) if is_mechanical else 0.0

    # schedule 2-4 fault events across the 90 days for mechanical assets
    n_faults = rng.integers(2, 5) if is_mechanical else 0
    fault_hours = sorted(rng.choice(np.arange(200, HOURS-50), size=n_faults, replace=False)) if n_faults else []
    degrade_window = 18  # hours of visible degradation before fault

    # a few pure anomaly events unrelated to faults (for Task 4)
    n_anomalies = rng.integers(1, 3)
    anomaly_hours = set(rng.choice(np.arange(0, HOURS), size=n_anomalies, replace=False))

    for h, ts in enumerate(timestamps):
        hour_of_day = ts.hour
        day_of_week = ts.weekday()
        is_weekday = day_of_week < 5
        occupancy = int(max(0, rng.normal(
            40 if (is_weekday and 8 <= hour_of_day <= 18) else 5, 8)))

        # daily cooling load curve (peaks early afternoon)
        daily_factor = 1 + 0.4 * np.sin((hour_of_day - 9) / 24 * 2 * np.pi) if is_weekday else 0.6
        seasonal_factor = 1 + 0.15 * np.sin((h / HOURS) * 2 * np.pi)  # slow 90-day drift

        temperature = base_temp + 3 * daily_factor + rng.normal(0, 0.4)
        humidity = np.clip(50 + 10 * np.sin(h/24*2*np.pi) + rng.normal(0,3), 20, 90)
        pressure = 101.3 + rng.normal(0, 0.3)
        power_consumption = max(0, base_power * daily_factor * seasonal_factor * (1 + 0.3*(occupancy/50)) + rng.normal(0, 1.5))
        vibration = max(0, base_vibration + rng.normal(0, 0.05)) if is_mechanical else 0.0
        operating_mode = "Cooling" if (is_mechanical and daily_factor > 0.9) else ("Idle" if not is_weekday else "Heating" if hour_of_day < 6 else "Cooling")

        fault_flag = 0
        # degradation lead-up to scheduled faults
        for fh in fault_hours:
            if fh - degrade_window <= h < fh:
                progress = (h - (fh - degrade_window)) / degrade_window
                vibration += progress * rng.uniform(0.8, 1.5)
                temperature += progress * rng.uniform(2, 5)
                power_consumption += progress * rng.uniform(5, 15)
            if h == fh:
                fault_flag = 1
                vibration += rng.uniform(1.5, 2.5)
                temperature += rng.uniform(4, 8)
                power_consumption += rng.uniform(10, 25)

        # injected anomalies independent of faults
        if h in anomaly_hours:
            kind = rng.choice(["power_spike", "vibration_spike", "temp_drift"])
            if kind == "power_spike":
                power_consumption *= rng.uniform(2.5, 4)
            elif kind == "vibration_spike":
                vibration += rng.uniform(2, 3)
            else:
                temperature += rng.uniform(6, 10)

        records.append(dict(
            timestamp=ts, site_id=a.site_id, building_id=a.building_id, asset_id=asset_id,
            temperature=round(temperature,2), humidity=round(humidity,2), pressure=round(pressure,2),
            vibration=round(vibration,3), power_consumption=round(power_consumption,2),
            occupancy_count=occupancy, operating_mode=operating_mode, fault_flag=fault_flag
        ))

telemetry = pd.DataFrame(records)

# inject ~2% missing values (MCAR) into numeric sensor columns
for col in ["temperature","humidity","pressure","vibration","power_consumption"]:
    mask = rng.random(len(telemetry)) < 0.02
    telemetry.loc[mask, col] = np.nan

telemetry.to_csv("data/raw/sensor_telemetry.csv", index=False)
print(f"Telemetry rows: {len(telemetry):,}")
print("Fault rate:", telemetry.fault_flag.mean())
