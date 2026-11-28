"""
features.py - the model's inputs, defined ONCE and shared by training and the app.

Only things a site could actually log go in here. Hidden truth columns
(anything starting with "true_", k_crit, overload, compressor_fault) are never
model inputs - see LEAK_COLUMNS, which train.py checks.
"""
import numpy as np
import pandas as pd

from . import site_config as cfg

CATEGORICAL = ["proposed", "last_start"]
RUN_FLAGS = [f"run_{m}" for m in cfg.MACHINE_NAMES]
NUMERIC = [
    "measured_load_kva",       # generator load meter (noisy)
    "n_motors_running",
    "secs_since_last_start",   # how long ago the last motor started (600 = none recently)
    "battery_soc",             # battery %, sometimes missing
    "solar_kw",
    "temp_c",                  # Open-Meteo temperature for the site
    "hour",
    "light_load_hours_7d",     # hours the generator ran below 30 % load in the last week
    "hours_since_service",
    "rain_24h_mm",
    "spec_start_kva",          # proposed machine's starting kVA from its spec sheet
    "spec_demand_kva",         # meter load + spec starting kVA (what the simple rule uses)
    "last_start_spec_kva",     # spec starting kVA of the machine that started last
]
FEATURES = CATEGORICAL + RUN_FLAGS + NUMERIC
LEAK_COLUMNS = ["true_", "k_crit", "overload", "compressor_fault", "trip", "build_month", "time", "source"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Columns computed from logged values + spec sheets (no hidden info)."""
    df = df.copy()
    df["spec_start_kva"] = df["proposed"].map(cfg.nameplate_start_kva)
    df["spec_demand_kva"] = df["measured_load_kva"] + df["spec_start_kva"]
    df["last_start_spec_kva"] = df["last_start"].map(
        lambda m: cfg.nameplate_start_kva(m) if m in cfg.MACHINES else 0.0)
    return df


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    df = add_derived(df)
    for c in RUN_FLAGS:
        if c not in df:
            df[c] = 0
    X = df[FEATURES].copy()
    for c in NUMERIC + RUN_FLAGS:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    return X


def scenario_row(running, proposed, last_start, secs_since_last_start, battery_soc,
                 solar_kw, temp_c, hour, light_load_hours_7d, hours_since_service,
                 rain_24h_mm, radiation_wm2, build_month=7, measured_load_kva=None):
    """Build one model input row from what a foreman sees on site (used by the
    app, the advisor and the planner). If no meter reading is given, the load is
    estimated from the running machines + background loads, the same way the
    simulator models them (nameplate running kVA x a typical 0.75 load factor)."""
    if measured_load_kva is None:
        bg = cfg.background_kva(hour, temp_c, radiation_wm2, build_month, True)
        motors = sum(cfg.MACHINES[m]["run_kva"] * 0.75 for m in running)
        measured_load_kva = max(0.3 * bg, bg + motors - cfg.SOLAR_DIRECT_USE * solar_kw / cfg.GEN_POWER_FACTOR)
    row = {
        "proposed": proposed,
        "last_start": last_start if last_start else "none",
        "measured_load_kva": float(measured_load_kva),
        "n_motors_running": len([m for m in running if m != proposed]),
        "secs_since_last_start": float(min(600.0, max(0.0, secs_since_last_start))),
        "battery_soc": np.nan if battery_soc is None else float(battery_soc),
        "solar_kw": float(solar_kw), "temp_c": float(temp_c), "hour": float(hour),
        "light_load_hours_7d": float(light_load_hours_7d),
        "hours_since_service": float(hours_since_service), "rain_24h_mm": float(rain_24h_mm),
    }
    for m in cfg.MACHINE_NAMES:
        row[f"run_{m}"] = int(m in running and m != proposed)
    return row
