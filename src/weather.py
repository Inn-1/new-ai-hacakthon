"""
weather.py - real weather from Open-Meteo (free, no API key, no signup).

Two jobs:
  1. fetch_history(): downloads 18 months of HOURLY historical weather for the
     site (temperature, rain, solar radiation, cloud) and saves it as a CSV.
     This is the "real" half of our hybrid dataset.
  2. fetch_current(): today's conditions for the app. If the internet is down,
     the app falls back to the cached CSV instead of crashing.

Data licence: Open-Meteo data is CC BY 4.0. Credit: "Weather data by Open-Meteo.com".
The historical values are reanalysis (ERA5-based) for the site's coordinates,
not readings from a sensor on the site - we say so in the document.
"""
import json
import urllib.request
import urllib.parse
from pathlib import Path

import pandas as pd

from . import site_config as cfg

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ["temperature_2m", "precipitation", "shortwave_radiation", "cloud_cover"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WEATHER_CSV = DATA_DIR / "weather_toronto_hourly.csv"


def _get_json(url: str, params: dict, timeout: float = 30.0) -> dict:
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": "SurgeSense-student-project"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_history(start: str = cfg.BUILD_START, end: str = cfg.BUILD_END,
                  out_path: Path = WEATHER_CSV) -> pd.DataFrame:
    """Download hourly history from Open-Meteo and save it. Raises on failure."""
    params = {
        "latitude": cfg.LATITUDE,
        "longitude": cfg.LONGITUDE,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": cfg.TIMEZONE,
    }
    data = _get_json(ARCHIVE_URL, params, timeout=60.0)
    hourly = data["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
    for v in HOURLY_VARS:
        df[v] = hourly[v]
    df = clean_weather(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning steps (documented in the three-page document):
    - sort by time and drop duplicate hours
    - fill short gaps (<= 3 hours) by linear interpolation
    - anything still missing: temperature -> daily mean, rain/radiation -> 0
    - clip impossible values (negative rain or radiation)"""
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    for v in HOURLY_VARS:
        df[v] = pd.to_numeric(df[v], errors="coerce")
        df[v] = df[v].interpolate(limit=3, limit_direction="both")
    day = df["time"].dt.date
    df["temperature_2m"] = df["temperature_2m"].fillna(df.groupby(day)["temperature_2m"].transform("mean"))
    df["temperature_2m"] = df["temperature_2m"].fillna(df["temperature_2m"].mean())
    for v in ["precipitation", "shortwave_radiation", "cloud_cover"]:
        df[v] = df[v].fillna(0.0).clip(lower=0.0)
    return df


def load_history(path: Path = WEATHER_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"])
    return clean_weather(df)


def _same_week_from_history(now: pd.Timestamp):
    """Offline fallback: the 7 days up to this date and hour in the most recent
    year of the cached history (e.g. 21-28 Nov 2025 if today is 28 Nov)."""
    hist = load_history()
    for years_back in range(0, 4):
        try:
            end = now.replace(year=now.year - years_back, minute=0, second=0, microsecond=0)
        except ValueError:            # 29 Feb
            continue
        win = hist[(hist["time"] > end - pd.Timedelta(days=7)) & (hist["time"] <= end)]
        if len(win) >= 24 * 6:
            return win, end
    return None, None


def fetch_current(timeout: float = 8.0) -> dict:
    """Current conditions + the last 7 days of hourly sunshine, for the app.
    'source' is 'live' if the API answered, otherwise 'cached' (from the history
    CSV: same month/hour, and the same week in the most recent year) or 'default'.
    NEVER raises - the app must not crash without internet."""
    err = ""
    try:
        params = {
            "latitude": cfg.LATITUDE,
            "longitude": cfg.LONGITUDE,
            "current": "temperature_2m,precipitation,shortwave_radiation,cloud_cover",
            "hourly": "precipitation,shortwave_radiation",
            "past_days": 7,
            "forecast_days": 1,
            "timezone": cfg.TIMEZONE,
        }
        data = _get_json(FORECAST_URL, params, timeout=timeout)
        cur = data["current"]
        now = pd.Timestamp(cur.get("time")) if cur.get("time") else pd.Timestamp.now()
        hourly = pd.DataFrame({"time": pd.to_datetime(data["hourly"]["time"]),
                               "shortwave_radiation": data["hourly"]["shortwave_radiation"],
                               "precipitation": data["hourly"]["precipitation"]})
        hourly = hourly[hourly["time"] <= now].fillna(0.0).reset_index(drop=True)
        rain_24h = float(hourly[hourly["time"] > now - pd.Timedelta(hours=24)]["precipitation"].sum())
        return {
            "source": "live", "time": str(cur.get("time", "")),
            "temp_c": float(cur["temperature_2m"]),
            "radiation_wm2": float(cur.get("shortwave_radiation") or 0.0),
            "cloud_cover": float(cur.get("cloud_cover") or 0.0),
            "rain_24h_mm": rain_24h, "recent": hourly[["time", "shortwave_radiation"]],
            "recent_label": "the last 7 days of real sunshine (Open-Meteo, live)", "error": "",
        }
    except Exception as exc:  # no internet, API down, unexpected JSON ...
        err = f"{type(exc).__name__}: {exc}"
    # Fallback 1: typical conditions from the cached history for this month & hour
    try:
        now = pd.Timestamp.now()
        hist = load_history()
        same = hist[(hist["time"].dt.month == now.month) & (hist["time"].dt.hour == now.hour)]
        week, end = _same_week_from_history(now)
        if len(same):
            return {
                "source": "cached",
                "time": f"typical {now:%B} {now.hour:02d}:00 from cached history",
                "temp_c": float(same["temperature_2m"].median()),
                "radiation_wm2": float(same["shortwave_radiation"].median()),
                "cloud_cover": float(same["cloud_cover"].median()),
                "rain_24h_mm": 0.0,
                "recent": None if week is None else week[["time", "shortwave_radiation"]].reset_index(drop=True),
                "recent_label": "" if week is None else
                f"the same week in {end.year} (cached Open-Meteo history - offline)",
                "error": err,
            }
    except Exception:
        pass
    # Fallback 2: a mild default so the app still works
    return {"source": "default", "time": "no weather available", "temp_c": 10.0,
            "radiation_wm2": 200.0, "cloud_cover": 50.0, "rain_24h_mm": 0.0,
            "recent": None, "recent_label": "", "error": err}
