"""
battery.py - estimates the battery's charge right now from REAL recent sunshine.

The site's battery is charged only by spare solar (brief), so a run of grey
days leaves it nearly flat and a sunny spell fills it. We replay the last
7 days of real hourly sunshine from Open-Meteo through the SAME battery
equations the simulator uses (simulator.py, hour-by-hour state update):

    solar_kw  = sunshine / 1000 x panel kWp x performance ratio x dust
    charge    = (1 - share used directly by loads) x solar_kw x 92 % efficiency
    discharge = 4 kW from 17:00-22:00 (office + lights), 0.2 kW otherwise
    charge %  = clipped between 5 % and 100 %

Starting 7 days back at 50 % and replaying a whole week means the starting
guess hardly matters by today. The result pre-fills the battery slider; the
user can still override it with a real reading.
"""
import pandas as pd

from . import site_config as cfg

TYPICAL_DUST = 0.90        # panels never cleaned (brief) - simulator's dust factor sits around 0.85-0.95
TYPICAL_TRAILER_OK = 0.95  # mobile trailer is occasionally shaded by the structure


def solar_kw_from_sunshine(radiation_wm2: float) -> float:
    kwp = cfg.ROOF_KWP + cfg.TRAILER_KWP * TYPICAL_TRAILER_OK
    return max(0.0, radiation_wm2) / 1000.0 * kwp * cfg.PERFORMANCE_RATIO * TYPICAL_DUST


def estimate_soc(hourly: pd.DataFrame, start_soc: float = 50.0) -> dict:
    """hourly: DataFrame with columns time, shortwave_radiation (oldest first, up to now)."""
    soc, trace = start_soc, []
    for t, rad in zip(hourly["time"], hourly["shortwave_radiation"]):
        solar = solar_kw_from_sunshine(float(rad or 0.0))
        charge = (1.0 - cfg.SOLAR_DIRECT_USE) * solar * 0.92
        discharge = cfg.EVENING_DISCHARGE_KW if 17 <= pd.Timestamp(t).hour < 22 else 0.2
        soc = min(100.0, max(5.0, soc + (charge - discharge) / cfg.BATTERY_KWH * 100.0))
        trace.append(soc)
    daily_sun = hourly.assign(day=pd.to_datetime(hourly["time"]).dt.date) \
                      .groupby("day")["shortwave_radiation"].sum() / 1000.0     # kWh per m2 per day
    return {"soc": soc, "trace": trace, "daily_sun_kwh_m2": daily_sun.round(2).to_dict()}
