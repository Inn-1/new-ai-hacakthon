"""
simulator.py - the "modelled site" half of the hybrid dataset.

REAL weather (Open-Meteo) drives a SIMULATED construction site, second by
second through each working day:

  * real temperature  -> heating load, drying room
  * real rain         -> dewatering pumps switching themselves on, panels washed
  * real radiation    -> solar output -> battery charge -> how much the battery
                         can help the generator during a surge; floodlights

For every motor START we work out whether the generator would trip. That
"truth" uses things the model is NEVER shown (hidden factors), so the model
cannot just learn our formula back (the trap the brief warns about):

  hidden: engine condition between services, how heavily the crane is loaded
  when it starts, motor-to-motor variation, whether the battery inverter
  actually responded, the site's real temperature vs the reanalysis value,
  random dip noise, and a compressor fault that only happens in the test months.

  logged (what the model sees): which machines are running, the generator load
  meter (noisy), time since the last startup and what it was, battery %, solar
  output, temperature, hour, light-load hours in the last week, hours since
  service, rain in the last 24 h.

Two kinds of rows are produced:
  as_is   - every startup the site makes under its current habits
  what_if - "what if I started machine X right now?" questions asked at random
            moments. These give the model enough risky examples to learn from,
            because real trips are rare (4 in 7 months).

Finally calibrate() picks the generator's transient capability so that the
as_is routine trips 4 times in months 1-7 - the one number in the brief.
This is scenario-rate calibration, NOT validation against real trips. Everything is seeded, so the same weather file always gives the same data.
"""
import math

import numpy as np
import pandas as pd

from . import site_config as cfg

WHAT_IFS_PER_WORKDAY = 100
LAST_START_CAP_S = 600.0          # "no recent start" is recorded as 600 s
RESIDUAL_WINDOW_S = 30.0          # surges older than this have died away
PROPOSE_WEIGHTS = {"tower_crane": 4.0, "concrete_pump": 2.0, "compressor": 3.0, "hoist": 2.0,
                   "dewater_1": 1.0, "dewater_2": 1.0, "welder": 1.0, "workshop": 1.0}
# Deliberately injected, never-seen-in-training fault (used to test failure):
# in build month 17, days 6-20, the compressor's unloader valve sticks so it
# starts against full tank pressure and draws ~25 % more starting current.
COMPRESSOR_FAULT_MONTH = 17
COMPRESSOR_FAULT_DAYS = range(6, 21)
COMPRESSOR_FAULT_MULT = 1.25
# Hidden: share of nameplate running load actually drawn while a machine runs.
# A tower crane only draws heavily while lifting; most of a session it hovers.
LOAD_FACTOR_RANGE = {"tower_crane": (0.30, 0.80), "concrete_pump": (0.60, 0.95), "compressor": (0.70, 1.00),
                     "hoist": (0.50, 0.90), "dewater_1": (0.70, 1.00), "dewater_2": (0.70, 1.00),
                     "welder": (0.30, 0.80), "workshop": (0.30, 0.80)}


# ---------------------------------------------------------------------------
# Hourly weather -> hourly site conditions
# ---------------------------------------------------------------------------
def build_month_of(ts: pd.Timestamp) -> int:
    start = pd.Timestamp(cfg.BUILD_START)
    return (ts.year - start.year) * 12 + (ts.month - start.month) + 1


def prepare_hourly(weather: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    w = weather.copy()
    w = w[(w["time"] >= cfg.BUILD_START) & (w["time"] < pd.Timestamp(cfg.BUILD_END) + pd.Timedelta(days=1))]
    w = w.reset_index(drop=True)
    w["date"] = w["time"].dt.normalize()
    w["hour"] = w["time"].dt.hour
    w["build_month"] = [build_month_of(t) for t in w["time"]]
    w["is_workday"] = w["time"].dt.dayofweek < 5
    w["rain_24h_mm"] = w["precipitation"].rolling(24, min_periods=1).sum().shift(1).fillna(0.0)

    # Dust on the panels: builds up on dry days, washed off by heavy rain.
    daily_rain = w.groupby("date")["precipitation"].sum()
    dust, dust_by_day = 1.0, {}
    for day, rain in daily_rain.items():
        if rain > cfg.RAIN_CLEANS_MM:
            dust = 1.0 - (1.0 - dust) * 0.2          # rain removes ~80 % of the dust
        elif rain < 1.0:
            dust = max(cfg.DUST_FLOOR, dust - cfg.DUST_LOSS_PER_DRY_DAY)
        dust_by_day[day] = dust
    w["dust_factor"] = w["date"].map(dust_by_day)

    # Trailer shading by the growing structure (random per day, worse each month)
    days = w["date"].unique()
    shade_draw = dict(zip(days, rng.random(len(days))))
    shade_p = np.minimum(0.6, cfg.TRAILER_SHADED_FRACTION_PER_MONTH * w["build_month"])
    trailer_ok = np.where(w["date"].map(shade_draw) < shade_p, 0.35, 1.0)
    roof_on = (w["build_month"] >= 2).astype(float)          # brief: rooftop installed month 2
    kwp = cfg.ROOF_KWP * roof_on + cfg.TRAILER_KWP * trailer_ok
    w["solar_kw"] = w["shortwave_radiation"] / 1000.0 * kwp * cfg.PERFORMANCE_RATIO * w["dust_factor"]
    # Hidden: the site's real temperature differs from the reanalysis grid value
    temp_offset = dict(zip(days, rng.normal(0.0, 1.5, len(days))))
    w["site_temp_c"] = w["temperature_2m"] + w["date"].map(temp_offset)
    return w


# ---------------------------------------------------------------------------
# One working day of machine activity -> list of run intervals
# ---------------------------------------------------------------------------
def _h(hours: float) -> float:
    return hours * 3600.0


def _cycle(rng, t0, t1, mean_off_s, run_lo_s, run_hi_s, skip_lunch=True):
    """Machine that switches on and off repeatedly between t0 and t1."""
    out, t = [], t0
    while t < t1:
        run = rng.uniform(run_lo_s, run_hi_s)
        if skip_lunch and _h(cfg.LUNCH_START_H) <= t < _h(cfg.LUNCH_END_H):
            t = _h(cfg.LUNCH_END_H) + rng.uniform(0, 300)
            continue
        out.append((t, min(t + run, t1)))
        t = t + run + rng.exponential(mean_off_s) + 20.0
    return out


def day_intervals(rng, wet: bool, steel_day: bool, pour_day: bool):
    """Return {machine: [(start_s, end_s), ...]} for one working day."""
    morning = _h(cfg.WORK_START_H)
    end = _h(cfg.WORK_END_H)
    iv = {m: [] for m in cfg.MACHINE_NAMES}

    # Tower crane: switched on in the 07:00 rush, off at breaks, a few short stops.
    sessions = [(morning + rng.uniform(0, 900), _h(10.0)),
                (_h(10.25) + rng.uniform(0, 240), _h(cfg.LUNCH_START_H)),
                (_h(cfg.LUNCH_END_H) + rng.uniform(0, 300), _h(15.0)),
                (_h(15.25) + rng.uniform(0, 240), end)]
    for s, e in sessions:
        t = s
        for _ in range(rng.poisson(0.6)):              # operator stops for a few minutes
            stop = rng.uniform(t + 600, e - 600) if e - t > 1500 else None
            if stop is None:
                break
            iv["tower_crane"].append((t, stop))
            t = stop + rng.uniform(120, 300)
        iv["tower_crane"].append((t, e))

    # Compressor: a pressure switch starts it automatically, all day (incl. lunch)
    iv["compressor"] = _cycle(rng, morning + rng.uniform(0, 900), end, 540, 120, 480, skip_lunch=False)
    # Hoist: short lifts all day
    iv["hoist"] = _cycle(rng, morning + rng.uniform(0, 900), end, 900, 120, 300)
    # Workshop tools: a few sessions
    iv["workshop"] = _cycle(rng, morning + rng.uniform(0, 900), end, 4000, 600, 2400)
    if steel_day:
        iv["welder"] = _cycle(rng, morning + rng.uniform(0, 1800), end, 3600, 900, 2700)
    if wet:                                            # float switches, nobody decides
        iv["dewater_1"] = _cycle(rng, morning + rng.uniform(0, 600), end, 1200, 300, 700, skip_lunch=False)
        iv["dewater_2"] = _cycle(rng, morning + rng.uniform(0, 1200), end, 1200, 300, 700, skip_lunch=False)
    if pour_day:                                       # pump starts, sometimes restarts after a blockage
        t = _h(8.0) + rng.uniform(0, _h(2.0))
        finish = min(end, t + rng.uniform(_h(3.0), _h(5.0)))
        for _ in range(rng.integers(0, 3)):
            stop = rng.uniform(t + 1200, finish - 1200) if finish - t > 3000 else None
            if stop is None:
                break
            iv["concrete_pump"].append((t, stop))
            t = stop + rng.uniform(120, 600)
        iv["concrete_pump"].append((t, finish))
    return iv


# ---------------------------------------------------------------------------
# The hidden "truth": does this startup trip the generator?
# ---------------------------------------------------------------------------
def battery_support_kva(soc: float) -> float:
    frac = (soc - cfg.SOC_NO_HELP) / (cfg.SOC_FULL_HELP - cfg.SOC_NO_HELP)
    return cfg.INVERTER_SURGE_KVA * min(1.0, max(0.0, frac))


def actual_start_kva(rng, machine: str, fault_active: bool) -> float:
    m = cfg.MACHINES[machine]
    kva = m["run_kva"] * m["start_mult"] * rng.lognormal(0.0, 0.08)    # motor-to-motor variation
    if machine == "tower_crane":
        kva *= rng.uniform(0.85, 1.25)                                  # heavy or light lift
    if machine == "compressor" and fault_active:
        kva *= COMPRESSOR_FAULT_MULT
    return kva


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------
def simulate(weather: pd.DataFrame, seed: int = 7, what_ifs_per_day: int = WHAT_IFS_PER_WORKDAY):
    """Returns (scenarios DataFrame, hourly site log DataFrame)."""
    rng = np.random.default_rng(seed)
    hourly = prepare_hourly(weather, rng)
    rows, hourly_log = [], []

    soc, health, hours_since_service = 60.0, 1.0, 0.0
    light_hist = []                    # light-load flag for each past hour (rolling 168 h)

    for day, day_df in hourly.groupby("date", sort=True):
        day_df = day_df.sort_values("hour")
        workday = bool(day_df["is_workday"].iloc[0])
        bmonth = int(day_df["build_month"].iloc[0])
        rain_24h_morning = float(day_df[day_df["hour"] == 7]["rain_24h_mm"].iloc[0]) if (day_df["hour"] == 7).any() else 0.0
        wet = rain_24h_morning > 3.0
        steel_day = rng.random() < 0.6
        pour_day = workday and rng.random() < 0.30
        fault_today = (bmonth == COMPRESSOR_FAULT_MONTH and day.day in COMPRESSOR_FAULT_DAYS)
        gen_charges_tonight = rng.random() < cfg.GEN_CHARGES_BATTERY_PROB

        iv = day_intervals(rng, wet, steel_day, pour_day) if workday else {m: [] for m in cfg.MACHINE_NAMES}
        # Hidden load factor per run: motors rarely run exactly at nameplate load
        lf = {m: [rng.uniform(*LOAD_FACTOR_RANGE[m]) for _ in iv[m]] for m in iv}

        # Average motor kVA in each hour (for the generator log, health and SoC)
        motor_kva_hour = np.zeros(24)
        for m, lst in iv.items():
            for (s, e), f in zip(lst, lf[m]):
                for h in range(int(s // 3600), int(min(e, 86399) // 3600) + 1):
                    ov = min(e, (h + 1) * 3600) - max(s, h * 3600)
                    if ov > 0:
                        motor_kva_hour[h] += cfg.MACHINES[m]["run_kva"] * f * ov / 3600.0

        # ---- hour-by-hour state (start-of-hour values are used for events) ----
        state = {}
        for _, r in day_df.iterrows():
            h = int(r["hour"])
            if day.dayofweek == 0 and h == 6 and hours_since_service >= 24 * cfg.SERVICE_INTERVAL_DAYS:
                health, hours_since_service = 1.0, 0.0          # service: first Monday 06:00 after 4 weeks
            bg = cfg.background_kva(h + 0.5, r["site_temp_c"], r["shortwave_radiation"], bmonth, workday)
            gen_kva = max(0.3 * bg, bg + motor_kva_hour[h] - cfg.SOLAR_DIRECT_USE * r["solar_kw"] / cfg.GEN_POWER_FACTOR)
            state[h] = {"soc": soc, "health": health, "hss": hours_since_service,
                        "light7d": float(sum(light_hist[-168:])), "bg_temp": r["site_temp_c"],
                        "temp_obs": r["temperature_2m"], "rad": r["shortwave_radiation"],
                        "solar_kw": r["solar_kw"], "rain24": r["rain_24h_mm"]}
            hourly_log.append({"time": r["time"], "build_month": bmonth, "gen_load_kva": gen_kva,
                               "load_pct": gen_kva / cfg.GEN_RATED_KVA, "soc": soc, "true_health": health,
                               "solar_kw": r["solar_kw"], "temp_c": r["temperature_2m"],
                               "light_load_hours_7d": state[h]["light7d"]})
            # update for next hour
            pct = gen_kva / cfg.GEN_RATED_KVA
            light = pct < cfg.LIGHT_LOAD_FRACTION
            light_hist.append(1 if light else 0)
            if light:
                health -= cfg.HEALTH_LOSS_PER_LIGHT_HOUR
            elif pct > cfg.HEAVY_LOAD_FRACTION:
                health += cfg.HEALTH_GAIN_PER_HEAVY_HOUR
            health = min(1.0, max(cfg.HEALTH_FLOOR, health))
            hours_since_service += 1.0
            charge = (1.0 - cfg.SOLAR_DIRECT_USE) * r["solar_kw"] * 0.92
            discharge = cfg.EVENING_DISCHARGE_KW if 17 <= h < 22 else 0.2
            soc = min(100.0, max(5.0, soc + (charge - discharge) / cfg.BATTERY_KWH * 100.0))
            if h == 22 and gen_charges_tonight:
                soc = max(soc, 80.0)
        if len(light_hist) > 400:
            light_hist = light_hist[-200:]
        if not workday:
            continue

        # ---- all starts of the day, in time order ----
        starts = sorted((s, m, i) for m, lst in iv.items() for i, (s, e) in enumerate(lst))
        start_kva_of = {(m, i): actual_start_kva(rng, m, fault_today) for (s, m, i) in starts}

        def running_at(t, exclude):
            run, kva = [], 0.0
            for m, lst in iv.items():
                if m == exclude:
                    continue
                for i, (s, e) in enumerate(lst):
                    if s < t < e:
                        run.append(m)
                        kva += cfg.MACHINES[m]["run_kva"] * lf[m][i]
                        break
            return run, kva

        def residual_at(t, extra=()):
            res = 0.0
            for (s, m, i) in starts:
                if s >= t:
                    break
                dt = t - s
                if dt < RESIDUAL_WINDOW_S:
                    excess = start_kva_of[(m, i)] - cfg.MACHINES[m]["run_kva"]
                    res += max(0.0, excess) * math.exp(-dt / cfg.MACHINES[m]["tau_s"])
            for m, dt, kva in extra:          # what-if: machines that started moments ago
                res += max(0.0, kva - cfg.MACHINES[m]["run_kva"]) * math.exp(-dt / cfg.MACHINES[m]["tau_s"])
            return res

        def last_start_before(t):
            prev = [(s, m) for (s, m, i) in starts if s < t]
            if not prev:
                return "none", LAST_START_CAP_S
            s, m = prev[-1]
            return m, min(LAST_START_CAP_S, t - s)

        def make_row(t, proposed, surge, source, extra=()):
            h = min(23, int(t // 3600))
            st = state[h]
            running, motor_kva = running_at(t, proposed)
            bg = cfg.background_kva(t / 3600.0, st["bg_temp"], st["rad"], bmonth, True)
            existing = max(0.3 * bg, bg + motor_kva - cfg.SOLAR_DIRECT_USE * st["solar_kw"] / cfg.GEN_POWER_FACTOR)
            residual = residual_at(t, extra)
            last_m, dt = last_start_before(t)
            for m, d, _k in extra:            # the most recent start is what the log shows
                if d < dt:
                    last_m, dt = m, d
            responds = rng.random() < cfg.INVERTER_RESPONDS_PROB
            batt = battery_support_kva(st["soc"]) * (1.0 if responds else 0.0)
            hd = st["health"]                         # engine condition (hidden)
            eps = rng.normal(0.0, 0.03)
            demand = existing + surge + residual
            overload = (existing + cfg.MACHINES[proposed]["run_kva"]) > cfg.OVERLOAD_TRIP_FRACTION * cfg.GEN_RATED_KVA
            k_crit = (demand / (1.0 + eps) - batt) / hd
            soc_obs = st["soc"] + rng.normal(0.0, 3.0)
            if rng.random() < 0.05:
                soc_obs = np.nan                                     # missing battery reading
            row = {
                "time": day + pd.Timedelta(seconds=float(t)), "build_month": bmonth, "source": source,
                "proposed": proposed,
                "measured_load_kva": existing * (1.0 + rng.normal(0.0, 0.04)),
                "n_motors_running": len(running),
                "secs_since_last_start": float(dt), "last_start": last_m,
                "battery_soc": float(np.clip(soc_obs, 0, 100)) if not np.isnan(soc_obs) else np.nan,
                "solar_kw": max(0.0, st["solar_kw"] * (1.0 + rng.normal(0.0, 0.05))),
                "temp_c": st["temp_obs"], "hour": t / 3600.0,
                "light_load_hours_7d": st["light7d"], "hours_since_service": st["hss"],
                "rain_24h_mm": st["rain24"],
                # ---- hidden truth: NEVER used as model inputs ----
                "true_health": st["health"], "true_existing_kva": existing, "true_surge_kva": surge,
                "true_residual_kva": residual, "true_battery_kva": batt, "true_hd": hd,
                "true_demand_kva": demand, "k_crit": k_crit, "overload": overload,
                "compressor_fault": bool(fault_today and proposed == "compressor"),
            }
            for m in cfg.MACHINE_NAMES:
                row[f"run_{m}"] = int(m in running)
            return row

        # As-is: every startup the site actually makes
        for (s, m, i) in starts:
            rows.append(make_row(s, m, start_kva_of[(m, i)], "as_is"))

        # What-if questions. Foremen ask "can I start it?" mostly when the site
        # is busy, so half the questions fall in the 07:00 rush or the 12:30
        # restart after lunch; the rest at random times in the shift.
        t_lo, t_hi = _h(cfg.WORK_START_H), _h(cfg.WORK_END_H)
        for _ in range(what_ifs_per_day):
            u = rng.random()
            if u < 0.30:
                t = _h(cfg.WORK_START_H) + rng.uniform(300, 1500)
            elif u < 0.50:
                t = _h(cfg.LUNCH_END_H) + rng.uniform(60, 900)
            else:
                t = rng.uniform(t_lo, t_hi)
            running, _ = running_at(t, None)
            options = [m for m in cfg.MACHINE_NAMES if m not in running]
            if not options:
                continue
            wts = np.array([PROPOSE_WEIGHTS[m] for m in options])
            proposed = options[rng.choice(len(options), p=wts / wts.sum())]
            extra = []
            if running and rng.random() < 0.80:                       # something started moments ago
                rw = np.array([PROPOSE_WEIGHTS[m] for m in running])
                picks = rng.choice(len(running), size=min(len(running), 2), replace=False, p=rw / rw.sum())
                dt = float(min(300.0, 0.5 + rng.exponential(5.0)))
                extra.append((running[picks[0]], dt, actual_start_kva(rng, running[picks[0]], fault_today)))
                if len(picks) > 1 and rng.random() < 0.35:            # ...and another one just before it
                    dt2 = dt + float(rng.exponential(6.0))
                    extra.append((running[picks[1]], dt2, actual_start_kva(rng, running[picks[1]], fault_today)))
            rows.append(make_row(t, proposed, actual_start_kva(rng, proposed, fault_today), "what_if", extra))

    df = pd.DataFrame(rows)
    return df, pd.DataFrame(hourly_log)


def calibrate(df: pd.DataFrame, target_trips: int = 4, months=range(1, 8)):
    """Choose the generator's transient capability K so that the site's normal
    routine (as_is rows) in months 1-7 trips exactly `target_trips` times.
    A start trips when K < k_crit (or on steady overload), so K sits halfway
    between the 4th and 5th most demanding as-is startups."""
    base = df[(df["source"] == "as_is") & (df["build_month"].isin(months))]
    n_overload = int(base["overload"].sum())
    need = max(0, target_trips - n_overload)
    kc = np.sort(base.loc[~base["overload"], "k_crit"].to_numpy())[::-1]
    if need == 0:
        k = float(kc[0] + 1.0)
    else:
        k = float((kc[need - 1] + kc[need]) / 2.0)
    return k


def label(df: pd.DataFrame, k: float) -> pd.DataFrame:
    df = df.copy()
    df["true_capacity_kva"] = k * df["true_hd"] + df["true_battery_kva"]
    df["trip"] = (df["overload"] | (df["k_crit"] > k)).astype(int)
    return df
