"""
SurgeSense - "Can I start it?" generator-trip advisor for an off-grid construction site.

Run:  streamlit run app.py

Main path (judges: start here): tab 1 "Can I start it?"
Everything the model decides goes through src/advisor.py and src/planner.py.
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import site_config as cfg                      # noqa: E402
from src import weather, advisor, planner, request_parser, battery as battery_est   # noqa: E402
from src.features import scenario_row                   # noqa: E402
from src.predictor import Predictor                     # noqa: E402

try:
    import altair as alt
except Exception:          # altair ships with streamlit, but never crash if it doesn't
    alt = None

st.set_page_config(page_title="SurgeSense", page_icon="⚡", layout="wide")
LABEL = {m: cfg.MACHINES[m]["label"] for m in cfg.MACHINE_NAMES}
ALL = cfg.MACHINE_NAMES


def name(m):
    return "nothing recently" if m in (None, "none") else LABEL.get(m, m)


def rerun():
    (getattr(st, "rerun", None) or getattr(st, "experimental_rerun"))()


# ---------------------------------------------------------------------------
# Loading (cached so the app stays fast)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_predictor():
    return Predictor()


@st.cache_data(ttl=600, show_spinner=False)
def load_weather_now():
    # returns current conditions AND the last 7 days of hourly sunshine (for the battery estimate)
    return weather.fetch_current()


@st.cache_data
def load_json(path: str):
    p = ROOT / path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


@st.cache_data
def load_hourly_log():
    p = ROOT / "data" / "site_hourly_log.csv.gz"
    if not p.exists():
        return None
    try:
        return pd.read_csv(p, parse_dates=["time"])
    except Exception:
        return None


def pct(x):
    return f"{100 * x:.1f}%"


pred = load_predictor()

st.title("⚡ SurgeSense")
st.caption("Will starting this machine trip the site generator? A trained model answers, "
           "and suggests what to do instead.")

if not pred.ok:
    st.error(pred.error)
    st.write("The app needs a trained model. You can train it here (about 1-2 minutes; "
             "needs internet the first time to download the weather).")
    if st.button("Train the model now"):
        with st.spinner("Running the pipeline..."):
            res = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py")], cwd=ROOT,
                                 capture_output=True, text=True)
        st.code((res.stdout or "") + (res.stderr or ""))
        if res.returncode == 0:
            st.cache_resource.clear()
            st.cache_data.clear()
            rerun()
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: site conditions right now
# ---------------------------------------------------------------------------
wx = load_weather_now()
with st.sidebar:
    st.header("Site conditions now")
    if wx["source"] == "live":
        st.success(f"Live weather (Open-Meteo), Toronto: {wx['temp_c']:.1f} °C, "
                   f"sun {wx['radiation_wm2']:.0f} W/m²")
    elif wx["source"] == "cached":
        st.warning("Offline - live weather unavailable. Using typical conditions from the cached "
                   "weather history. You can adjust them below.")
    else:
        st.error("No weather available - using defaults. Adjust them below.")

    now = datetime.now()
    default_hour = now.hour + now.minute / 60 if cfg.WORK_START_H <= now.hour + now.minute / 60 <= cfg.WORK_END_H else 8.0
    hour = st.slider("Time of day (hour)", float(cfg.WORK_START_H), float(cfg.WORK_END_H),
                     float(round(default_hour * 4) / 4), 0.25)
    temp_c = st.number_input("Temperature (°C)", -35.0, 45.0, float(round(wx["temp_c"], 1)), 0.5)
    radiation = st.number_input("Sunshine (W/m²)", 0.0, 1100.0, float(round(wx["radiation_wm2"])), 10.0)
    est_solar = radiation / 1000 * (cfg.ROOF_KWP + cfg.TRAILER_KWP) * cfg.PERFORMANCE_RATIO * 0.9
    solar_kw = st.number_input("Solar output (kW)", 0.0, 20.0, float(round(est_solar, 1)), 0.1,
                               help="Estimated from the sunshine figure; type the inverter reading if you have it.")
    est = None
    if wx.get("recent") is not None and len(wx["recent"]) > 24:
        try:
            est = battery_est.estimate_soc(wx["recent"])
        except Exception:
            est = None
    battery_missing = st.checkbox("Battery reading not available")
    battery = None if battery_missing else st.slider(
        "Battery charge (%)", 0, 100, int(round(est["soc"])) if est else 10,
        help="Pre-filled from recent real sunshine. Move it if you have a reading from the battery display.")
    if est and not battery_missing:
        st.caption(f"🔋 Estimated **{est['soc']:.0f}%** from {wx['recent_label']}: the battery is only "
                   f"charged by spare solar, so grey days leave it flat. Move the slider if you have a real reading.")
        with st.expander("How was the battery estimated?"):
            daily = pd.Series(est["daily_sun_kwh_m2"], name="sunshine (kWh/m² per day)")
            daily.index = [str(d) for d in daily.index]
            st.bar_chart(daily)
            st.caption("Each hour of real sunshine is turned into solar power and replayed through the same "
                       "battery equations the simulator uses (src/battery.py), starting 7 days ago.")
    elif not est:
        st.caption("No recent sunshine data available - set the battery level yourself.")
    rain_24h = st.number_input("Rain in the last 24 h (mm)", 0.0, 100.0, float(round(wx["rain_24h_mm"], 1)), 0.5)
    st.subheader("Generator log")
    hss = st.slider("Hours since last service", 0, 900, 500,
                    help="From the generator's hour meter.")
    light7 = st.slider("Hours below 30 % load in the last 7 days", 0, 168, 140,
                       help="From the generator load log. Long light-load running (wet stacking) is bad for the engine; nights and weekends of idling count here.")
    st.divider()
    st.caption("Decision-support prototype trained on a simulated site driven by real weather. "
               "It does not replace generator protection or a qualified electrician.")

common = dict(battery_soc=battery, solar_kw=solar_kw, temp_c=temp_c, hour=hour,
              light_load_hours_7d=light7, hours_since_service=hss, rain_24h_mm=rain_24h,
              radiation_wm2=radiation)


def show_verdict(res):
    p, lo, hi = res["risk"], res["low"], res["high"]
    spread = f"(the model's trees range {pct(lo)} - {pct(hi)})" if hi - lo > 0.005 else "(the model's trees agree)"
    text = f"Trip risk {pct(p)}  {spread}"
    if res["verdict"] == "GO":
        st.success(f"✅ GO - safe to start.  {text}")
    elif res["verdict"] == "WAIT":
        st.warning(f"⚠️ WAIT - risky right now.  {text}")
    else:
        st.error(f"⛔ STOP - high chance of tripping the generator.  {text}")
    st.caption(f"The model warns at {pct(res['threshold'])} or above. That threshold was chosen on held-out "
               f"months to cut downtime, counting a missed trip as 60 min and a false alarm as 2 min.")
    if res["out_of_range"]:
        st.info("🔎 Outside training experience: " + "; ".join(res["out_of_range"])
                + ". Treat this prediction with extra caution.")


def show_recommendations(res, proposed):
    if res["verdict"] == "GO":
        return
    st.markdown("**What to do instead** (each option re-checked by the model):")
    shown = False
    if res["wait_s"] is not None:
        st.write(f"• **Wait {res['wait_s']} seconds**, then start the {name(proposed).lower()} "
                 f"(risk drops to {pct(res['wait_risk'])}).")
        shown = True
    safe_off = [d for d in res["switch_off"] if d["risk"] < res["threshold"]]
    if safe_off:
        best = safe_off[0]
        st.write(f"• Or **switch off the {name(best['machine']).lower()} first** "
                 f"(risk drops to {pct(best['risk'])}).")
        shown = True
    if not shown:
        st.write("• Neither waiting 5 minutes nor switching off one machine gets the risk under the threshold. "
                 "Hold this start and ask the site manager - check the battery and the generator first.")


# ---------------------------------------------------------------------------
def intro(what: str, requirement: str):
    st.info(f"**What this tab is for:** {what}  \n**Brief requirement:** {requirement}")


tabs = st.tabs(["1 · Can I start it?", "2 · Plan the morning", "3 · Which months are risky?",
                "4 · The data", "5 · How good is the model?", "6 · Ask in words (optional AI)"])

# ---- Tab 1: main path ------------------------------------------------------
with tabs[0]:
    intro("before switching a machine on, ask the trained model whether it will trip the generator. It answers "
          "GO / WAIT / STOP, and if it's risky it asks itself again to find a safer option (wait, or switch "
          "something off first). Judges: this is the main path.",
          "#5 The model drives the product · #7 An interface someone else can use")
    c1, c2 = st.columns(2)
    with c1:
        running = st.multiselect("Machines already running", ALL, default=["tower_crane", "hoist", "welder"],
                                 format_func=name, key="t1_running")
        options = [m for m in ALL if m not in running] or ALL
        proposed = st.selectbox("Machine you want to start", options, format_func=name, key="t1_proposed",
                                index=options.index("compressor") if "compressor" in options else 0)
    with c2:
        last = st.selectbox("Last machine that started", ["none"] + ALL, format_func=name, key="t1_last",
                            index=(ALL.index(running[-1]) + 1) if running else 0)
        secs = st.slider("Seconds since it started", 0, 600, 600 if last == "none" else 2, key="t1_secs",
                         disabled=(last == "none"))
        use_meter = st.checkbox("I have a generator meter reading", key="t1_meter")
        meter = st.number_input("Generator load now (kVA)", 0.0, 120.0, 35.0, 1.0, key="t1_meter_v") \
            if use_meter else None

    inp = dict(common, running=running, proposed=proposed, last_start=last,
               secs_since_last_start=(600 if last == "none" else secs), measured_load_kva=meter)
    res = advisor.advise(pred, inp)
    show_verdict(res)
    show_recommendations(res, proposed)

    st.divider()
    a, b = st.columns(2)
    with a:
        st.markdown("**Why? What is pushing the risk up**")
        expl = advisor.explain(pred, inp, res["risk"])
        ex = pd.DataFrame([{"If...": e["change"], "risk would be": pct(e["risk"]),
                            "change": f"{100 * e['delta']:+.1f} pts"} for e in expl])
        st.dataframe(ex, hide_index=True, use_container_width=True)
        st.caption("Each row asks the model the same question with one thing changed.")
    with b:
        st.markdown("**What the simple rules would have said**")
        r = res["rules"]
        st.write(f"• Spec-sheet rule (load + starting kVA = {r['spec_rule_kva']:.0f} kVA, limit "
                 f"{r['spec_rule_limit']:.0f}): **{'WARN' if r['spec_rule_warns'] else 'GO'}**")
        st.write(f"• Engineer's overlap rule ({r['overlap_rule_kva']:.0f} kVA, limit "
                 f"{r['overlap_rule_limit']:.0f}): **{'WARN' if r['overlap_rule_warns'] else 'GO'}**")
        st.write(f"• SurgeSense model: **{res['verdict']}** ({pct(res['risk'])})")
        st.caption(f"Estimated generator load used: {res['row']['measured_load_kva']:.1f} kVA "
                   f"of {cfg.GEN_RATED_KVA:.0f} kVA.")

# ---- Tab 2: sequence planner ----------------------------------------------
with tabs[1]:
    intro("several machines to start at once (the 07:00 rush, after lunch)? The planner tries every order and "
          "gap, scores each step with the trained model, and recommends the safest plan (the quickest one if "
          "several are about equally safe).",
          "an extra for creativity and technical complexity. The model makes every decision in this feature.")
    c1, c2 = st.columns(2)
    with c1:
        to_start = st.multiselect("Machines to start (up to 5)", ALL,
                                  default=["tower_crane", "compressor", "hoist"], format_func=name, key="t2_start")
    with c2:
        already = st.multiselect("Already running", [m for m in ALL if m not in to_start],
                                 format_func=name, key="t2_running")
    if len(to_start) > 5:
        st.warning("Please choose 5 machines or fewer (5 machines = 120 orders to check).")
    elif to_start:
        base = dict(common, running=already, proposed=to_start[0], last_start="none",
                    secs_since_last_start=600.0, measured_load_kva=None)
        with st.spinner("Asking the model about every order..."):
            out = planner.plan(pred, base, to_start)
        best, naive = out["plans"][0], out["all_at_once"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Everyone at once (today)", pct(naive["sequence_risk"]), help="Chance at least one start trips.")
        m2.metric("SurgeSense plan", pct(best["sequence_risk"]),
                  delta=f"{100 * (best['sequence_risk'] - naive['sequence_risk']):+.1f} pts", delta_color="inverse")
        m3.metric("Plan takes", f"{best['total_s']:.0f} s", help=f"{out['n_orders']} orders checked")
        if best["sequence_risk"] >= pred.threshold:
            st.warning("Even the best order stays above the warning threshold. This is the least risky one - "
                       "consider charging the battery or starting fewer machines.")
        st.markdown("**Recommended plan**")
        st.dataframe(pd.DataFrame([{"Step": i + 1, "Start": name(s["machine"]), "Wait before (s)": s["wait_s"],
                                    "At (s)": s["at_s"], "Step risk": pct(s["risk"])}
                                   for i, s in enumerate(best["steps"])]), hide_index=True, use_container_width=True)
        with st.expander("Other orders the planner compared"):
            st.dataframe(pd.DataFrame([{"Order": " → ".join(name(m) for m in p["order"]),
                                        "Sequence risk": pct(p["sequence_risk"]), "Time (s)": p["total_s"],
                                        "All steps safe": p["all_steps_safe"]} for p in out["plans"]]),
                         hide_index=True, use_container_width=True)
            st.write("Everyone at once: " + ", ".join(f"{name(s['machine'])} {pct(s['risk'])}" for s in naive["steps"]))

# ---- Tab 3: the same startup, every morning of the build ------------------
@st.cache_data
def load_weather_hist():
    try:
        w = weather.load_history()
        w["rain24"] = w["precipitation"].rolling(24, min_periods=1).sum()
        return w[["time", "shortwave_radiation", "rain24"]]
    except Exception:
        return None


TIMES = {"07:00 morning rush": (7, 7.1), "12:30 after lunch": (12, 12.6), "15:15 after the afternoon break": (15, 15.3)}

with tabs[2]:
    intro("pick one startup. The model checks it on every working day of the 18-month build, each with that "
          "day's real weather and battery level, to show which months are dangerous. The slider picks which month "
          "to zoom into.",
          "an extra. It answers the judges' question \"What would happen on a day with no sun at all?\"")
    log, wh = load_hourly_log(), load_weather_hist()
    if log is None or wh is None:
        st.info("This tab needs data/site_hourly_log.csv.gz and the weather file - run  python run_pipeline.py")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            t3_prop = st.selectbox("Machine to start", ALL, index=ALL.index("compressor"), format_func=name, key="t3_prop")
            t3_run = st.multiselect("Already running", [m for m in ALL if m != t3_prop],
                                    default=[m for m in ["tower_crane", "hoist", "welder"] if m != t3_prop],
                                    format_func=name, key="t3_run")
        with c2:
            last_opts = ["none"] + t3_run
            t3_last = st.selectbox("Started just before it", last_opts, format_func=name, key="t3_last",
                                   index=last_opts.index("hoist") if "hoist" in last_opts else 0)
            t3_secs = st.slider("Seconds before", 0, 120, 4, key="t3_secs", disabled=(t3_last == "none"))
        with c3:
            t3_time = st.selectbox("Time of day", list(TIMES), key="t3_time")
            month = st.slider("Build month", 1, 18, 7, key="t3_month",
                              help="Month 1 = June 2024, month 7 = December 2024 (where the brief says the site is now).")
        hr, hr_f = TIMES[t3_time]
        d = log[(log["time"].dt.hour == hr) & (log["time"].dt.dayofweek < 5)].merge(wh, on="time", how="left")
        d["shortwave_radiation"] = d["shortwave_radiation"].fillna(0.0)
        d["rain24"] = d["rain24"].fillna(0.0)
        rows = [scenario_row(running=t3_run, proposed=t3_prop, last_start=t3_last,
                             secs_since_last_start=(600.0 if t3_last == "none" else float(t3_secs)),
                             battery_soc=float(r.soc), solar_kw=float(r.solar_kw), temp_c=float(r.temp_c), hour=hr_f,
                             light_load_hours_7d=float(r.light_load_hours_7d), hours_since_service=float(hss),
                             rain_24h_mm=float(r.rain24), radiation_wm2=float(r.shortwave_radiation),
                             build_month=int(r.build_month))
                for r in d.itertuples()]
        d["risk"] = pred.risk(rows)
        d["verdict"] = d["risk"].map(pred.verdict)
        d["flagged"] = d["verdict"] != "GO"
        by_m = d.groupby("build_month").agg(flagged=("flagged", "mean"), risk=("risk", "median"),
                                           battery=("soc", "median"), temp=("temp_c", "mean")).reset_index()
        by_m["month_name"] = [(pd.Timestamp(cfg.BUILD_START) + pd.DateOffset(months=int(m) - 1)).strftime("%b %Y")
                              for m in by_m["build_month"]]

        by_m["label"] = (by_m["flagged"] * 100).round().astype(int).astype(str) + "%"
        st.markdown("**Typical trip risk for this startup in each month of the build**  \n"
                    "Bar height = median risk on a working day. Number on the bar = share of days the model "
                    "would say WAIT or STOP. Dashed line = warning threshold.")
        if alt is not None:
            base = alt.Chart(by_m).encode(x=alt.X("build_month:O", title="build month"))
            bars = base.mark_bar().encode(
                y=alt.Y("risk:Q", title="median trip risk", axis=alt.Axis(format="%")),
                color=alt.condition(alt.datum.build_month == month, alt.value("#e4572e"), alt.value("#8aa1b8")),
                tooltip=[alt.Tooltip("month_name:N", title="month"),
                         alt.Tooltip("risk:Q", title="median risk", format=".1%"),
                         alt.Tooltip("flagged:Q", title="days flagged", format=".0%"),
                         alt.Tooltip("battery:Q", title="median battery %", format=".0f"),
                         alt.Tooltip("temp:Q", title="mean temp °C", format=".1f")])
            labels = base.mark_text(dy=-7, color="#888888").encode(y="risk:Q", text="label:N")
            thr = alt.Chart(pd.DataFrame({"t": [pred.threshold]})).mark_rule(
                strokeDash=[4, 4], color="#d1495b").encode(y="t:Q")
            st.altair_chart(bars + labels + thr, use_container_width=True)
        else:
            st.bar_chart(by_m.set_index("build_month")["risk"])

        dm = d[d["build_month"] == month].copy()
        sel = by_m[by_m["build_month"] == month].iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Month {month}", sel["month_name"])
        k2.metric("Days flagged", f"{int(dm['flagged'].sum())} of {len(dm)}")
        k3.metric("Typical battery", f"{sel['battery']:.0f}%")
        k4.metric("Average temperature", f"{sel['temp']:.1f} °C")

        st.markdown(f"**Every working day in {sel['month_name']}: trip risk for this startup at {t3_time[:5]}**")
        dm["date"] = dm["time"].dt.strftime("%a %d %b")
        if alt is not None:
            bars = alt.Chart(dm).mark_bar().encode(
                x=alt.X("date:N", sort=None, title=None),
                y=alt.Y("risk:Q", title="trip risk", axis=alt.Axis(format="%")),
                color=alt.Color("verdict:N", scale=alt.Scale(domain=["GO", "WAIT", "STOP"],
                                                             range=["#4c9f70", "#f0a202", "#d1495b"])),
                tooltip=["date", alt.Tooltip("risk:Q", format=".1%"), "verdict",
                         alt.Tooltip("soc:Q", title="battery %", format=".0f"),
                         alt.Tooltip("temp_c:Q", title="temp °C", format=".1f"),
                         alt.Tooltip("solar_kw:Q", title="solar kW", format=".1f")])
            line = alt.Chart(pd.DataFrame({"t": [pred.threshold]})).mark_rule(strokeDash=[4, 4]).encode(y="t:Q")
            st.altair_chart(bars + line, use_container_width=True)
        else:
            st.bar_chart(dm.set_index("date")["risk"])

        worst, best = by_m.loc[by_m["risk"].idxmax()], by_m.loc[by_m["risk"].idxmin()]
        if by_m["flagged"].max() == 0:
            st.success("The model says GO for this startup on every working day of the build. Try a shorter gap, "
                       "more machines running, or a bigger machine.")
        elif by_m["flagged"].min() == 1:
            st.error("The model flags this startup on every working day of the build - never do it this way.")
        else:
            st.write(f"For this startup, the riskiest month is **{worst['month_name']}** ({worst['flagged']:.0%} of days "
                     f"flagged, typical battery {worst['battery']:.0f}%) and the safest is **{best['month_name']}** "
                     f"({best['flagged']:.0%}, battery {best['battery']:.0f}%). The dashed line is the warning threshold.")
        st.caption("Uses the hours-since-service value from the sidebar. Battery and solar come from the simulated "
                   "site log; temperature and sunshine are real Open-Meteo values for that day.")

    m3 = load_json("results/metrics.json")
    drift = (m3 or {}).get("drift", {})
    if drift.get("months"):
        with st.expander("Does the model itself go stale? (retraining experiment)"):
            st.write("We compared a model frozen after month 12 with one retrained at the start of every month on "
                     "everything before it (walk-forward - it never sees the month it predicts).")
            dmx = pd.DataFrame(drift["months"])
            long = pd.concat([pd.DataFrame({"build month": dmx["month"], "PR-AUC": dmx[c], "model": lbl})
                              for c, lbl in [("static_pr_auc", "frozen after month 12"),
                                             ("adaptive_pr_auc", "retrained monthly"),
                                             ("rule_pr_auc", "engineer's overlap rule")]])
            if alt is not None:
                st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                    x="build month:O", y="PR-AUC:Q", color="model:N"), use_container_width=True)
            sm = drift["summary"]
            st.write(f"Downtime-equivalent minutes over months 13-18: frozen **{sm['static_total_cost']:.0f}**, "
                     f"retrained **{sm['adaptive_total_cost']:.0f}**, overlap rule **{sm['rule_total_cost']:.0f}**. "
                     "Retraining did not clearly help: the site changes, but in ways the frozen model already "
                     "handles (it learned from a full year of seasons).")

# ---- Tab 4: the data -------------------------------------------------------
@st.cache_data
def load_scenarios():
    p = ROOT / "data" / "scenarios.csv.gz"
    if not p.exists():
        return None
    try:
        return pd.read_csv(p, parse_dates=["time"])
    except Exception:
        return None


@st.cache_data
def load_weather_daily():
    try:
        w = weather.load_history()
    except Exception:
        return None
    w["day"] = w["time"].dt.normalize()
    return w.groupby("day").agg(temperature=("temperature_2m", "mean"),
                                sunshine=("shortwave_radiation", lambda x: x.sum() / 1000.0),
                                rain=("precipitation", "sum")).reset_index()


with tabs[3]:
    intro("where every piece of data came from, how much there is, how it was cleaned and how it was split. "
          "Only the weather is real; the electrical side is simulated, because no public dataset of "
          "construction-site generator trips exists.",
          "#4 Documented data: source, volume, preparation and split")
    wd, sc, cal = load_weather_daily(), load_scenarios(), load_json("data/calibration.json")

    st.subheader("1. Real data: 18 months of Toronto weather")
    if wd is None:
        st.warning("Weather file not found - run  python run_pipeline.py")
    else:
        st.write(f"**Source:** Open-Meteo historical weather API (free, no key, CC BY 4.0 - credit: "
                 f"\"Weather data by Open-Meteo.com\"). Downloaded by `src/weather.py`. "
                 f"**{len(wd) * 24:,} hourly rows**, {wd['day'].min():%d %b %Y} to {wd['day'].max():%d %b %Y}: "
                 f"temperature, rain, solar radiation and cloud cover at the site's coordinates. These are "
                 f"reanalysis values (weather-model estimates for that location), not a sensor on a real site. "
                 f"Toronto is our assumption - the brief doesn't say where the site is.")
        if alt is not None:
            for col, title, mark in [("temperature", "daily mean temperature (°C)", "line"),
                                     ("sunshine", "sunshine per day (kWh/m²)", "bar"),
                                     ("rain", "rain per day (mm)", "bar")]:
                ch = alt.Chart(wd).encode(x=alt.X("day:T", title=None), y=alt.Y(f"{col}:Q", title=title),
                                          tooltip=[alt.Tooltip("day:T"), alt.Tooltip(f"{col}:Q", format=".1f")])
                ch = ch.mark_line() if mark == "line" else ch.mark_bar()
                st.altair_chart(ch.properties(height=150), use_container_width=True)
        else:
            st.line_chart(wd.set_index("day")[["temperature", "sunshine", "rain"]])
        st.markdown("**How it was cleaned:** sorted by time and duplicate hours removed · gaps of up to 3 hours "
                    "filled by interpolation · any remaining missing temperature filled with that day's mean · "
                    "missing rain/sunshine set to 0 · negative values clipped to 0.")

    st.subheader("2. Simulated data: the site, driven by that real weather")
    st.markdown(
        "`src/simulator.py` runs an 18-month build (month 1 = June 2024, month 7 = December 2024) **second by "
        "second** through every working day:\n"
        "* **real temperature** → heaters in the cabins and drying room\n"
        "* **real rain** → dewatering pumps switching themselves on, panels washed clean\n"
        "* **real sunshine** → solar output → battery charge → how much the battery can help the generator "
        "through a startup surge, and floodlights on dark mornings\n"
        "* every motor start → its surge, overlapping with any surge still dying away → **trip or no trip**")
    if cal:
        st.markdown(f"**Scenario-rate calibration (not validation):** the generator's surge capability was set to "
                    f"**{cal['transient_kva_K']:.0f} kVA** so the site's normal routine trips "
                    f"**{cal['routine_trips_months_1_7']} times in months 1-7** - the one number the brief gives. "
                    f"We don't know when or why the real four trips happened, so this is not proof against real trips.")

    st.subheader("3. How much data, and how it was split")
    if sc is None:
        st.warning("data/scenarios.csv.gz not found - run  python run_pipeline.py")
    else:
        sets = [("Train", cfg.TRAIN_MONTHS, "learn from"), ("Validation", cfg.VAL_MONTHS, "choose the model and threshold"),
                ("Test", cfg.TEST_MONTHS, "final score, used once")]
        rows_t = []
        for nm, months, use in sets:
            part = sc[sc["build_month"].isin(months)]
            rows_t.append({"Set": nm, "Build months": f"{min(months)}-{max(months)}", "Used to": use,
                           "Rows": f"{len(part):,}", "Routine startups": f"{(part['source'] == 'as_is').sum():,}",
                           "What-if questions": f"{(part['source'] == 'what_if').sum():,}",
                           "Trips": int(part["trip"].sum())})
        st.dataframe(pd.DataFrame(rows_t), hide_index=True, use_container_width=True)
        st.caption(f"{len(sc):,} startup rows in total. Split **by month, never at random**: random splitting would put "
                   "near-identical moments from the same morning into both training and test (leakage). "
                   "Routine startups are what the site really does; what-if questions ask \"what if I started "
                   "machine X right now?\" at busy moments, because real trips are too rare to learn from alone.")

        st.subheader("4. What the model can see - and what it can't")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Inputs (things a real site can log)**\n"
                        "* which machine is starting, which are running\n* generator load meter (with noise)\n"
                        "* seconds since the last start, and which machine it was\n* battery % (5 % of readings missing)\n"
                        "* solar output, temperature, rain in last 24 h, time of day\n"
                        "* hours since service, light-load hours last week\n* spec-sheet starting kVA")
        with c2:
            st.markdown("**Hidden - never shown to the model**\n"
                        "* how heavily the crane is loaded when it starts\n* motor-to-motor variation\n"
                        "* whether the battery inverter actually helped\n* engine condition between services\n"
                        "* the site's real temperature vs the weather-model value\n"
                        "* random dip noise\n* a compressor fault injected only in month 17")
        st.caption("Because these are hidden, the model can't just learn the simulator's formula back - the trap "
                   "the brief warns about. `train.py` stops if a hidden column is ever used as an input.")

        st.subheader("5. Example rows the model learned from")
        show = ["time", "proposed", "last_start", "secs_since_last_start", "measured_load_kva", "battery_soc",
                "solar_kw", "temp_c", "hours_since_service", "trip"]
        ex = pd.concat([sc[sc["trip"] == 1].sample(4, random_state=1), sc[sc["trip"] == 0].sample(6, random_state=1)])
        ex = ex[show].sort_values("time").copy()
        ex["time"] = ex["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
        ex["proposed"] = ex["proposed"].map(name)
        ex["last_start"] = ex["last_start"].map(name)
        st.dataframe(ex.round(1), hide_index=True, use_container_width=True)
        st.caption("trip = 1 means the generator tripped. Full file: data/scenarios.csv.gz.")

    st.subheader("6. Every machine assumption (from src/site_config.py)")
    st.dataframe(pd.DataFrame([{"Machine": v["label"], "Running kVA": v["run_kva"],
                                "Starting surge (× running)": v["start_mult"], "Starting method": v["method"],
                                "Starting kVA": round(v["run_kva"] * v["start_mult"], 1),
                                "Surge dies away in (s)": v["tau_s"]} for v in cfg.MACHINES.values()]),
                 hide_index=True, use_container_width=True)
    st.caption("Direct-on-line motors draw about 6-8× their running current when starting; star-delta and soft "
               "starters cut that to about 2.5-3.5×. Generator 100 kVA and battery 60 kWh are from the brief; "
               "the inverter's 40 kVA surge help, panel wattage and trailer size are our assumptions - each one "
               "is explained in a comment in site_config.py.")

# ---- Tab 5: performance ----------------------------------------------------
with tabs[4]:
    intro("the model's report card on months it never saw: our metric, the baselines it has to beat, and where it "
          "gets it wrong. It doesn't change when you click - it was measured once, when the model was trained.",
          "#6 Honest evaluation: a metric, a baseline, and a failure case")
    m = load_json("results/metrics.json")
    cal = load_json("data/calibration.json")
    if m is None:
        st.info("No results yet - run  python run_pipeline.py")
    else:
        st.markdown(f"**Test set: months 16-18, never seen during training or model choice.** "
                    f"Chosen model: {m['chosen_model']}.")
        tbl = pd.DataFrame([{"Method": r["method"], "Trips caught": f"{r['caught']} / {r['trips']}",
                             "False alarms": r["false_alarms"],
                             "PR-AUC": f"{r['pr_auc']:.3f}" if "pr_auc" in r else "-",
                             "Brier": f"{r['brier']:.4f}" if "brier" in r else "-",
                             "Downtime-equivalent (min)": f"{r['cost_minutes']:.0f}"} for r in m["test_table"]])
        st.dataframe(tbl, hide_index=True, use_container_width=True)
        st.caption("Our metric (chosen before building): missed trips × 60 min + false alarms × 2 min. Lower is better.")
        rd = m["routine_days"]
        st.markdown(f"**On the site's normal routine only** ({rd['startups']:,} real startups over "
                    f"{rd['working_days']} working days): {rd['trips']} trips happened. The model warned before "
                    f"{rd['model_caught']} of them with {rd['model_false_alarms_per_day']:.2f} false alarms per day; "
                    f"the overlap rule caught {rd['rule_caught']} with {rd['rule_false_alarms_per_day']:.2f} per day.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Precision-recall curves (test set)**")
            pr = pd.concat([pd.DataFrame({"recall": v["recall"], "precision": v["precision"], "method": k})
                            for k, v in m["pr_curves"].items()])
            if alt is not None:
                st.altair_chart(alt.Chart(pr).mark_line().encode(x="recall:Q", y="precision:Q", color="method:N"),
                                use_container_width=True)
        with c2:
            st.markdown("**What the model relies on (permutation importance)**")
            imp = pd.DataFrame(m["importance"][:10])
            if alt is not None and len(imp):
                st.altair_chart(alt.Chart(imp).mark_bar().encode(
                    x=alt.X("importance:Q", title="drop in PR-AUC when shuffled"),
                    y=alt.Y("feature:N", sort="-x")), use_container_width=True)
        fc = m.get("failure_case", {})
        if fc.get("found"):
            st.markdown("**Where it gets it wrong: the worst miss in the test months**")
            st.error(f"{fc['time']}: start the **{fc['proposed']}** with {', '.join(fc['running']) or 'nothing'} running, "
                     f"{fc['last_start']} started {fc['secs_since_last_start']:.0f} s earlier. "
                     f"Model risk {pct(fc['predicted_risk'])} (below the {pct(fc['threshold'])} threshold) → said GO. "
                     f"**It tripped.** Why: " + "; ".join(fc["hidden_reasons"]) + ". " + fc["consequence"])
        cf = m.get("compressor_fault", {})
        if cf:
            st.markdown(f"**Stress test - a fault the model never saw:** in month 17 we injected a sticking compressor "
                        f"valve (25 % bigger starting surge). The model caught {pct(cf['fault_recall'])} of those trips, "
                        f"against {pct(cf['normal_compressor_recall'])} for normal compressor starts.")
        if cal:
            st.caption(f"Data: {cal['rows']:,} startup rows, simulated on real Open-Meteo weather "
                       f"(source: {cal['weather_source']}). Scenario-rate calibration: the simulator's generator "
                       f"capability (K = {cal['transient_kva_K']:.0f} kVA) was set so the normal routine trips "
                       f"{cal['routine_trips_months_1_7']} times in months 1-7, matching the brief. This is NOT "
                       f"validation against real trips - the brief doesn't say when or why they happened.")

# ---- Tab 6: plain-English request (optional) ------------------------------
with tabs[5]:
    intro("optional - type a request in plain English instead of using the menus. It uses a free Groq AI model "
          "if a key is set, otherwise an offline keyword parser.",
          "an extra (the free-API feature). It is NOT the AI component - the trained model still makes the prediction.")
    if request_parser.llm_available():
        st.success("AI parser on (Groq free tier). If it fails, the keyword parser takes over.")
    else:
        st.info("No GROQ_API_KEY found, so the offline keyword parser is used. The README explains how to "
                "add a free key. The trained trip model works the same either way.")
    text = st.text_input("Describe what you want to do",
                         "The compressor just kicked on. Can I start the crane? The hoist is running.")
    if text.strip():
        parsed = request_parser.parse(text)
        if parsed.get("error"):
            st.warning(parsed["error"])
        if not parsed.get("ok"):
            st.write("Try naming a machine, e.g. *start the crane while the hoist is running*.")
        else:
            st.write(f"Understood ({parsed['parser']} parser): start **{name(parsed['proposed'])}**; running: "
                     f"{', '.join(name(x) for x in parsed['running']) or 'nothing'}; last start: "
                     f"{name(parsed['last_start'])}"
                     + (f", {parsed['secs_since_last_start']:.0f} s ago" if parsed["secs_since_last_start"] else ""))
            last_p = parsed["last_start"] or "none"
            secs_p = parsed["secs_since_last_start"]
            if secs_p is None:
                secs_p = 5.0 if last_p != "none" else 600.0
            running_p = list(dict.fromkeys(parsed["running"] + ([last_p] if last_p != "none" else [])))
            running_p = [x for x in running_p if x != parsed["proposed"]]
            res5 = advisor.advise(pred, dict(common, running=running_p, proposed=parsed["proposed"],
                                             last_start=last_p, secs_since_last_start=secs_p,
                                             measured_load_kva=None))
            show_verdict(res5)
            show_recommendations(res5, parsed["proposed"])
