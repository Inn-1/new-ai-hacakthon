"""
Quick checks that the important pieces work. Run:  python tests/test_smoke.py
(no extra packages needed; takes a few seconds once the model is trained)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import site_config as cfg, advisor, planner, request_parser, weather, battery   # noqa: E402
from src.features import FEATURES, LEAK_COLUMNS                                  # noqa: E402
from src.predictor import Predictor                                              # noqa: E402

BASE = dict(running=["tower_crane", "hoist", "welder"], proposed="compressor", last_start="hoist",
            secs_since_last_start=2.0, battery_soc=10.0, solar_kw=0.5, temp_c=-3.0, hour=7.25,
            light_load_hours_7d=140.0, hours_since_service=500.0, rain_24h_mm=0.0, radiation_wm2=30.0,
            measured_load_kva=None)


def test_no_hidden_columns_are_features():
    for f in FEATURES:
        assert not any(f.startswith(p) for p in LEAK_COLUMNS), f


def test_model_loads_and_predicts():
    p = Predictor()
    assert p.ok, p.error
    res = advisor.advise(p, BASE)
    assert 0.0 <= res["risk"] <= 1.0 and res["verdict"] in ("GO", "WAIT", "STOP")


def test_missing_battery_reading_does_not_crash():
    p = Predictor()
    res = advisor.advise(p, dict(BASE, battery_soc=None))
    assert 0.0 <= res["risk"] <= 1.0


def test_planner_returns_every_order():
    p = Predictor()
    out = planner.plan(p, dict(BASE, running=[]), ["tower_crane", "compressor", "hoist"])
    assert out["n_orders"] == 6 and len(out["plans"]) >= 1


def test_weather_never_raises_offline():
    w = weather.fetch_current(timeout=0.001)     # far too short -> forces the fallback path
    assert w["source"] in ("live", "cached", "default") and "temp_c" in w


def test_battery_estimate_follows_sunshine():
    import pandas as pd
    t = pd.date_range("2025-11-20", periods=24 * 7, freq="h")
    dark = battery.estimate_soc(pd.DataFrame({"time": t, "shortwave_radiation": 0.0}))
    sunny = battery.estimate_soc(pd.DataFrame({"time": t, "shortwave_radiation":
                                               [600.0 if 9 <= x.hour <= 15 else 0.0 for x in t]}))
    assert dark["soc"] < 10 and sunny["soc"] > 50, (dark["soc"], sunny["soc"])


def test_keyword_parser():
    r = request_parser.keyword_parse("the compressor just started. can I start the crane?")
    assert r["proposed"] == "tower_crane" and r["last_start"] == "compressor"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"all {len(tests)} tests passed")
