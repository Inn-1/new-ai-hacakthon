"""
run_pipeline.py - rebuilds everything from scratch, in order:

  1. download 18 months of real hourly Toronto weather from Open-Meteo
     (or reuse data/weather_toronto_hourly.csv if already downloaded / offline)
  2. simulate the site on that weather and calibrate it to "4 trips in 7 months"
  3. train the rule baseline, logistic regression and random forest
  4. evaluate on the unseen test months and save results/ and models/

Usage:
    python run_pipeline.py                # normal run (fetches weather if needed)
    python run_pipeline.py --refetch      # force a fresh weather download
You do NOT need to run this to use the app - the trained model is included.
Takes about 1-2 minutes on a laptop.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import sklearn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import site_config as cfg            # noqa: E402
from src import weather, simulator, train, evaluate   # noqa: E402

DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
MODEL_PATH = MODELS / "surge_model.joblib"


def get_weather(args):
    if args.weather_file:
        print(f"[1/4] Using weather file {args.weather_file} (testing only)")
        return weather.load_history(Path(args.weather_file)), "file"
    if weather.WEATHER_CSV.exists() and not args.refetch:
        print(f"[1/4] Using cached Open-Meteo weather: {weather.WEATHER_CSV.name}")
        return weather.load_history(), "cached"
    print("[1/4] Downloading hourly weather from Open-Meteo (no key needed)...")
    try:
        df = weather.fetch_history()
        print(f"      saved {len(df):,} hours to {weather.WEATHER_CSV.relative_to(ROOT)}")
        return df, "open-meteo"
    except Exception as exc:
        if weather.WEATHER_CSV.exists():
            print(f"      download failed ({exc}); using the cached copy instead")
            return weather.load_history(), "cached"
        sys.exit(f"Could not download weather ({exc}) and no cached copy exists.\n"
                 "Connect to the internet once and run this again.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refetch", action="store_true", help="download the weather again")
    ap.add_argument("--weather-file", help=argparse.SUPPRESS)   # used only for offline testing
    args = ap.parse_args()
    t0 = time.time()

    w, wsource = get_weather(args)
    print(f"      {len(w):,} hourly rows, {w['time'].min():%Y-%m-%d} to {w['time'].max():%Y-%m-%d}")

    print("[2/4] Simulating the site on that weather...")
    df, hourly = simulator.simulate(w)
    k = simulator.calibrate(df)
    df = simulator.label(df, k)
    asis = df[df["source"] == "as_is"]
    trips_by_month = asis.groupby("build_month")["trip"].sum().astype(int).to_dict()
    first7 = sum(v for m, v in trips_by_month.items() if m <= 7)
    print(f"      {len(df):,} startup rows ({len(asis):,} routine + {len(df) - len(asis):,} what-if)")
    print(f"      calibrated transient capability K = {k:.1f} kVA -> routine trips in months 1-7: {first7}")
    DATA.mkdir(exist_ok=True)
    df.to_csv(DATA / "scenarios.csv.gz", index=False, compression="gzip")
    hourly.to_csv(DATA / "site_hourly_log.csv.gz", index=False, compression="gzip")
    with open(DATA / "calibration.json", "w") as f:
        json.dump({"transient_kva_K": k, "routine_trips_by_month": trips_by_month,
                   "routine_trips_months_1_7": first7, "weather_source": wsource,
                   "rows": len(df), "routine_rows": len(asis),
                   "trip_rate_routine": float(asis["trip"].mean()),
                   "trip_rate_what_if": float(df[df["source"] == "what_if"]["trip"].mean())}, f, indent=2)

    print("[3/4] Training models...")
    bundle = train.train_all(df)
    bundle["K"] = k
    bundle["sklearn_version"] = sklearn.__version__
    bundle["weather_source"] = wsource
    MODELS.mkdir(exist_ok=True)

    print("[4/4] Evaluating on the unseen test months (16-18)...")
    metrics = evaluate.evaluate(df, bundle, RESULTS)
    bundle["metrics_summary"] = metrics["test_table"]
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nDone in {time.time() - t0:.0f} s. Model saved to {MODEL_PATH.relative_to(ROOT)}")
    print("Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
