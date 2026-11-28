"""
predictor.py - loads the trained model and answers "how risky is this start?"

Also gives:
  * an uncertainty range (spread of the 300 trees' votes, 10th-90th percentile)
  * an "outside training experience" warning when an input is beyond what the
    model saw in training (1st-99th percentile), instead of pretending to know
  * what the two simple rules would have said, for comparison
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import site_config as cfg
from .features import make_X, NUMERIC
from .train import RuleBaseline, OverlapRule

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "surge_model.joblib"

READABLE = {
    "measured_load_kva": "generator load", "secs_since_last_start": "seconds since last start",
    "battery_soc": "battery charge", "solar_kw": "solar output", "temp_c": "temperature",
    "hour": "time of day", "light_load_hours_7d": "light-load hours last week",
    "hours_since_service": "hours since service", "rain_24h_mm": "rain in last 24 h",
    "n_motors_running": "motors running", "spec_start_kva": "machine starting kVA",
    "spec_demand_kva": "load + starting kVA", "last_start_spec_kva": "last machine's starting kVA",
}


class Predictor:
    def __init__(self, path: Path = MODEL_PATH):
        self.ok, self.error, self.bundle = False, "", None
        try:
            import joblib
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.bundle = joblib.load(path)
            self.model = self.bundle["model"]
            self.threshold = float(self.bundle["threshold"])
            self.ok = True
        except FileNotFoundError:
            self.error = f"No trained model found at {path}. Run:  python run_pipeline.py"
        except Exception as exc:   # e.g. model saved with a different scikit-learn version
            self.error = (f"Could not load the model ({type(exc).__name__}: {exc}). "
                          "Re-train it with:  python run_pipeline.py")

    # ---- core prediction: this is where the model output enters the product ----
    def risk(self, rows) -> np.ndarray:
        X = make_X(pd.DataFrame(rows))
        return self.model.predict_proba(X)[:, 1]

    def risk_with_range(self, row: dict):
        X = make_X(pd.DataFrame([row]))
        p = float(self.model.predict_proba(X)[0, 1])
        clf = self.model.named_steps.get("clf") if hasattr(self.model, "named_steps") else None
        if clf is not None and hasattr(clf, "estimators_"):
            Xt = self.model.named_steps["prep"].transform(X)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                votes = np.array([t.predict_proba(Xt)[0, 1] for t in clf.estimators_])
            lo, hi = float(np.percentile(votes, 10)), float(np.percentile(votes, 90))
        else:
            lo, hi = p, p
        return p, lo, hi

    def verdict(self, p: float) -> str:
        if p < self.threshold:
            return "GO"
        if p < max(0.25, 4 * self.threshold):
            return "WAIT"
        return "STOP"

    def out_of_range(self, row: dict):
        X = make_X(pd.DataFrame([row]))
        flags = []
        for c, (lo, hi) in self.bundle.get("ranges", {}).items():
            v = X[c].iloc[0]
            if pd.notna(v) and (v < lo - 1e-9 or v > hi + 1e-9):
                flags.append(f"{READABLE.get(c, c)} = {v:.1f} (training range {lo:.1f}-{hi:.1f})")
        return flags

    def rule_verdicts(self, row: dict):
        X = make_X(pd.DataFrame([row]))
        spec = float(RuleBaseline.score(X)[0])
        over = float(OverlapRule.score(X)[0])
        return {
            "spec_rule_warns": spec >= self.bundle["rule_limit_kva"],
            "spec_rule_kva": spec, "spec_rule_limit": self.bundle["rule_limit_kva"],
            "overlap_rule_warns": over >= self.bundle["overlap_rule_limit_kva"],
            "overlap_rule_kva": over, "overlap_rule_limit": self.bundle["overlap_rule_limit_kva"],
        }
