"""
train.py - trains and compares three ways of predicting a trip:

  1. RULE baseline  - what an electrician would do with a spec sheet:
                      warn if (meter load + machine's starting kVA) > a limit.
                      The limit is tuned on the validation months, so the rule
                      gets the same fair chance as the models.
  2. Logistic regression - the simplest real ML model (straight-line boundary).
  3. Random forest  - many decision trees; can learn COMBINATIONS
                      (e.g. "compressor 3 s after the crane, low battery,
                      engine not serviced for 3 weeks").

Split by build month (never random): train = months 1-12, validation = 13-15
(pick the model and the warning threshold), test = 16-18 (used once, in
evaluate.py). Startups from the same day never land in two different sets.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import site_config as cfg
from .features import CATEGORICAL, NUMERIC, RUN_FLAGS, FEATURES, LEAK_COLUMNS, make_X


def split(df: pd.DataFrame):
    tr = df[df["build_month"].isin(cfg.TRAIN_MONTHS)]
    va = df[df["build_month"].isin(cfg.VAL_MONTHS)]
    te = df[df["build_month"].isin(cfg.TEST_MONTHS)]
    return tr, va, te


def _preprocessor():
    return ColumnTransformer(
        [("cat", OneHotEncoder(categories=[cfg.MACHINE_NAMES, cfg.MACHINE_NAMES + ["none"]],
                               handle_unknown="ignore"), CATEGORICAL),
         ("num", SimpleImputer(strategy="median", add_indicator=True), NUMERIC),
         ("flags", "passthrough", RUN_FLAGS)],
        sparse_threshold=0.0)


def make_logistic():
    return Pipeline([("prep", _preprocessor()), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, max_iter=3000))])


def make_forest(seed: int = 0):
    # min_samples_leaf=3 stops trees memorising single rows (less overfitting);
    # 300 trees is plenty and still trains in well under a minute on a laptop.
    return Pipeline([("prep", _preprocessor()),
                     ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                    max_features="sqrt", n_jobs=-1, random_state=seed))])


class RuleBaseline:
    """Warn if meter load + spec-sheet starting kVA is above a limit."""
    name = "Spec-sheet rule"

    def __init__(self):
        self.limit_kva = None

    @staticmethod
    def score(X: pd.DataFrame) -> np.ndarray:
        return X["spec_demand_kva"].to_numpy(dtype=float)


class OverlapRule(RuleBaseline):
    """A smarter engineer's rule: same as above, but if another motor started
    less than 10 seconds ago, also add that motor's spec-sheet surge."""
    name = "Engineer's overlap rule"

    @staticmethod
    def score(X: pd.DataFrame) -> np.ndarray:
        last_run = X["last_start"].map(lambda m: cfg.MACHINES[m]["run_kva"] if m in cfg.MACHINES else 0.0)
        excess = (X["last_start_spec_kva"] - last_run).clip(lower=0.0)
        recent = X["secs_since_last_start"] < 10.0
        return (X["spec_demand_kva"] + np.where(recent, excess, 0.0)).to_numpy(dtype=float)


def cost_minutes(y, warn) -> float:
    """The metric we chose before building: site downtime-equivalent minutes.
    A missed trip = 60 min of site-wide downtime (from the brief).
    A false alarm = 2 min of someone waiting/re-ordering (our assumption)."""
    y, warn = np.asarray(y).astype(bool), np.asarray(warn).astype(bool)
    missed = int((y & ~warn).sum())
    false_alarms = int((~y & warn).sum())
    return missed * cfg.TRIP_DOWNTIME_MIN + false_alarms * cfg.FALSE_ALARM_COST_MIN


def best_threshold(y, scores) -> float:
    """Pick the warning threshold that minimises cost on the given data."""
    scores = np.asarray(scores, dtype=float)
    cands = np.unique(np.quantile(scores, np.linspace(0.5, 0.9999, 600)))
    costs = [cost_minutes(y, scores >= c) for c in cands]
    return float(cands[int(np.argmin(costs))])


def check_no_leak():
    for f in FEATURES:
        assert not any(f.startswith(p) for p in LEAK_COLUMNS), f"leak: {f}"


def train_all(df: pd.DataFrame, log=print):
    check_no_leak()
    tr, va, te = split(df)
    Xtr, Xva = make_X(tr), make_X(va)
    ytr, yva = tr["trip"].to_numpy(), va["trip"].to_numpy()
    log(f"  train rows {len(tr):,} (trips {ytr.sum()}), validation {len(va):,} (trips {yva.sum()}), "
        f"test {len(te):,} (trips {int(te['trip'].sum())})")

    rule = RuleBaseline()
    rule.limit_kva = best_threshold(yva, rule.score(Xva))
    orule = OverlapRule()
    orule.limit_kva = best_threshold(yva, orule.score(Xva))

    candidates = {"Logistic regression": make_logistic(), "Random forest": make_forest()}
    results = {}
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xva)[:, 1]
        thr = best_threshold(yva, p)
        results[name] = {"model": model, "val_pr_auc": float(average_precision_score(yva, p)),
                         "threshold": thr, "val_cost": cost_minutes(yva, p >= thr)}
        log(f"  {name:20s} validation PR-AUC {results[name]['val_pr_auc']:.3f}  cost {results[name]['val_cost']:.0f} min")
    rule_val_cost = cost_minutes(yva, rule.score(Xva) >= rule.limit_kva)
    log(f"  {'Spec-sheet rule':20s} validation PR-AUC {average_precision_score(yva, rule.score(Xva)):.3f}  "
        f"cost {rule_val_cost:.0f} min")
    orule_val_cost = cost_minutes(yva, orule.score(Xva) >= orule.limit_kva)
    log(f"  {'Overlap rule':20s} validation PR-AUC {average_precision_score(yva, orule.score(Xva)):.3f}  "
        f"cost {orule_val_cost:.0f} min")

    # Pick by validation PR-AUC. If the simpler model is within 0.01, keep the simpler one.
    lr, rf = results["Logistic regression"], results["Random forest"]
    chosen = "Logistic regression" if lr["val_pr_auc"] >= rf["val_pr_auc"] - 0.01 else "Random forest"
    log(f"  chosen model: {chosen}")

    # Training ranges, for the "outside training experience" warning in the app
    ranges = {c: (float(np.nanpercentile(Xtr[c], 1)), float(np.nanpercentile(Xtr[c], 99)))
              for c in NUMERIC if c in Xtr}
    bundle = {
        "chosen": chosen, "model": results[chosen]["model"], "threshold": results[chosen]["threshold"],
        "models": {k: v["model"] for k, v in results.items()},
        "thresholds": {k: v["threshold"] for k, v in results.items()},
        "val_pr_auc": {k: v["val_pr_auc"] for k, v in results.items()},
        "rule_limit_kva": rule.limit_kva, "overlap_rule_limit_kva": orule.limit_kva,
        "ranges": ranges, "features": FEATURES,
    }
    return bundle
