"""
evaluate.py - honest evaluation on the test months (16-18), which no model,
threshold or design choice ever looked at.

Reports, side by side, for: today's practice (no warnings), the spec-sheet
rule, logistic regression and the random forest:
  * our metric: downtime-equivalent minutes (missed trips x 60 + false alarms x 2)
  * trips caught (recall), false alarms, precision
  * PR-AUC (good for rare events) and Brier score (are the probabilities sensible?)
Also: the routine-day check (the site's real startups only), permutation
feature importance, the deliberately injected compressor fault, and one
documented failure case with the hidden reason the model could not see.
"""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

from . import site_config as cfg
from .features import make_X, NUMERIC, CATEGORICAL, RUN_FLAGS
from .train import RuleBaseline, OverlapRule, cost_minutes, split, make_forest, make_logistic


def _row_metrics(name, y, score, warn, prob=None):
    y = np.asarray(y).astype(bool)
    warn = np.asarray(warn).astype(bool)
    tp, fn = int((y & warn).sum()), int((y & ~warn).sum())
    fp, tn = int((~y & warn).sum()), int((~y & ~warn).sum())
    out = {"method": name, "trips": int(y.sum()), "caught": tp, "missed": fn, "false_alarms": fp,
           "recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp),
           "cost_minutes": cost_minutes(y, warn)}
    if score is not None and len(np.unique(y)) > 1:
        out["pr_auc"] = float(average_precision_score(y, score))
        out["roc_auc"] = float(roc_auc_score(y, score))
    if prob is not None:
        out["brier"] = float(brier_score_loss(y, prob))
    return out


def evaluate(df: pd.DataFrame, bundle: dict, results_dir, log=print):
    results_dir.mkdir(parents=True, exist_ok=True)
    _, _, te = split(df)
    Xte, yte = make_X(te), te["trip"].to_numpy()
    rule_score = RuleBaseline.score(Xte)
    orule_score = OverlapRule.score(Xte)

    table = [_row_metrics("Today: no warning system", yte, None, np.zeros_like(yte)),
             _row_metrics("Spec-sheet rule (baseline)", yte, rule_score, rule_score >= bundle["rule_limit_kva"]),
             _row_metrics("Engineer's overlap rule (baseline)", yte, orule_score,
                          orule_score >= bundle["overlap_rule_limit_kva"])]
    probs = {}
    for name, model in bundle["models"].items():
        p = model.predict_proba(Xte)[:, 1]
        probs[name] = p
        table.append(_row_metrics(name, yte, p, p >= bundle["thresholds"][name], prob=p))
    chosen_p = probs[bundle["chosen"]]
    warn = chosen_p >= bundle["threshold"]

    # Routine-day check: only the startups the site really makes (no what-if questions)
    asis = (te["source"] == "as_is").to_numpy()
    n_days = te.loc[asis, "time"].dt.normalize().nunique()
    routine = {
        "startups": int(asis.sum()), "working_days": int(n_days),
        "trips": int(yte[asis].sum()),
        "model_caught": int((yte[asis] & warn[asis]).sum()),
        "model_false_alarms": int(((yte[asis] == 0) & warn[asis]).sum()),
        "rule_caught": int((yte[asis] & (orule_score[asis] >= bundle["overlap_rule_limit_kva"])).sum()),
        "rule_false_alarms": int(((yte[asis] == 0) & (orule_score[asis] >= bundle["overlap_rule_limit_kva"])).sum()),
    }
    routine["model_false_alarms_per_day"] = routine["model_false_alarms"] / max(1, n_days)
    routine["rule_false_alarms_per_day"] = routine["rule_false_alarms"] / max(1, n_days)

    # Injected compressor fault (month 17): does the model notice something it never saw?
    fault = te["compressor_fault"].to_numpy().astype(bool)
    comp = (te["proposed"] == "compressor").to_numpy()
    fault_stats = {
        "fault_compressor_starts": int(fault.sum()), "fault_trips": int(yte[fault].sum()),
        "fault_recall": float((yte[fault] & warn[fault]).sum() / max(1, yte[fault].sum())),
        "normal_compressor_recall": float((yte[comp & ~fault] & warn[comp & ~fault]).sum()
                                          / max(1, yte[comp & ~fault].sum())),
    }

    # Permutation importance: how much PR-AUC drops when one input is shuffled
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Xte), size=min(8000, len(Xte)), replace=False)
    pi = permutation_importance(bundle["model"], Xte.iloc[idx], yte[idx], scoring="average_precision",
                                n_repeats=3, random_state=0, n_jobs=1)
    importance = sorted(({"feature": c, "importance": float(m)} for c, m in zip(Xte.columns, pi.importances_mean)),
                        key=lambda d: -d["importance"])

    # PR curves for the chart (downsampled)
    curves = {}
    for name, score in [("Spec-sheet rule", rule_score), ("Overlap rule", orule_score)] + list(probs.items()):
        prec, rec, _ = precision_recall_curve(yte, score)
        keep = np.linspace(0, len(prec) - 1, min(200, len(prec))).astype(int)
        curves[name] = {"precision": prec[keep].round(4).tolist(), "recall": rec[keep].round(4).tolist()}

    tr, _, _ = split(df)
    train_rates = tr.groupby("proposed")["trip"].mean().to_dict()
    failure = find_failure_case(te, chosen_p, bundle["threshold"], train_rates, include_fault=False)
    fault_example = find_failure_case(te, chosen_p, bundle["threshold"], train_rates, include_fault=True, only_fault=True)

    drift = drift_experiment(df, bundle, log)

    metrics = {"drift": drift, "chosen_model": bundle["chosen"], "threshold": bundle["threshold"],
               "rule_limit_kva": bundle["rule_limit_kva"], "test_table": table, "routine_days": routine,
               "compressor_fault": fault_stats, "importance": importance, "pr_curves": curves,
               "failure_case": failure, "fault_example": fault_example, "val_pr_auc": bundle["val_pr_auc"],
               "cost_assumptions": {"missed_trip_min": cfg.TRIP_DOWNTIME_MIN,
                                    "false_alarm_min": cfg.FALSE_ALARM_COST_MIN}}
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    out = te[["time", "source", "proposed", "last_start", "secs_since_last_start", "measured_load_kva",
              "battery_soc", "light_load_hours_7d", "trip"]].copy()
    out["risk"] = chosen_p
    out["warned"] = warn
    out.to_csv(results_dir / "test_predictions.csv", index=False)

    log("\n  TEST SET (months 16-18)")
    log(f"  {'method':30s} {'caught':>7s} {'missed':>7s} {'false':>7s} {'PR-AUC':>7s} {'cost(min)':>10s}")
    for r in table:
        log(f"  {r['method']:30s} {r['caught']:7d} {r['missed']:7d} {r['false_alarms']:7d} "
            f"{r.get('pr_auc', float('nan')):7.3f} {r['cost_minutes']:10.0f}")
    log(f"  routine days: {routine}")
    log(f"  compressor fault: {fault_stats}")
    return metrics


def find_failure_case(te: pd.DataFrame, p: np.ndarray, threshold: float, train_rates: dict,
                      include_fault: bool = False, only_fault: bool = False) -> dict:
    """The worst miss: a real trip the model rated as safest. By default the
    injected compressor fault is left out so this is a 'natural' failure."""
    te = te.reset_index(drop=True)
    fault = te["compressor_fault"].to_numpy().astype(bool)
    mask = (te["trip"].to_numpy() == 1) & (p < threshold)
    if only_fault:
        mask &= fault
    elif not include_fault:
        mask &= ~fault
    missed = np.where(mask)[0]
    if len(missed) == 0:
        return {"found": False}
    i = int(missed[np.argmin(p[missed])])
    r = te.iloc[i]
    spec = cfg.nameplate_start_kva(r["proposed"])
    reasons = []
    if r["true_surge_kva"] > 1.12 * spec:
        reasons.append(f"the {cfg.MACHINES[r['proposed']]['label'].lower()} drew {r['true_surge_kva']:.0f} kVA to start, "
                       f"{r['true_surge_kva'] / spec:.0%} of its spec-sheet {spec:.0f} kVA"
                       + (" (the injected compressor fault)" if r["compressor_fault"] else
                          "" + (" (a heavy lift the site does not log)" if r["proposed"] == "tower_crane" else " (normal motor-to-motor variation the site does not log)")))
    if r["true_battery_kva"] == 0 and (r["battery_soc"] if not pd.isna(r["battery_soc"]) else 0) > cfg.SOC_NO_HELP + 5:
        reasons.append("the battery showed charge but the inverter did not help during the surge")
    if r["true_health"] < 0.85:
        reasons.append(f"the engine's hidden health was low ({r['true_health']:.2f}) from wet stacking")
    if pd.isna(r["battery_soc"]):
        reasons.append("the battery reading was missing")
    if r["true_residual_kva"] > 20:
        reasons.append(f"an earlier start was still drawing {r['true_residual_kva']:.0f} kVA extra. The model "
                       f"DID see that ({r['last_start']} started {r['secs_since_last_start']:.0f} s before), but "
                       f"{r['proposed']} starts tripped in only {train_rates.get(r['proposed'], 0):.1%} of training "
                       f"cases, so it learned that this machine is almost always safe to start")
    if not reasons:
        reasons.append("random voltage-dip variation close to the trip limit")
    running = [cfg.MACHINES[m]["label"] for m in cfg.MACHINE_NAMES if r[f"run_{m}"] == 1]
    return {
        "found": True, "time": str(r["time"])[:19], "source": r["source"],
        "proposed": cfg.MACHINES[r["proposed"]]["label"], "running": running,
        "last_start": cfg.MACHINES[r["last_start"]]["label"] if r["last_start"] in cfg.MACHINES else "none",
        "secs_since_last_start": float(r["secs_since_last_start"]),
        "measured_load_kva": float(r["measured_load_kva"]),
        "battery_soc": None if pd.isna(r["battery_soc"]) else float(r["battery_soc"]),
        "predicted_risk": float(p[i]), "threshold": float(threshold),
        "hidden_reasons": reasons,
        "consequence": "The tool would have said GO. The generator trips, the whole site loses power for "
                       "about an hour and the crew stands idle (brief: each trip = 1 hour of downtime)."
                       + (" If a pour was running, the pour is at risk." if r["run_concrete_pump"] == 1 else ""),
    }


def drift_experiment(df: pd.DataFrame, bundle: dict, log=print) -> dict:
    """Does the site change enough over the build that a model should be retrained?

    For each month 13-18 we compare:
      static   - the model trained once on months 1-12 and never updated
      adaptive - the same kind of model, retrained at the start of each month on
                 ALL months before it (walk-forward: it never sees the month it predicts)
    Both use the same warning threshold, so the comparison is fair. This is a
    separate experiment from the main test result (which uses the static model).
    """
    maker = make_forest if bundle["chosen"] == "Random forest" else make_logistic
    thr = bundle["threshold"]
    rows = []
    for month in range(13, 19):
        past = df[df["build_month"] < month]
        cur = df[df["build_month"] == month]
        y = cur["trip"].to_numpy()
        if y.sum() == 0:
            continue
        Xc = make_X(cur)
        p_static = bundle["model"].predict_proba(Xc)[:, 1]
        adaptive = maker()
        adaptive.fit(make_X(past), past["trip"].to_numpy())
        p_adapt = adaptive.predict_proba(Xc)[:, 1]
        orule = OverlapRule.score(Xc)
        rows.append({"month": month, "startups": int(len(cur)), "trips": int(y.sum()),
                     "static_pr_auc": float(average_precision_score(y, p_static)),
                     "adaptive_pr_auc": float(average_precision_score(y, p_adapt)),
                     "rule_pr_auc": float(average_precision_score(y, orule)),
                     "static_cost": cost_minutes(y, p_static >= thr),
                     "adaptive_cost": cost_minutes(y, p_adapt >= thr),
                     "rule_cost": cost_minutes(y, orule >= bundle["overlap_rule_limit_kva"])})
        r = rows[-1]
        log(f"  month {month}: trips {r['trips']:3d}  PR-AUC static {r['static_pr_auc']:.3f} "
            f"adaptive {r['adaptive_pr_auc']:.3f} rule {r['rule_pr_auc']:.3f} | cost static {r['static_cost']:.0f} "
            f"adaptive {r['adaptive_cost']:.0f} rule {r['rule_cost']:.0f}")
    summary = {}
    if rows:
        for k in ["static", "adaptive", "rule"]:
            summary[f"{k}_mean_pr_auc"] = float(np.mean([r[f"{k}_pr_auc"] for r in rows]))
            summary[f"{k}_total_cost"] = float(sum(r[f"{k}_cost"] for r in rows))
    return {"months": rows, "summary": summary}
