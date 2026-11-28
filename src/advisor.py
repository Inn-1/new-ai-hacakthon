"""
advisor.py - turns the model's risk into a decision a foreman can act on.

THE LINE WHERE THE MODEL CHANGES WHAT THE SOFTWARE DOES is in advise():
    if p >= predictor.threshold:   -> the product stops saying GO and searches
                                     for a safer option, by asking the model
                                     the same question again with changes:
      1. wait longer (lets the previous surge die away)
      2. switch off a non-critical machine first
The threshold itself was chosen on the validation months to minimise
downtime-equivalent minutes, not picked by hand.
"""
from . import site_config as cfg
from .features import scenario_row

WAIT_OPTIONS_S = [10, 20, 30, 45, 60, 90, 120, 180, 300]


def _row(inp: dict, **changes) -> dict:
    d = dict(inp)
    d.update(changes)
    return scenario_row(**d)


def advise(predictor, inp: dict) -> dict:
    """inp = keyword arguments for features.scenario_row (what the foreman entered)."""
    row = scenario_row(**inp)
    p, lo, hi = predictor.risk_with_range(row)
    out = {"risk": p, "low": lo, "high": hi, "verdict": predictor.verdict(p),
           "threshold": predictor.threshold, "row": row, "wait_s": None, "switch_off": [],
           "out_of_range": predictor.out_of_range(row), "rules": predictor.rule_verdicts(row)}

    if p >= predictor.threshold:                       # <-- model output changes the product here
        # 1. How long to wait? Ask the model about each waiting time, in one batch.
        rows = [_row(inp, secs_since_last_start=inp["secs_since_last_start"] + w) for w in WAIT_OPTIONS_S]
        risks = predictor.risk(rows)
        for w, r in zip(WAIT_OPTIONS_S, risks):
            if r < predictor.threshold:
                out["wait_s"], out["wait_risk"] = w, float(r)
                break
        # 2. Which running machine could be switched off first? (never the concrete pump)
        cands = [m for m in inp["running"] if not cfg.MACHINES[m]["critical"] and m != inp["proposed"]]
        if cands:
            rows = []
            for m in cands:
                ch = {"running": [x for x in inp["running"] if x != m]}
                if inp.get("measured_load_kva") is not None:
                    ch["measured_load_kva"] = max(1.0, inp["measured_load_kva"] - cfg.MACHINES[m]["run_kva"] * 0.75)
                rows.append(_row(inp, **ch))
            risks = predictor.risk(rows)
            out["switch_off"] = sorted(({"machine": m, "risk": float(r)} for m, r in zip(cands, risks)),
                                       key=lambda d: d["risk"])
    return out


def explain(predictor, inp: dict, base_risk: float):
    """Counterfactual explanation: how much would the risk change if ONE thing
    were different? Bigger drop = that factor is pushing the risk up now."""
    tests = [
        ("If the last start were 10 minutes ago", {"secs_since_last_start": 600.0, "last_start": "none"}),
        ("If the battery were 80 % full", {"battery_soc": 80.0}),
        ("If the generator had just been serviced", {"hours_since_service": 0.0}),
        ("If the generator had run fewer light-load hours last week", {"light_load_hours_7d": 60.0}),
        ("If nothing else were running", {"running": [], "measured_load_kva": None}),
    ]
    rows = [_row(inp, **ch) for _, ch in tests]
    risks = predictor.risk(rows)
    res = [{"change": name, "risk": float(r), "delta": float(r - base_risk)} for (name, _), r in zip(tests, risks)]
    return sorted(res, key=lambda d: d["delta"])
