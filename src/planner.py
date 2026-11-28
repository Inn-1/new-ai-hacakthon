"""
planner.py - the startup sequence planner (the model drives this entirely).

Question it answers: "I need to start the crane, the compressor and the hoist.
In what ORDER, and with what GAPS, is the generator least likely to trip?"

How it works:
  * try every order of the machines (3 machines = 6 orders, 5 machines = 120)
  * for each order, try several gap strategies and ask the trained model for
    the trip risk of every step:
      - "quickest safe": at each step take the SHORTEST gap whose risk is under
        the model's threshold (or the lowest-risk gap if none is)
      - "fixed gap": the same gap before every start (0, 5, 15, 30, 60, 120 s)
  * after each start, update the site state (machine now running, it is the
    last thing that started, load goes up) and move to the next machine
  * sequence risk = chance at least one step trips = 1 - product(1 - p_step)
  * rank: lowest sequence risk wins; among plans within 0.5 percentage points
    of the best, the quickest one is recommended
All orders are scored together - one model call per step per strategy - so it
stays fast. Testing found that "quickest safe" alone can be short-sighted
(fast early starts leave later starts riskier), which is why the fixed-gap
strategies are also tried and the best plan for each order is kept.
"""
import itertools

import numpy as np

from . import site_config as cfg
from .features import scenario_row

GAPS_S = [0, 2, 5, 15, 30, 60, 120]


def _initial_states(base, perms):
    return [{"running": list(base["running"]), "last_start": base["last_start"],
             "secs": float(base["secs_since_last_start"]), "load": base.get("measured_load_kva"),
             "steps": [], "time": 0.0, "ok": True} for _ in perms]


def _advance(st, m, g, r, safe):
    st["ok"] &= safe
    st["time"] += g
    st["steps"].append({"machine": m, "wait_s": g, "risk": float(r), "at_s": st["time"]})
    if st["load"] is not None:
        st["load"] += cfg.MACHINES[m]["run_kva"] * 0.75
    st["running"] = st["running"] + [m]
    st["last_start"], st["secs"] = m, 0.0


def _row(base, st, m, g):
    kw = dict(base)
    kw.update(running=st["running"], proposed=m, last_start=st["last_start"],
              secs_since_last_start=st["secs"] + g, measured_load_kva=st["load"])
    return scenario_row(**kw)


def _run_strategy(predictor, base, perms, gap_choices):
    """gap_choices = list of gaps to try at each step; the shortest safe one is
    used (or the lowest-risk one). A single-item list = fixed-gap strategy."""
    states = _initial_states(base, perms)
    for step in range(len(perms[0])):
        rows, index = [], []
        for i, (perm, st) in enumerate(zip(perms, states)):
            for g in gap_choices:
                rows.append(_row(base, st, perm[step], g))
                index.append((i, g))
        risks = predictor.risk(rows)
        options = {}
        for (i, g), r in zip(index, risks):
            options.setdefault(i, []).append((g, float(r)))
        for i, opts in options.items():
            safe = [o for o in opts if o[1] < predictor.threshold]
            g, r = min(safe, key=lambda o: o[0]) if safe else min(opts, key=lambda o: o[1])
            _advance(states[i], perms[i][step], g, r, bool(safe))
    return states


def _summary(perm, st):
    seq_risk = 1.0 - float(np.prod([1.0 - s["risk"] for s in st["steps"]]))
    return {"order": list(perm), "steps": st["steps"], "sequence_risk": seq_risk,
            "total_s": st["time"], "all_steps_safe": st["ok"]}


def _rank_key(p):
    """Used to keep the best strategy for one order: lower risk, then quicker."""
    return (round(p["sequence_risk"], 3), p["total_s"])


def _rank(plans):
    """Lowest sequence risk first; plans within 0.5 points of the best are
    treated as equally safe and the quickest of them goes to the top."""
    best = min(p["sequence_risk"] for p in plans)
    near = sorted((p for p in plans if p["sequence_risk"] <= best + 0.005), key=lambda p: (p["total_s"], p["sequence_risk"]))
    rest = sorted((p for p in plans if p["sequence_risk"] > best + 0.005), key=lambda p: p["sequence_risk"])
    return near + rest


def plan(predictor, base: dict, to_start: list, gaps=GAPS_S, top_n: int = 5) -> dict:
    """base = scenario_row keyword args describing the site NOW (running machines,
    last start, battery, ...); `proposed` in base is ignored."""
    to_start = [m for m in to_start if m not in base["running"]]
    if not to_start:
        return {"plans": [], "n_orders": 0, "all_at_once": None}
    perms = list(itertools.permutations(to_start))
    strategies = [list(gaps)] + [[g] for g in gaps]
    best_per_order = {}
    for gap_choices in strategies:
        for perm, st in zip(perms, _run_strategy(predictor, base, perms, gap_choices)):
            cand = _summary(perm, st)
            if perm not in best_per_order or _rank_key(cand) < _rank_key(best_per_order[perm]):
                best_per_order[perm] = cand
    plans = _rank(list(best_per_order.values()))
    return {"plans": plans[:top_n], "n_orders": len(perms),
            "all_at_once": all_at_once(predictor, base, to_start)}


def all_at_once(predictor, base: dict, to_start: list, gap_s: float = 2.0) -> dict:
    """What the site does today: everyone switches on together (2 s apart)."""
    st = _initial_states(base, [0])[0]
    for k, m in enumerate(to_start):
        g = 0.0 if k == 0 else gap_s
        r = float(predictor.risk([_row(base, st, m, g)])[0])
        _advance(st, m, g, r, r < predictor.threshold)
    return {"order": list(to_start), "steps": st["steps"],
            "sequence_risk": 1.0 - float(np.prod([1.0 - s["risk"] for s in st["steps"]]))}
