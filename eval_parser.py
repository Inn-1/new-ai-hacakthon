"""
eval_parser.py - measures the optional plain-English request parser on 30
hand-written requests (tests/parser_testset.csv, written by us, never used to
tune the LLM prompt). Reports accuracy for the keyword parser and, if a
GROQ_API_KEY is set, the LLM parser.   Usage:  python eval_parser.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import request_parser as rp   # noqa: E402


def score(parse_fn, rows):
    prop = run = last = full = 0
    for r in rows:
        try:
            out = parse_fn(r["text"])
        except Exception:
            out = {"ok": False}
        exp_run = set(x for x in r["running"].split(";") if x)
        exp_last = r["last_start"] or None
        ok_p = out.get("ok") and out.get("proposed") == r["proposed"]
        ok_r = out.get("ok") and set(out.get("running") or []) == exp_run
        ok_l = out.get("ok") and (out.get("last_start") or None) == exp_last
        prop += ok_p; run += ok_r; last += ok_l; full += ok_p and ok_r and ok_l
    n = len(rows)
    return {"machine to start": prop / n, "running set": run / n, "last start": last / n, "all correct": full / n}


if __name__ == "__main__":
    rows = list(csv.DictReader(open(ROOT / "tests" / "parser_testset.csv")))
    print(f"{len(rows)} test requests")
    print("keyword parser:", {k: f"{v:.0%}" for k, v in score(rp.keyword_parse, rows).items()})
    if rp.llm_available():
        print("LLM parser:    ", {k: f"{v:.0%}" for k, v in score(rp.llm_parse, rows).items()})
    else:
        print("LLM parser:     skipped (no GROQ_API_KEY set)")
