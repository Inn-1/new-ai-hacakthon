"""
request_parser.py - OPTIONAL extra: lets a foreman type a request in plain
English, e.g. "can I start the crane? the compressor kicked on a few seconds ago"

Two parsers, same output format:
  1. keyword parser - always available, no internet, no key
  2. LLM parser     - Groq's free tier (llama model), only if GROQ_API_KEY is set.
     Its output is VALIDATED (only known machine names, sensible numbers). If the
     key is missing, the internet is down, or the answer is invalid, we fall back
     to the keyword parser and say so on screen. The app never depends on it.

Neither parser predicts trips - the trained model does that. This only turns
words into the inputs the model needs. eval_parser.py measures both parsers on
a test set of 30 hand-written requests (tests/parser_testset.csv).

API key: put  GROQ_API_KEY=...  in a file called .env in the project folder
(see .env.example) or set it as an environment variable. Never in the code.
"""
import json
import os
import re
import urllib.request
from pathlib import Path

from . import site_config as cfg

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

SYNONYMS = {
    "tower_crane": ["tower crane", "crane"],
    "concrete_pump": ["concrete pump", "pump for the pour", "pour pump", "concrete"],
    "compressor": ["air compressor", "compressor", "compresser"],
    "hoist": ["materials hoist", "material hoist", "hoist", "lift"],
    "dewater_1": ["dewatering pump", "dewatering", "water pump", "sump pump", "dewater"],
    "welder": ["welding set", "welder", "welding"],
    "workshop": ["workshop", "power tools", "tools", "saw", "drill"],
}
START_WORDS = ["start", "turn on", "switch on", "fire up", "kick on the", "power up", "run the", "use the", "bring on"]
RUNNING_WORDS = ["running", "already", "is on", "are on", "while", "going", "kicked on", "came on", "just started",
                 "started", "with the"]


def _mentions(text: str):
    """[(position, machine)] for every machine mentioned, longest synonym wins."""
    found, taken = [], []
    pairs = sorted(((s, m) for m, ss in SYNONYMS.items() for s in ss), key=lambda x: -len(x[0]))
    for syn, m in pairs:
        for mt in re.finditer(r"\b" + re.escape(syn) + r"\b", text):
            span = range(mt.start(), mt.end())
            if any(set(span) & set(t) for t in taken):
                continue
            taken.append(span)
            found.append((mt.start(), m))
    return sorted(found)


def _seconds(text: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(seconds|second|secs|sec|s|minutes|minute|mins|min)\b", text)
    if m:
        v = float(m.group(1))
        return v * 60 if m.group(2).startswith("min") else v
    if re.search(r"\bjust (now|started|kicked|came)|moments? ago|a second ago\b", text):
        return 3.0
    if re.search(r"\bfew seconds\b", text):
        return 5.0
    return None


def keyword_parse(text: str) -> dict:
    t = " " + text.lower() + " "
    mentions = _mentions(t)
    if not mentions:
        return {"ok": False, "error": "No machine name found.", "parser": "keyword"}
    proposed = None
    for pos, m in mentions:                         # first machine right after a start word
        before = t[max(0, pos - 25):pos]
        if any(w in before for w in START_WORDS):
            proposed = m
            break
    if proposed is None:
        proposed = mentions[0][1]
    others = [m for _, m in mentions if m != proposed]
    secs = _seconds(t)
    last = None
    for pos, m in mentions:                         # a machine described as just started = last start
        if m == proposed:
            continue
        after = t[pos:pos + 40]
        if any(w in after for w in ["started", "kicked on", "came on", "switched on", "just"]) and secs is not None:
            last = m
    running = list(dict.fromkeys(others))
    return {"ok": True, "parser": "keyword", "proposed": proposed, "running": running,
            "last_start": last, "secs_since_last_start": secs, "error": ""}


def _api_key():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.strip().startswith("GROQ_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def llm_available() -> bool:
    return bool(_api_key())


SYSTEM_PROMPT = (
    "You convert a construction foreman's request into JSON. Machine ids: "
    + ", ".join(f"{m} ({cfg.MACHINES[m]['label']})" for m in cfg.MACHINE_NAMES)
    + ". Return ONLY a JSON object with keys: proposed (id of the machine they want to START), "
      "running (list of ids already running, not including proposed), last_start (id of a machine that "
      "started recently, or null), secs_since_last_start (number of seconds since that start, or null). "
      "Use only the ids listed. A 'water pump' or 'sump pump' is dewater_1."
)


def validate(d: dict) -> dict:
    names = set(cfg.MACHINE_NAMES)
    if d.get("proposed") not in names:
        raise ValueError(f"unknown machine {d.get('proposed')!r}")
    running = [m for m in (d.get("running") or []) if m in names and m != d["proposed"]]
    last = d.get("last_start") if d.get("last_start") in names else None
    secs = d.get("secs_since_last_start")
    secs = float(secs) if isinstance(secs, (int, float)) and 0 <= secs <= 3600 else None
    return {"proposed": d["proposed"], "running": list(dict.fromkeys(running)), "last_start": last,
            "secs_since_last_start": secs}


def llm_parse(text: str, timeout: float = 10.0) -> dict:
    body = {"model": os.environ.get("GROQ_MODEL", DEFAULT_MODEL), "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]}
    req = urllib.request.Request(GROQ_URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {_api_key()}",
                                          "Content-Type": "application/json",
                                          "User-Agent": "SurgeSense-student-project"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content = json.loads(resp.read().decode())["choices"][0]["message"]["content"]
    out = validate(json.loads(content))
    out.update(ok=True, parser="llm", error="")
    return out


def parse(text: str) -> dict:
    """Try the LLM if a key exists; otherwise (or on any error) use keywords."""
    if llm_available():
        try:
            return llm_parse(text)
        except Exception as exc:
            res = keyword_parse(text)
            res["error"] = f"AI parser unavailable ({type(exc).__name__}); used keyword parser instead."
            return res
    return keyword_parse(text)
