# SurgeSense — "Can I start it?"

**STRIPE Competition 2026–27 · Beam Dream · Galaxy (AI Development & Applied AI) · Sun or Diesel**

A trained machine-learning model predicts whether starting a machine on an off-grid construction site will **trip the
100 kVA diesel generator**. The app uses that prediction to say **GO / WAIT / STOP**, how long to wait, which machine to
switch off first, and in which **order** to start several machines.

---

## Quick start

**Language:** Python 3.11 (tested on 3.11.4, macOS). Any Python 3.10+ should work.
**Packages:** see `requirements.txt` (numpy, pandas, scikit-learn, joblib, streamlit, altair). All free.
**No API key is needed.** No GPU. The trained model is included, so you do not need to retrain.

### Mac / Linux
```bash
cd "path/to/this/folder"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
(On a Mac you can instead double-click `setup_mac.command`, which does all of this and runs the tests.)

### Windows
```bat
cd path\to\this\folder
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. **Start with tab 1 “Can I start it?”** (the main path).

| Tab | What it's for | Brief requirement |
|---|---|---|
| 1 · Can I start it? | GO / WAIT / STOP for one startup, plus model-checked "what to do instead" | #5 model drives the product, #7 interface |
| 2 · Plan the morning | best order and gaps for starting up to 5 machines | extra |
| 3 · Which months are risky? | one startup checked on every working day of the 18-month build | extra |
| 4 · The data | sources, volume, cleaning, split, hidden factors, assumptions | #4 documented data |
| 5 · How good is the model? | metric, baselines, failure case (fixed results from training) | #6 honest evaluation |
| 6 · Ask in words | optional plain-English request (free Groq API or offline keywords) | extra |

The sidebar's **battery level is estimated from the last 7 days of real sunshine** (Open-Meteo, live), using the
same battery equations as the simulator (`src/battery.py`). You can override it with a real reading.

### Optional commands
| Command | What it does | Time |
|---|---|---|
| `python run_pipeline.py` | Rebuilds everything: weather → simulation → training → evaluation | ~1–2 min |
| `python run_pipeline.py --refetch` | Same, but downloads the weather again from Open-Meteo | ~2 min |
| `python tests/test_smoke.py` | 7 quick checks (model loads, no leakage, offline weather, battery, planner, parser) | seconds |
| `python eval_parser.py` | Accuracy of the optional plain-English parser | seconds |

If the saved model can't be loaded (e.g. a different scikit-learn version), the app says so and offers a
**“Train the model now”** button instead of crashing.

---

## Offline / no-internet behaviour
* Live weather fails → the sidebar shows **“Offline”** and uses typical conditions from the cached history
  (`data/weather_toronto_hourly.csv`); the battery estimate uses the same week from the most recent year in that
  history. Everything else works.
* No Groq key or no internet → tab 5 uses the offline keyword parser and says so. The trip model is unaffected.

## Optional free AI key (tab 5 only)
Tab 5 lets a foreman type a request in plain English. It works offline with a keyword parser. To try the LLM
parser: get a free key at https://console.groq.com (free tier, no card), copy `.env.example` to `.env`, paste the key.
**Never put `.env` in the ZIP.** The LLM only turns words into inputs — it never predicts trips.

---

## What's in the folder
```
app.py               Streamlit app (5 tabs)
run_pipeline.py      one command to rebuild data, model and results
setup_mac.command    double-click setup for Mac
eval_parser.py       measures the plain-English parser
src/
  site_config.py     EVERY assumption about the site, with the reason for each number
  weather.py         Open-Meteo download, cleaning, live weather + last 7 days, offline fallback
  battery.py         battery estimate from real recent sunshine
  simulator.py       real weather -> simulated site -> startup events + hidden "truth"
  features.py        the model's inputs (only things a site could log)
  train.py           rule baselines, logistic regression, random forest, time-based split
  evaluate.py        test-set metrics, failure case, injected fault, drift experiment
  predictor.py       loads the model; risk + tree spread + "outside training range" warning
  advisor.py         GO/WAIT/STOP, how long to wait, what to switch off  <- model drives the product
  planner.py         startup-order planner (scores every order with the model)
  request_parser.py  optional plain-English parser (keyword / Groq LLM)
data/                weather (real), scenarios + hourly log (simulated), calibration.json
models/              surge_model.joblib (trained model + thresholds)
results/             metrics.json, test_predictions.csv
tests/               smoke tests + parser test set
docs/                code walkthrough (read before the live discussion)
make_submission_zip.command   double-click to build the competition ZIP on your Desktop
```

## How the data was made (hybrid: real weather driving a modelled site)
1. **Real:** 13,152 hours of Toronto weather, 1 Jun 2024 – 30 Nov 2025 (temperature, rain, solar radiation, cloud)
   from the Open-Meteo historical API (reanalysis data, not a sensor on a real site). Toronto is our assumption —
   the brief doesn't say where the site is.
2. **Simulated, assumptions documented in `src/site_config.py`:** an 18-month build (month 7 = December 2024).
   Weather drives heating, dewatering pumps after rain, solar output, battery charge and floodlights. Every
   motor start is simulated second by second, including overlapping surges.
3. **Hidden factors** the model never sees (so it can't learn our formula back): crane lift weight, motor-to-motor
   variation, whether the battery inverter actually helped, engine condition between services, sensor noise,
   missing battery readings, and a compressor fault injected only in month 17.
4. **Scenario-rate calibration (not validation):** the generator's surge capability was set so the site's normal
   routine trips **4 times in months 1–7**, the one number in the brief.
5. **80,117 startup rows:** 41,118 routine starts + 38,999 “what if I start X now?” questions.
6. **Split by month, never random:** train months 1–12, validation 13–15, test 16–18.

## Results (test months 16–18, 175 trips, never seen in training)
Metric chosen before building: **downtime-equivalent minutes** = missed trips × 60 min + false alarms × 2 min.

| Method | Trips caught | False alarms | PR-AUC | Downtime-equiv. (min) |
|---|---|---|---|---|
| Today: no warning | 0 / 175 | 0 | – | 10,500 |
| Spec-sheet rule (baseline) | 29 / 175 | 144 | 0.144 | 9,048 |
| Engineer's overlap rule (baseline) | 92 / 175 | 426 | 0.182 | 5,832 |
| Logistic regression | 145 / 175 | 1,294 | 0.299 | 4,388 |
| **Random forest (chosen)** | **148 / 175** | **606** | **0.535** | **2,832** |

* Routine days only (6,723 real starts, 65 days, 10 trips): the model warned before 6 with 0.51 false alarms/day;
  the overlap rule caught 2 with 0.14/day.
* Injected compressor fault (never seen): caught 57 % of those trips vs 93 % normally.
* Drift experiment: retraining every month did **not** beat the model frozen after month 12
  (3,954 vs 3,916 downtime-equivalent minutes over months 13–18). An honest negative result.

## Credits
* Weather data by **Open-Meteo.com** (CC BY 4.0) — https://open-meteo.com
* scikit-learn, pandas, NumPy, joblib, Streamlit, Altair (open-source libraries)
* Groq free tier (optional, tab 5 only)
* Code written with help from an AI assistant (Claude) — see section 12 of the document.

**Disclaimer:** decision-support prototype trained on a simulated site. It does not replace generator protection
equipment or a qualified electrician.
