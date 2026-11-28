# Three-page document: DRAFT with real numbers
*Rewrite sections 2 and 12 in your own words (the brief requires it), fill in section 1, and add the screenshot in
section 5. Keep it to three pages.*

## 1 · Team information
Team name: ____ · Members: ____ · Coach: ____ · Franchise: ____ · Country: Canada

## 2 · The problem you found *(rewrite in your own words)*
The site's generator has tripped four times in seven months when machines started close together, and nobody
can say what those four occasions had in common. Today there is no rule at all: whoever needs a machine switches
it on. A spec-sheet check (current load + the machine's starting kVA) misses most trips, because the risk depends
on things it ignores: a motor that started a few seconds earlier and is still surging, how charged the battery is
(dark winter mornings leave it flat), and how long since the engine was serviced. We ask: **before a machine is
started, can a trained model warn that this start will trip the generator, and say what to do instead?**

## 3 · Why it matters
The brief says each trip costs about **an hour of site-wide downtime with the crew standing around**. If it happens
during a concrete pour, the pour (which cannot be interrupted) and the work around it are ruined. The people
affected are the foreman and operators, the crew, and the site manager who pays. Assumptions: a missed trip costs
60 min and a false alarm costs about 2 min of someone waiting. Site located in Toronto (the brief doesn't say
where). All machine ratings are in `src/site_config.py`, each with its reason.

## 4 · Your solution
SurgeSense is a Streamlit app for the foreman. **Tab 1:** pick what's running and what you want to start, and get
**GO / WAIT / STOP** with the trip risk, plus model-checked alternatives ("wait 10 s", "switch off the crane
first") and what the simple rules would have said. **Tab 2:** a startup planner that tries every order and gap for
up to 5 machines. **Tab 3:** the same startup checked on every working day of the 18-month build, with that day's real weather and battery level, to show which months are risky (plus a retraining experiment). **Tab 4:** honest performance and failure
case. **Tab 5:** optional plain-English request. It uses live weather (Open-Meteo, no key) and keeps working
offline.

## 5 · Main screenshot or system diagram
*[Insert a screenshot of tab 1 showing WAIT.]* Caption: "Crane, hoist and welder running; the hoist started 2 s
ago. Both rules say GO; SurgeSense says WAIT (5.7 %) and recommends waiting 10 s (0.5 %)."

## 6 · What the model does
**Family:** Prediction from data (supervised classification, random forest).
**Inputs (only things a site can log):** which machine is starting, which are running, generator load meter,
seconds since the last start and which machine it was, battery %, solar kW, temperature, hour, hours since
service, light-load hours last week, rain in 24 h, and spec-sheet starting kVA.
**Output:** probability that this start trips the generator. The app turns it into GO / WAIT / STOP using a
threshold chosen on validation months.

## 7 · Your data
**Hybrid.** Real: 13,152 hours of Toronto weather (1 Jun 2024 – 30 Nov 2025), Open-Meteo historical API
(reanalysis data, CC BY 4.0). Simulated: an 18-month build driven by that weather. Weather drives heating, rain
drives dewatering pumps, sun drives solar and battery charge. Motor starts are simulated second by second.
**Hidden factors** the model never sees: crane lift weight, motor variation, inverter response, engine condition,
site vs reanalysis temperature, noise, 5 % missing battery readings, and a compressor fault in month 17 only.
**Scenario-rate calibration** (not validation): generator surge capability K = 206 kVA, set so the normal routine
trips 4 times in months 1–7, matching the brief.
**Volume:** 80,117 startup rows (41,118 routine + 38,999 "what-if" questions).
**Cleaning:** sorted, de-duplicated, gaps ≤ 3 h interpolated, negative values clipped.
**Split by month (never random):** train 1–12 (53,578 rows, 688 trips), validation 13–15 (13,316 rows, 44 trips),
test 16–18 (13,223 rows, 175 trips).

## 8 · Model choice
We compared a random forest with logistic regression and two rules (spec-sheet, and an overlap rule that adds the
previous motor's surge if it started < 10 s ago). Trips depend on **combinations** (a recent start × low battery ×
high load), which trees capture and a straight-line model doesn't. Validation PR-AUC: forest 0.285 vs logistic
0.093. We would have kept the simpler model if it had come within 0.01.

## 9 · Results (test months 16–18, never used for any choice)
Metric chosen before building: **downtime-equivalent minutes** = missed trips × 60 + false alarms × 2.

| Method | Caught (of 175) | False alarms | PR-AUC | Minutes |
|---|---|---|---|---|
| Today (no warning) | 0 | 0 | – | 10,500 |
| Spec-sheet rule | 29 | 144 | 0.144 | 9,048 |
| Overlap rule | 92 | 426 | 0.182 | 5,832 |
| Logistic regression | 145 | 1,294 | 0.299 | 4,388 |
| **Random forest** | **148** | **606** | **0.535** | **2,832** |

On the normal routine only (65 days, 10 trips), it warned before 6 trips with 0.5 false alarms a day. Drift
experiment: retraining monthly did **not** beat the frozen model (3,954 vs 3,916 minutes). The site changed, but
not in a way the frozen model couldn't handle.

## 10 · How the model drives the product
`src/advisor.py`: `if p >= predictor.threshold:`. The app stops saying GO and re-asks the model with changes
(waiting longer, switching one machine off) to find a safe option. The planner (`src/planner.py`) chooses every
order and gap from the model's predictions. In our example the planner cut the risk from 7.3 % (everyone at once)
to 0.3 % in 15 seconds.

## 11 · Where it gets it wrong
14 Nov 2025, 09:16, during a concrete pour (crane and pump running): start the compressor. The model gave 0.8 % and
said GO. **It tripped**, because the compressor drew 117 kVA to start, 120 % of its spec sheet. That's motor
variation the site doesn't measure. **Cost on site:** about an hour of downtime and a ruined pour. Also, for the
injected compressor fault (never seen in training) it caught only 57 % of trips vs 93 % normally. A fix would be
to log starting current per machine.

## 12 · Creative features and AI assistance *(write honestly, in your own words)*
**Beyond the requirements:** a startup-order planner; model-checked "what to do instead"; tree-vote uncertainty
and an "outside training range" warning; a smarter overlap-rule baseline; an injected-fault stress test; a
static-vs-retrained drift experiment; live weather with an offline fallback; an optional plain-English parser.
**AI assistance:** we used Claude to write most of the code and ChatGPT to critique the plan. *Say what you
checked and understood.* **Rejected:** the AI's first idea of headlining "overnight wet stacking causes morning
trips". We realised it was circular, because the simulator contained that assumption, so the model finding it
proved nothing. We also rejected an uncited temperature-derating percentage.
