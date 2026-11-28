# Code walkthrough: read this before the live discussion

Judges will pick a piece of code, often the most sophisticated-looking part, and ask what it does, why it's there
and what would break if it changed. This file goes through every part. The six questions every team gets asked
are answered at the end.

## The flow in one picture
```
Open-Meteo weather (real) ─┐
                           ├─ simulator.py ─> 80k startup rows ─> train.py ─> surge_model.joblib
site_config.py (assumptions)┘   (+ hidden truth, never a feature)    (rules, LR, RF)      │
                                                                                          v
                         app.py ─> advisor.py / planner.py ─> predictor.py ─> model.predict_proba
```

## site_config.py: the assumptions
* Every number has a comment explaining it. If a judge asks "where does 6.5 come from?", the answer is there
  (direct-on-line motors draw about 6–8× their running current when starting).
* `background_kva()` is used by **both** the simulator and the app, so the app estimates load the same way the
  site is modelled.
* `TRIP_DOWNTIME_MIN = 60` comes from the brief. `FALSE_ALARM_COST_MIN = 2` is our assumption.

## weather.py
* `fetch_history()` builds a URL and downloads JSON with Python's built-in `urllib`. No key is needed.
* `clean_weather()` sorts the hours, removes duplicates, fills gaps of up to 3 hours and clips negative rain.
* `fetch_current()` **never raises an error.** It tries the live API, then the cached CSV (same month and hour),
  then a default. That's why the app doesn't crash without internet.

## simulator.py: the most likely place for questions
* `prepare_hourly()`: weather becomes site conditions (dust on the panels, trailer shading, solar kW, the real
  site temperature = reanalysis temperature + a hidden daily offset).
* `day_intervals()`: when each machine runs during one working day. The 07:00 rush and the restart after lunch
  are where the clustering happens.
* `make_row()`: the core of the "truth" for one startup:
  * `demand = existing load + surge + residual`. The residual is the part of earlier surges that hasn't died away
    yet: `excess × exp(-dt / tau)`.
  * `capacity = K × engine condition + battery help` (the battery only helps if it has charge and the inverter
    responds).
  * Trip if demand > capacity × (1 + noise), or on a steady overload above 110 kVA.
  * We store `k_crit`, the K value at which this startup would just trip. That makes calibration exact.
* `calibrate()`: chooses K so that exactly 4 routine startups in months 1–7 have `k_crit > K`.
* **Why the model can't just copy the formula:** it never sees the crane's lift weight, motor variation, engine
  condition, whether the inverter responded, the real site temperature or the exact residual. It only sees what
  a site logs.
* **What would break if you changed it:** a lower `WHAT_IFS_PER_WORKDAY` gives fewer trips to learn from. Removing
  the hidden factors would make the model learn the formula and score near-perfectly, which is meaningless.

## features.py
* `FEATURES` is the only list of model inputs. `LEAK_COLUMNS` lists prefixes that must never be inputs, and
  `train.check_no_leak()` stops training if one sneaks in.
* `scenario_row()` turns what a foreman enters into one model input row. The app, advisor and planner all use it.

## train.py
* `split()`: by month, never random. Random splitting would put near-identical moments from the same day into both
  train and test, which is leakage.
* Two rule baselines: the spec-sheet rule (load + starting kVA) and the overlap rule (which also adds the previous
  motor's surge if it started less than 10 s ago). Their limits are tuned on validation, so they get a fair chance.
* `make_forest()`: 300 trees, `min_samples_leaf=3` (stops trees memorising single rows), `max_features="sqrt"`.
* `best_threshold()`: tries 600 thresholds on the validation months and keeps the one with the lowest
  downtime-equivalent minutes.
* Model choice: if logistic regression is within 0.01 PR-AUC of the forest, keep the simpler model. Here it wasn't
  (0.093 vs 0.285 on validation).

## evaluate.py
* Runs once on test months 16–18. Produces the results table, the routine-days check, the injected-fault check,
  permutation importance, PR curves, the failure case and the drift experiment.
* `drift_experiment()`: for each month 13–18, compares the frozen model with one retrained on all earlier months.

## battery.py
* Replays the last 7 days of real hourly sunshine through the same battery equations as the simulator (charge from
  spare solar, 4 kW evening drain, clipped 5-100 %). Starting a week back at 50 % means the starting guess hardly
  matters by today. The result pre-fills the sidebar slider; a real reading can override it.

## predictor.py
* `risk()` is where `model.predict_proba` is called.
* `risk_with_range()`: each of the 300 trees votes. The 10th–90th percentile of the votes is shown as the spread.
* `out_of_range()`: warns when an input is outside the 1st–99th percentile of the training data.

## advisor.py: **the line where the model changes what the software does**
```python
if p >= predictor.threshold:   # <-- model output changes the product here
```
Below the threshold, the app says GO. At or above it, the app stops saying GO and asks the model again with
changes: wait 10/20/30… seconds, or switch off each non-critical machine (never the concrete pump). It recommends
the first option that brings the risk under the threshold.

## planner.py
* Tries every order of the machines (3 machines = 6 orders, 5 = 120) and several gap strategies. Each step is
  scored by the model, and the sequence risk is 1 − ∏(1 − p_step).
* **What we changed after first getting it working:** "take the quickest safe gap" alone was short-sighted. It once
  recommended a plan riskier than everyone starting at once. So we added fixed-gap strategies and rank by lowest
  sequence risk (quickest among those within 0.5 points).

## request_parser.py (optional)
* The keyword parser always works. The LLM parser is used only if `GROQ_API_KEY` is set, and its JSON is validated
  (only known machine names). On any error the app falls back to the keyword parser.
* Honest limitation: we wrote the 30-phrase test set while building the keyword parser, so its 100 % is optimistic.
  Ask someone else to write 20 new phrases and re-run `eval_parser.py`.

---

## The six questions every team is asked

**1. Show us a moment where your tool made a decision. Why did it decide that?**
Tab 1 defaults: crane, hoist and welder running; the hoist started 2 s ago; start the compressor; 07:00 in
December with the battery at 10 %. The model says WAIT at 5.7 % (threshold 4.7 %), while both rules say GO. The
"Why?" table shows the risk falls most if the last start were long ago, and the advice is "wait 10 s → 0.5 %".

**2. What would happen on a day with no sun at all?**
The battery is charged only by spare solar, so after grey days it is nearly flat and can't help the generator
through a surge. The app estimates the battery from the last 7 days of real sunshine (`src/battery.py`), so on a
dark week the estimate drops and the risk goes up; the planner then spaces starts further apart. Tab 3 shows it
across the whole build: the same startup is flagged on 0 % of summer days but 82-95 % of winter days.

**3. What does your product get wrong?**
Test-month failure: 14 Nov 2025, 09:16. The compressor started during a concrete pour (crane and pump running).
The model said 0.8 % → GO. It tripped, because that compressor drew 120 % of its spec-sheet surge, which nothing
on site measures. The consequence: the whole site is down for about an hour and the pour is at risk. It also caught
only 57 % of trips during the injected compressor fault.

**4. What did you change after you first got it working?**
(a) Removed the "wet stacking causes morning trips" headline. We had built that effect into the simulator, so the
model finding it would prove nothing. (b) Removed temperature derating, because we couldn't cite a manufacturer
curve. (c) Added a smarter "overlap rule" baseline so we weren't beating a strawman. (d) Fixed the planner, as
described above.

**5. Show us the line where the model's output changes what the software does.**
`src/advisor.py`: `if p >= predictor.threshold:`. Also `src/planner.py`, where every step's gap is chosen from
`predictor.risk(rows)`.

**6. Where did you use an AI assistant, what did you accept, what did you throw away?**
Answer in your own words. See section 12 of the document draft.
