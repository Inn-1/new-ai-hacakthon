#!/bin/bash
# Double-click this file (Mac) to set up SurgeSense and start the app.
# It creates a private Python environment in .venv, installs the packages,
# downloads the real weather, trains the model, runs the tests and opens the app.
cd "$(dirname "$0")" || exit 1
LOG="setup_log.txt"
{
  echo "=== SurgeSense setup $(date) ==="
  PY=$(command -v python3)
  echo "python: $PY  $($PY --version 2>&1)"
  if [ ! -d .venv ]; then "$PY" -m venv .venv || { echo "FAILED: could not create .venv"; exit 1; }; fi
  source .venv/bin/activate
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt -q || { echo "FAILED: pip install"; exit 1; }
  python -m pip freeze | grep -iE "^(numpy|pandas|scikit-learn|joblib|streamlit|altair)==" > installed_versions.txt
  echo "--- installed versions:"; cat installed_versions.txt
  if [ ! -f models/surge_model.joblib ]; then
    python run_pipeline.py || { echo "FAILED: pipeline"; exit 1; }
  fi
  python tests/test_smoke.py || { echo "FAILED: tests"; exit 1; }
  python eval_parser.py
  echo "=== SETUP OK - starting the app ==="
} 2>&1 | tee "$LOG"
grep -q "SETUP OK" "$LOG" || { echo "Setup failed - see setup_log.txt"; read -r -p "Press Enter to close"; exit 1; }
source .venv/bin/activate
streamlit run app.py
