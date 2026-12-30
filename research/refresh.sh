#!/usr/bin/env bash
# Re-derive the workspace state from disk and rebuild every view.
# Run after training a model, writing a dataset, or editing registry/*.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

"$PY" research/scan.py "$@"
"$PY" research/build_dashboard.py
"$PY" research/status.py check || echo "^ registry drift -- fix registry/*.yaml"
echo
echo "next up:"
"$PY" research/status.py next
