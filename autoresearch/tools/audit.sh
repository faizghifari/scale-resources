#!/usr/bin/env bash
# Final-build audit: fails if any [PH:...] survives, or verify_phm fails.
set -euo pipefail
cd "$(dirname "$0")/.."

python tools/verify_phm.py

if grep -n '\[PH:' report/report.md; then
  echo "AUDIT FAIL: unresolved [PH:] placeholders remain (listed above)."
  exit 1
fi
echo "AUDIT PASS: no [PH:] placeholders; all [PHM:] verified."
