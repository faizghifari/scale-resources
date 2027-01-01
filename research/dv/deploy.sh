#!/usr/bin/env bash
# Copy the committed data-value code to taco and record which commit it is.
#
#   research/dv/deploy.sh            scripts only (safe while workers run)
#   research/dv/deploy.sh --worker   also worker.sh (only with every worker stopped:
#                                    bash reads a running script lazily, so
#                                    overwriting it can break the live loop)
#
# Refuses to deploy uncommitted changes, so every result's "code" field
# (train_mix.py reads dv/CODE_VERSION) names a commit that really holds the code.
set -euo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"
FILES=(research/dv/pretok.py research/dv/train_mix.py research/dv/make_specs.py
       research/dv/features.py research/dv/mixes.py research/dv/analyze.py
       research/dv/cpt_ceiling.py research/dv/ceiling.py research/dv/rescore.py
       src/scaleres/dataprep/filter_synthetic.py)
[[ "${1:-}" == "--worker" ]] && FILES+=(research/dv/worker.sh)
if ! git diff --quiet HEAD -- "${FILES[@]}"; then
  echo "uncommitted changes in:" >&2; git diff --stat HEAD -- "${FILES[@]}" >&2; exit 1
fi
REV=$(git rev-parse --short HEAD)
ssh taco 'mkdir -p ~/s4_in/deploy && rm -f ~/s4_in/deploy/*'
scp -q "${FILES[@]}" taco:~/s4_in/deploy/
ssh taco "echo $REV > ~/s4_in/deploy/CODE_VERSION && docker cp ~/s4_in/deploy/. faiz:/root/s4/dv/"
echo "deployed $REV: ${FILES[*]##*/}"
