#!/usr/bin/env bash
# Pull the run results and analysis inputs from taco into research/dv/results/
# (git-ignored; per-document loss arrays make them bulky and they are regenerable).
#
#   research/dv/sync.sh
set -euo pipefail
DV=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DV/results"
ssh taco 'rm -rf ~/s4_in/sync && mkdir -p ~/s4_in/sync &&
  docker cp faiz:/root/s4/dv/results ~/s4_in/sync/ &&
  for f in $(docker exec faiz bash -c "ls /root/s4/dv/d3_plan_*.json 2>/dev/null"); do
    docker cp faiz:$f ~/s4_in/sync/results/; done'
ssh taco 'tar -C ~/s4_in/sync/results -cf - .' | tar -C "$DV/results" -xf -
echo "synced $(ls "$DV/results" | wc -l) files into $DV/results"
