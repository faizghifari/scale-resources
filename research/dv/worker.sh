#!/bin/bash
# GPU worker: claims queue/*.json (atomic mv), runs it, files it under done/ or failed/.
# A spec named score__*.json holds {"score": [model_dir, lang, comp, out_npy]}.
# Stops when dv/STOP exists. Usage: worker.sh <gpu>
GPU=$1
D=/root/s4/dv
PY=/root/venv-train/bin/python
mkdir -p $D/queue $D/running $D/done $D/failed $D/logs
cd /root/s4
while [ ! -e $D/STOP ]; do
  job=""
  for f in $(ls $D/queue/*.json 2>/dev/null | sort); do
    b=$(basename $f)
    if mv $f $D/running/$b 2>/dev/null; then job=$b; break; fi
  done
  if [ -z "$job" ]; then sleep 20; continue; fi
  name=${job%.json}
  if [[ $name == score__* ]]; then
    args=$($PY -c "import json,sys;print(' '.join(json.load(open('$D/running/$job'))['score']))")
    CUDA_VISIBLE_DEVICES=$GPU $PY $D/train_mix.py score $args > $D/logs/$name.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=$GPU $PY $D/train_mix.py train $D/running/$job > $D/logs/$name.log 2>&1
  fi
  if [ $? -eq 0 ]; then mv $D/running/$job $D/done/; else mv $D/running/$job $D/failed/; fi
done
