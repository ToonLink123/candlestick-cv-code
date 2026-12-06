#!/bin/bash
cd "$(dirname "$0")"
L=/workspace/results/logs
while pgrep -f 'name abl_CV_20' > /dev/null; do sleep 10; done
run() { n=$1; shift; [ -f /workspace/results/$n/metrics.json ] && return; python train.py --name $n "$@" > $L/$n.log 2>&1; }
run abl_CVI_20 --data render --variant CVI --window 20 --target ds_up --n_train 300000 --n_val 50000 --epochs 2 --workers 36
for w in 5 60; do run abl_CVI_${w} --data render --variant CVI --window $w --target ds_up --n_train 300000 --n_val 50000 --epochs 2 --workers 36; done
echo ADONE > $L/ADONE
