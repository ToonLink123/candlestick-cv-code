#!/bin/bash
set -x
cd "$(dirname "$0")"
L=/workspace/results/logs; mkdir -p $L
run() { n=$1; shift; [ -f /workspace/results/$n/metrics.json ] && return; python train.py --name $n "$@" > $L/$n.log 2>&1; }

run pattern_cnn --data pattern --epochs 6 --evals_per_epoch 1 --lr 1e-3

run sp500_up --data sp500 --target up --epochs 3 --n_val 50000

for v in C CV CVI; do run abl_${v}_20 --data render --variant $v --window 20 --target ds_up --n_train 300000 --n_val 50000 --epochs 2; done
for w in 5 60; do run abl_CVI_${w} --data render --variant CVI --window $w --target ds_up --n_train 300000 --n_val 50000 --epochs 2; done

run sp500_6cls --data sp500 --target label6 --n_train 300000 --n_val 50000 --epochs 2

for n in 10000 30000 100000 300000; do run size_$n --data sp500 --target up --n_train $n --n_val 30000 --n_test 100000 --epochs 3; done
for lr in 1e-4 1e-3; do run lr_$lr --data sp500 --target up --n_train 100000 --n_val 30000 --n_test 100000 --epochs 3 --lr $lr; done
run scratch_100000 --data sp500 --target up --n_train 100000 --n_val 30000 --n_test 100000 --epochs 3 --scratch
echo ALLDONE > $L/ALLDONE
