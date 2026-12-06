#!/bin/bash
cd "$(dirname "$0")"
L=/workspace/results/logs
run() { n=$1; shift; [ -f /workspace/results/$n/metrics.json ] && return; python train.py --name $n "$@" > $L/$n.log 2>&1; }
run sp500_6cls --data sp500 --target label6 --n_train 300000 --n_val 50000 --epochs 2 --workers 28
for n in 10000 30000 100000 300000; do run size_$n --data sp500 --target up --n_train $n --n_val 30000 --n_test 100000 --epochs 3 --workers 28; done
for lr in 1e-4 1e-3; do run lr_$lr --data sp500 --target up --n_train 100000 --n_val 30000 --n_test 100000 --epochs 3 --lr $lr --workers 28; done
run scratch_100000 --data sp500 --target up --n_train 100000 --n_val 30000 --n_test 100000 --epochs 3 --scratch --workers 28
echo BDONE > $L/BDONE
