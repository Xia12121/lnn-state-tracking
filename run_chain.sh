#!/bin/bash
set -u
cd /root/Project
LOG=logs/chain.log
echo "[chain] start at $(date)" >> $LOG
python3 -u -m src.run_all --task parity --models CfC-mini CfC-fixed-tau CfC-linear CfC-input-dep-only --hidden 64 --epochs 60 --seeds 42 123 456 --train-samples 15000 --val-samples 3000 --track-eigenvalues --wandb-project lnn-state-tracking --wandb-group phase4-cfc-ablations >> logs/phase4_ablations.log 2>&1
echo "[chain] phase4 done at $(date)" >> $LOG
python3 -u -m src.run_all --task mod3 --hidden 64 --epochs 60 --seeds 42 123 456 --train-samples 15000 --val-samples 3000 --wandb-project lnn-state-tracking --wandb-group phase2-mod3 >> logs/phase2_mod3.log 2>&1
echo "[chain] mod3 done at $(date)" >> $LOG
python3 -u -m src.run_all --task mod5 --hidden 64 --epochs 60 --seeds 42 123 456 --train-samples 15000 --val-samples 3000 --wandb-project lnn-state-tracking --wandb-group phase2-mod5 >> logs/phase2_mod5.log 2>&1
echo "[chain] mod5 done at $(date)" >> $LOG
python3 -u -m src.run_all --task dyck1 --hidden 64 --epochs 60 --seeds 42 123 456 --train-samples 15000 --val-samples 3000 --wandb-project lnn-state-tracking --wandb-group phase2-dyck1 >> logs/phase2_dyck1.log 2>&1
echo "[chain] dyck1 done at $(date)" >> $LOG
python3 -u -m src.run_all --task parity --models CfC LTC LSTM GRU Mamba Mamba-neg --hidden 64 --epochs 60 --seeds 42 123 456 --train-samples 15000 --val-samples 3000 --train-lengths 40 --test-lengths 20 40 80 160 256 512 --wandb-project lnn-state-tracking --wandb-group phase3-lengen-parity >> logs/phase3_lengen.log 2>&1
echo "[chain] phase3 done at $(date)" >> $LOG
echo "[chain] ALL PHASES DONE at $(date)" >> $LOG
