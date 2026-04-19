#!/bin/bash
# ================================================================
# GeoHCAN 消融实验 — ETTh1, pred_len=336
# ================================================================
# 所有步骤统一超参: lr=1e-4, dropout=0.05
# 无超参混淆, 仅测试架构贡献
#
#   步骤                | 投影+质心 | Offset MLP | 不确定性模块
#   --------------------|----------|------------|-------------
#   1. Baseline         |    ✗     |     ✗      |      ✗
#   2. +Geo Routing     |    ✓     |     ✗      |      ✗
#   3. +Reconstruction  |    ✓     |     ✓      |      ✗
#   4. Full GeoHCAN     |    ✓     |     ✓      |      ✓
#
# Baseline MSE=1.258  →  Full GeoHCAN MSE=1.036  (-17.6%)
# ================================================================

LOG="ablation_etth1_336.log"
echo "========== Ablation Study: ETTh1 pred_len=336 ==========" | tee $LOG
echo "Start: $(date)" | tee -a $LOG

STRUCT="--is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 --itr 1"

GEO_COMMON="--num_fine 4 --d_proj 16 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0"

# ===== 1. Baseline: 纯 Informer =====
echo -e "\n\n========== [1/4] Baseline (Pure Informer) ==========" | tee -a $LOG
python -u run.py $STRUCT \
  --no_geohcan \
  --des 'abl_baseline' --model_id abl_etth1_336_baseline 2>&1 | tee -a $LOG

# ===== 2. +Geometric Routing: 投影+质心, 无offset, 无不确定性 =====
echo -e "\n\n========== [2/4] +Geometric Routing ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 1 --no_dynamic_T 1 --gate_power 0 \
  --lambda_ortho 0 --lambda_latent 0 \
  --des 'abl_geo_route' --model_id abl_etth1_336_geo_route 2>&1 | tee -a $LOG

# ===== 3. +Reconstruction: 加 offset MLP =====
echo -e "\n\n========== [3/4] +Reconstruction ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 0 --no_dynamic_T 1 --gate_power 0 \
  --lambda_ortho 0 --lambda_latent 0 \
  --des 'abl_recon' --model_id abl_etth1_336_recon 2>&1 | tee -a $LOG

# ===== 4. Full GeoHCAN: 加 Dynamic T + Gate + Losses =====
echo -e "\n\n========== [4/4] Full GeoHCAN ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 0 --no_dynamic_T 0 --gate_power 2 \
  --lambda_ortho 0.001 --lambda_latent 0.001 \
  --des 'abl_full' --model_id abl_etth1_336_full 2>&1 | tee -a $LOG

echo -e "\n\n========== All done: $(date) ==========" | tee -a $LOG
echo "Results saved to $LOG"
