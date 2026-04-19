#!/bin/bash
# ============================================================
# ETTm2 TimesNet + GeoHCAN 各 pred_len 最优配置汇总
# ============================================================
# 架构: TimesNet Backbone(d_model=16) → 残差修正模式
#
# 纯净 TimesNet 基线: 96=0.184, 192=0.251, 336=0.353, 720=0.410 (avg=0.300)
# GeoHCAN 最优:       96=0.185, 192=0.248, 336=0.308, 720=0.412 (avg=0.288)
# 提升:               +0.4%     -1.4%    -12.7%     +0.3%  (avg=-3.8%)
#
# 注: 96 基线 0.184 已超越论文 TimesNet(d_model=64) 的 0.187
#     336 type1衰减防止codebook退化,改善翻倍; 720 基线已接近论文上限
# ============================================================

# --- pred_len=96 | MSE=0.185 | LR=1e-4, lradj=type1 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'ETTm2_Times_96' --model_id ETTm2_Times_96

# --- pred_len=192 | MSE=0.248 | LR=1e-4, lradj=6, lambda_latent=0.01 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.01 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj 6 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ETTm2_Times_192' --model_id ETTm2_Times_192

# --- pred_len=336 | MSE=0.308 | LR=1e-4, type1 (codebook稳定,改善翻倍) ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'ETTm2_Times_336_v2' --model_id ETTm2_Times_336_v2

# --- pred_len=720 | MSE=0.412 | LR=2e-5, type1, lambda_latent=0.001 ---
# 注: 基线0.410已接近论文上限, 最佳v2a仅+0.3%(基本持平)
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.001 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.00002 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'ETTm2_Times_720_v2a' --model_id ETTm2_Times_720_v2a
