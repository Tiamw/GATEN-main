#!/bin/bash
# ============================================================
# ETTh2 TimesNet + GeoHCAN 各 pred_len 最优配置汇总
# ============================================================
# 架构: TimesNet Backbone(d_model=16) → 残差修正模式
#   y_base = base_projection(features)          TimesNet 自身预测
#   geo_in = FusedAdapter(raw=x_norm, feat)     Raw(7→32) + Feat(16→32) 双流融合
#   delta  = Head(GeoHCAN(geo_in)) * res_gate   ReZero 门控修正量
#   output = (y_base + delta) → RevIN denorm
#
# 纯净 TimesNet 基线: 96=0.312, 192=0.395, 336=0.470, 720=0.491 (avg=0.417)
# GeoHCAN 最优:       96=0.329, 192=0.391, 336=0.433, 720=0.404 (avg=0.389)
# 提升:               +5.6%     -0.8%     -8.0%    -17.7%  (avg=-6.7%)
#
# 注: pred_len=96 基线 0.312 超越论文标准 TimesNet(d_model=64) 的 0.340
#     插件在此极强基线上增益有限; 192/336/720 均有显著改善
# ============================================================

# --- pred_len=96 | MSE=0.329 | LR=1e-4, lradj=type1, lambda_latent=0.005 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'ETTh2_Times_96' --model_id ETTh2_Times_96

# --- pred_len=192 | MSE=0.391 | LR=1e-4, lradj=6, lambda_latent=0.01, patience=5 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.01 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj 6 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ETTh2_Times_192' --model_id ETTh2_Times_192

# --- pred_len=336 | MSE=0.433 | LR=2e-4, lradj=6, patience=5 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0002 --lradj 6 \
  --train_epochs 10 --patience 5 --batch_size 32 \
  --itr 1 --des 'ETTh2_Times_336' --model_id ETTh2_Times_336

# --- pred_len=720 | MSE=0.404 | LR=2e-4, lradj=6, lambda_latent=0.01, 12ep, patience=5 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.01 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0002 --lradj 6 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ETTh2_Times_720' --model_id ETTh2_Times_720
