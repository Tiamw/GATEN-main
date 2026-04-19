#!/bin/bash
# ============================================================
# ETTm1 TimesNet + GeoHCAN 各 pred_len 最优配置汇总
# ============================================================
# 架构: TimesNet Backbone(d_model=16) → 残差修正模式
#   y_base = base_projection(features)          TimesNet 自身预测
#   geo_in = FusedAdapter(raw=x_norm, feat)     Raw(7→32) + Feat(16→32) 双流融合
#   delta  = Head(GeoHCAN(geo_in)) * res_gate   ReZero 门控修正量
#   output = (y_base + delta) → RevIN denorm
#
# 纯净 TimesNet 基线: 96=0.356, 192=0.393, 336=0.463, 720=0.524 (avg=0.434)
# GeoHCAN 最优:       96=0.332, 192=0.382, 336=0.410, 720=0.478 (avg=0.401)
# 提升:               -6.7%     -2.9%    -11.4%     -8.8%  (avg=-7.6%)
#
# 注: ETTm1 分钟级数据，几何结构更强，全部四个pred_len均有改善
#     720 需极低LR(5e-5)+type1衰减，与ETTh2(高LR)策略相反
# ============================================================

# --- pred_len=96 | MSE=0.332 | LR=1e-4, lradj=type1, lambda_latent=0.005 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'ETTm1_Times_96' --model_id ETTm1_Times_96

# --- pred_len=192 | MSE=0.382 | LR=1e-4, lradj=6, lambda_latent=0.01, patience=5 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.01 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj 6 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ETTm1_Times_192' --model_id ETTm1_Times_192

# --- pred_len=336 | MSE=0.410 | LR=2e-4, lradj=6, lambda_latent=0.005, patience=5 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0002 --lradj 6 \
  --train_epochs 10 --patience 5 --batch_size 32 \
  --itr 1 --des 'ETTm1_Times_336' --model_id ETTm1_Times_336

# --- pred_len=720 | MSE=0.478 | LR=5e-5, lradj=type1, lambda_latent=0.005, patience=3 ---
python -u run.py \
  --is_training 1 --model TimesNet --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.00005 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'ETTm1_Times_720' --model_id ETTm1_Times_720
