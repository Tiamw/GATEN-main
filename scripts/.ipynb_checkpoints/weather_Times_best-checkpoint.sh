#!/bin/bash
# ============================================================
# Weather TimesNet + GeoHCAN 各 pred_len 最优配置汇总
# ============================================================
# 架构: TimesNet Backbone(d_model=16) → 残差修正模式
#   y_base = base_proj(features)          TimesNet 自身预测
#   geo_in = TemporalConvAdapter(C=21→32) 时序卷积适配器
#   delta  = Head(GeoHCAN(geo_in)) * res_gate   ReZero 门控修正量
#   output = (y_base + delta) → RevIN denorm
#
# 纯净 TimesNet 基线: 96=0.172, 192=0.223, 336=0.282, 720=0.355 (avg=0.258)
# GeoHCAN 最优:       96=0.168, 192=0.215, 336=0.280, 720=0.352 (avg=0.254)
# 提升:               -2.3%     -3.4%     -0.7%     -0.9%  (avg=-1.8%)
#
# 论文 TimesNet(d_model=64): 96=0.172, 192=0.219, 336=0.280, 720=0.365
# 注: 96 GeoHCAN(0.168) 超越论文全尺寸模型(0.172)
#     192 GeoHCAN(0.215) 超越论文(0.219), num_fine=4最优
#     336 GeoHCAN(0.280) 追平论文; 720 基线已超论文(-2.6%)
#     Weather 21维特征, 数据量~52k, 使用 TemporalConvAdapter
# ============================================================

# --- pred_len=96 | MSE=0.168 | LR=1e-4, type1 ---
python -u run.py \
  --is_training 1 --model TimesNet --data custom \
  --root_path ./dataset/weather/ --data_path weather.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'Weather_Times_96' --model_id Weather_Times_96

# --- pred_len=192 | MSE=0.215 | num_fine=4, LR=2e-4, type1 (Ev利用率90%, 超越论文0.219) ---
python -u run.py \
  --is_training 1 --model TimesNet --data custom \
  --root_path ./dataset/weather/ --data_path weather.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 4 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0002 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'Weather_Times_192_nf4' --model_id Weather_Times_192_nf4

# --- pred_len=336 | MSE=0.280 | LR=1e-4, lradj=6 (追平论文d=64的0.280) ---
python -u run.py \
  --is_training 1 --model TimesNet --data custom \
  --root_path ./dataset/weather/ --data_path weather.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 8 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj 6 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'Weather_Times_336_v2' --model_id Weather_Times_336_v2

# --- pred_len=720 | MSE=0.352 | num_fine=4, LR=1e-4, type1 (codebook健康: maxSim=0.12, T=0.87) ---
# 注: num_fine=4解决了nf8时codebook崩溃(maxSim~0.4)的问题
#     基线0.355已超论文(0.365)
python -u run.py \
  --is_training 1 --model TimesNet --data custom \
  --root_path ./dataset/weather/ --data_path weather.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 21 --dec_in 21 --c_out 21 \
  --d_model 16 --d_ff 32 --e_layers 2 \
  --dropout 0.1 --top_k 5 --num_kernels 6 \
  --geohcan_d_model 32 --d_proj 16 --num_fine 4 \
  --lambda_latent 0.005 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --learning_rate 0.0001 --lradj type1 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'Weather_Times_720_nf4' --model_id Weather_Times_720_nf4
