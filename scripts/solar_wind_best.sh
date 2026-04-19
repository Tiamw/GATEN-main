#!/bin/bash
# ============================================================
# Solar Wind 各 pred_len 配置 (Informer + GeoHCAN 插件)
# ============================================================
# 数据集: solar_wind.csv (61368 samples, 5 features, hourly)
# seq_len=96, label_len=48, pred_len=[96, 192, 336, 720]
# 插件参数沿用 ETTh1 best 配置
# ============================================================

# ===== pred_len=96 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/solar_wind/ --data_path solar_wind.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 5 --dec_in 5 --c_out 5 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'solar_best_96' --model_id solar_96 && \

# ===== pred_len=192 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/solar_wind/ --data_path solar_wind.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 5 --dec_in 5 --c_out 5 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'solar_best_192' --model_id solar_192 && \

# ===== pred_len=336 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/solar_wind/ --data_path solar_wind.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 5 --dec_in 5 --c_out 5 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'solar_best_336' --model_id solar_336 && \

# ===== pred_len=720 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/solar_wind/ --data_path solar_wind.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 5 --dec_in 5 --c_out 5 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'solar_best_720' --model_id solar_720
