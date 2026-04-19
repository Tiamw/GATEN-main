#!/bin/bash
# ============================================================
# ETTh1 FEDformer + GeoHCAN 各 pred_len 最优配置汇总
# ============================================================
# 纯净 FEDformer 基线: 96=0.376, 192=0.420, 336=0.459, 720=0.481 (avg=0.434)
# GeoHCAN 最优:         96=0.375, 192=0.418, 336=0.456, 720=0.461 (avg=0.428)
# 提升:                   -0.3%    -0.5%     -0.7%     -4.2%  (avg=-1.4%)
# ============================================================

# --- pred_len=96 | MSE=0.375 | 96-D: nf=4, gp=2, ll=0.005 ---
python -u run.py \
  --is_training 1 --model FEDformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'Fed_best_96' --model_id Fed_best_96

# --- pred_len=192 | MSE=0.418 | 192-A: nf=6, gp=2, ll=0.001 ---
python -u run.py \
  --is_training 1 --model FEDformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 6 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'Fed_best_192' --model_id Fed_best_192

# --- pred_len=336 | MSE=0.456 | 默认配置: nf=4, gp=2, ll=0.001 ---
python -u run.py \
  --is_training 1 --model FEDformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --itr 1 --des 'Fed_best_336' --model_id Fed_best_336

# --- pred_len=720 | MSE=0.461 | 默认配置: nf=4, gp=2, ll=0.001 ---
python -u run.py \
  --is_training 1 --model FEDformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'Fed_best_720' --model_id Fed_best_720
