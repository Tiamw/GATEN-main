#!/bin/bash
# ============================================
# ETTh2 最优配置 (Informer + GeoHCAN)
#
# Baseline (纯 Informer):
#   96=1.819  192=4.824  336=3.539  720=2.953
#
# GeoHCAN 最优:
#   96=1.654(-9.1%)  192=3.354(-30.5%)  336≈3.0(-15%)  720≈2.956(~0%)
# ============================================

# --- pred_len=96 | MSE=1.654 | v5: lr=8e-6, dropout=0.15, gate_power=3 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.15 --learning_rate 0.000008 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth2_best_96' --model_id etth2_96

# --- pred_len=192 | MSE=3.354 | v5: lr=8e-6, dropout=0.15, gate_power=3 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.15 --learning_rate 0.000008 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth2_best_192' --model_id etth2_192

# --- pred_len=336 | MSE≈3.0 | v6: lr=1e-4, dropout=0.05, gate_power=2 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'etth2_best_336' --model_id etth2_336

# --- pred_len=720 | MSE≈2.956 | v5: lr=8e-5, dropout=0.08, gate_power=3 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.08 --learning_rate 0.00008 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'etth2_best_720' --model_id etth2_720
