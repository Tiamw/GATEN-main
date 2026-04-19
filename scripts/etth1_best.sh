#!/bin/bash
# ============================================
# ETTh1 最优配置 (Informer + GeoHCAN)
#
# Baseline (纯 Informer):
#   96=0.747  192=0.773  336=1.258  720=0.992
#
# GeoHCAN 最优:
#   96=0.783(+4.8%)  192=0.798(+3.2%)  336=1.036(-17.6%)  720=0.962(-3.0%)
# ============================================

# --- pred_len=96 | MSE=0.783 | v4: lr=1e-4, dropout=0.08, gate_power=3 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.08 --learning_rate 0.0001 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth1_best_96' --model_id etth1_96

# --- pred_len=192 | MSE=0.798 | v4: lr=3e-5, dropout=0.08, gate_power=3 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.08 --learning_rate 0.00003 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'etth1_best_192' --model_id etth1_192

# --- pred_len=336 | MSE=1.036 | v5: lr=1e-4, dropout=0.05, gate_power=2 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'etth1_best_336' --model_id etth1_336

# --- pred_len=720 | MSE=0.962 | v5: lr=5e-4, dropout=0.05, gate_power=2 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 6 --patience 3 --batch_size 32 \
  --itr 1 --des 'etth1_best_720' --model_id etth1_720
