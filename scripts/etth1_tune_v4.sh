#!/bin/bash
# ============================================
# ETTh1 GeoHCAN v4 — 96/192 中间方案
# 96: v5的lr + v2的gate_power=3 + dropout=0.08
# 192: lr=3e-5 + gate_power=3 + dropout=0.08
# ============================================

# --- pred_len=96 | v4: lr=1e-4, dropout=0.08, gate_power=3, lambda_latent=0.003 ---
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
  --itr 1 --des 'etth1_v4_96' --model_id etth1_v4_96

# --- pred_len=192 | v4: lr=3e-5, dropout=0.08, gate_power=3, lambda_latent=0.003 ---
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
  --itr 1 --des 'etth1_v4_192' --model_id etth1_v4_192
