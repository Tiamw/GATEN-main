#!/bin/bash
# ============================================
# ETTh1 GeoHCAN 调优 v2
# 96/192: 更保守注入 (gate_power=3, 低lr, 高dropout)
# 336: 微调, 增加epochs
# 720: 降低lr, 更保守
# ============================================

# --- pred_len=96 | v2: lr=5e-5, dropout=0.1, gate_power=3, lambda_latent=0.005 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.1 --learning_rate 0.00005 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth1_v2_96' --model_id etth1_v2_96

# --- pred_len=192 | v2: lr=5e-5, dropout=0.1, gate_power=3, lambda_latent=0.005 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.1 --learning_rate 0.00005 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth1_v2_192' --model_id etth1_v2_192

# --- pred_len=336 | v2: 保持lr=1e-4, 增加epochs/patience ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth1_v2_336' --model_id etth1_v2_336

# --- pred_len=720 | v2: lr=1e-4 (降自5e-4), dropout=0.08, gate_power=3 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.08 --learning_rate 0.0001 \
  --train_epochs 10 --patience 4 --batch_size 32 \
  --itr 1 --des 'etth1_v2_720' --model_id etth1_v2_720
