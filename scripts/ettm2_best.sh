#!/bin/bash
# ============================================================
# ETTm2 最优配置 (Informer + GeoHCAN)
# ============================================================
# Baseline (纯 Informer):
#   96=0.681  192=0.904  336=1.275  720=2.907
#
# GeoHCAN 最优:
#   96=0.448(-34.2%)  192=0.784(-13.3%)  336=0.961(-24.6%)  720=3.121(+7.4%)
# ============================================================

# ===== pred_len=96  (MSE=0.448, v1) =====
python -u run.py --is_training 1 --model Informer --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.15 --learning_rate 0.00005 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ettm2_best_96' --model_id ettm2_96 && \

# ===== pred_len=192  (MSE=0.784, v1) =====
python -u run.py --is_training 1 --model Informer --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.15 --learning_rate 0.00005 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ettm2_best_192' --model_id ettm2_192 && \

# ===== pred_len=336  (MSE=0.961, v2: lr=3e-5, dropout=0.2) =====
python -u run.py --is_training 1 --model Informer --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.2 --learning_rate 0.00003 \
  --train_epochs 15 --patience 5 --batch_size 32 \
  --itr 1 --des 'ettm2_best_336' --model_id ettm2_336 && \

# ===== pred_len=720  (MSE=3.121, v3: lradj=6, lr=2e-5, dropout=0.25) =====
python -u run.py --is_training 1 --model Informer --data ETTm2 \
  --root_path ./dataset/ETT-small/ --data_path ETTm2.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.25 --learning_rate 0.00002 \
  --lradj '6' \
  --train_epochs 20 --patience 7 --batch_size 32 \
  --itr 1 --des 'ettm2_best_720' --model_id ettm2_720
