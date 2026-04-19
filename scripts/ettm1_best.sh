#!/bin/bash
# ============================================================
# ETTm1 最优配置 (Informer + GeoHCAN)
# ============================================================
# pred_len |  MSE   |  MAE   | 版本
# ---------|--------|--------|------
#    96    | 0.501  | 0.489  | v2 (gate_power=3, detach_temp=1)
#   192    | 0.544  | 0.534  | v6 (lradj=6)
#   336    | 0.694  | 0.633  | v6 (lradj=6)
#   720    | 1.023  | 0.814  | v2 (gate_power=3, detach_temp=1)
# ---------|--------|--------|------
#   平均   | 0.691  | 0.618  |
# ============================================================

# ===== pred_len=96  (MSE=0.501, v2) =====
python -u run.py --is_training 1 --model Informer --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.15 --learning_rate 0.00005 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1 --des 'ettm1_best_96' --model_id ettm1_96 && \

# ===== pred_len=192  (MSE=0.544, v6, lradj=6) =====
python -u run.py --is_training 1 --model Informer --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 0 --use_energy_gate 0 \
  --dropout 0.1 --learning_rate 0.00002 \
  --lradj '6' \
  --train_epochs 15 --patience 7 --batch_size 32 \
  --itr 1 --des 'ettm1_best_192' --model_id ettm1_192 && \

# ===== pred_len=336  (MSE=0.694, v6, lradj=6) =====
python -u run.py --is_training 1 --model Informer --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 3 --num_fine 4 --d_proj 32 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --dropout 0.15 --learning_rate 0.00002 \
  --lradj '6' \
  --train_epochs 15 --patience 7 --batch_size 64 \
  --itr 1 --des 'ettm1_best_336' --model_id ettm1_336 && \

# ===== pred_len=720  (MSE=1.023, v2) =====
python -u run.py --is_training 1 --model Informer --data ETTm1 \
  --root_path ./dataset/ETT-small/ --data_path ETTm1.csv --features M \
  --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 3 --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.003 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 3 \
  --dropout 0.15 --learning_rate 0.0001 \
  --train_epochs 12 --patience 5 --batch_size 64 \
  --itr 1 --des 'ettm1_best_720' --model_id ettm1_720
