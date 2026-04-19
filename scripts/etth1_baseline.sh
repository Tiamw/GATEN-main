#!/bin/bash
# ============================================
# ETTh1 纯净 Informer Baseline (无 GeoHCAN)
# ============================================

# --- pred_len=96 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --no_geohcan \
  --itr 1 --des 'etth1_baseline_96' --model_id etth1_base_96

# --- pred_len=192 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --no_geohcan \
  --itr 1 --des 'etth1_baseline_192' --model_id etth1_base_192

# --- pred_len=336 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --no_geohcan \
  --itr 1 --des 'etth1_baseline_336' --model_id etth1_base_336

# --- pred_len=720 ---
python -u run.py \
  --is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 \
  --no_geohcan \
  --itr 1 --des 'etth1_baseline_720' --model_id etth1_base_720
