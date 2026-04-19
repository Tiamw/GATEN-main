#!/bin/bash
# ============================================================
# National Illness — 纯 Informer Baseline (无 GeoHCAN 插件)
# ============================================================
# 用 --no_geohcan 关闭插件, 作为对照组
# ============================================================

# ===== pred_len=24 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 24 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --no_geohcan \
  --freq w \
  --train_epochs 10 --patience 5 --batch_size 32 \
  --itr 1 --des 'illness_baseline_24' --model_id illness_base_24 && \

# ===== pred_len=36 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 36 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --no_geohcan \
  --freq w \
  --train_epochs 10 --patience 5 --batch_size 32 \
  --itr 1 --des 'illness_baseline_36' --model_id illness_base_36 && \

# ===== pred_len=48 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 48 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --no_geohcan \
  --freq w \
  --train_epochs 10 --patience 5 --batch_size 32 \
  --itr 1 --des 'illness_baseline_48' --model_id illness_base_48 && \

# ===== pred_len=60 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 60 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --no_geohcan \
  --freq w \
  --train_epochs 10 --patience 5 --batch_size 32 \
  --itr 1 --des 'illness_baseline_60' --model_id illness_base_60
