#!/bin/bash
# ============================================================
# ETTh1 ETSformer + GeoHCAN (ReZero 门控) 调参实验
# ============================================================
# 架构修复: Backbone 返回完整预测 trend [B,P,c_out],
#           Wrapper 使用 ReZero: output = trend + head(GeoHCAN(feat)) * res_gate
#           res_gate 初始为 0 → 初始输出 = 纯 ETSformer 预测 → 安全起步
#
# 纯净 ETSformer 基线: 96=0.518, 192=0.605
# 旧 GeoHCAN (无 ReZero): 96=0.480
#
# 参考 Autoformer best: d_proj=16, num_fine=8, ll=0.001, lr=0.0005, dropout=0.05
# 参考 FEDformer best:  d_proj=16, num_fine=4, ll=0.001, lr=0.0001, dropout=0.05
# ============================================================

PY="/root/miniconda3/envs/hcan/bin/python"

# === pred_len=96 ===

# 96-A: 原始默认参数 + ReZero (隔离 ReZero 效果)
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 4 --d_proj 64 \
  --lambda_geo 0.0 --lambda_latent 0.05 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.1 --learning_rate 0.001 \
  --train_epochs 10 --patience 3 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_96A' --model_id ETS_RZ_96A

# 96-B: Autoformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 8 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 0 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 10 --patience 5 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_96B' --model_id ETS_RZ_96B

# 96-C: FEDformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.005 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_96C' --model_id ETS_RZ_96C

# === pred_len=192 ===

# 192-A: Autoformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 8 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 10 --patience 5 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_192A' --model_id ETS_RZ_192A

# 192-B: FEDformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 192 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 6 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_192B' --model_id ETS_RZ_192B

# === pred_len=336 ===

# 336-A: Autoformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 8 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 10 --patience 5 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_336A' --model_id ETS_RZ_336A

# 336-B: FEDformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_336B' --model_id ETS_RZ_336B

# === pred_len=720 ===

# 720-A: Autoformer 风格 (gate_power=4, 长序列用更强约束)
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 8 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 4 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 10 --patience 5 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_720A' --model_id ETS_RZ_720A

# 720-B: FEDformer 风格
$PY -u run.py \
  --is_training 1 --model ETSformer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 720 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 2 --d_ff 2048 \
  --num_fine 4 --d_proj 16 \
  --lambda_geo 0.0 --lambda_latent 0.001 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0005 \
  --train_epochs 6 --patience 3 --batch_size 32 --lradj type1 \
  --itr 1 --des 'ETS_RZ_720B' --model_id ETS_RZ_720B
