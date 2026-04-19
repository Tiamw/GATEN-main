#!/bin/bash
# ============================================================
# National Illness (Informer + GeoHCAN 插件) — 小数据集适配版
# ============================================================
# 调优策略 (相比 ETTh1 配置):
#   1. seq_len=36, label_len=18 — ILI 标准设置, 留更多样本给训/验/测
#   2. num_fine=2 (从4降到2) — 减少质心数, 避免小数据集上过拟合
#   3. d_proj=8 (从16降到8) — 降低投影维度
#   4. dropout=0.15 (从0.05提高) — 加强正则化
#   5. detach_temp=0 — 短序列预测关闭温度阻断, 放开梯度流
#   6. lambda_latent=0.01 (从0.001提高) — 加强几何锚定, 防漂移
#   7. learning_rate=5e-5 — 更保守的学习率
#   8. batch_size=16 — 小数据集用更小 batch
# ============================================================

# ===== pred_len=24 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 24 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 2 --d_proj 8 \
  --lambda_geo 0.0 --lambda_latent 0.01 \
  --use_proj_ln 1 --detach_temp 0 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.15 --learning_rate 0.00005 \
  --freq w \
  --train_epochs 15 --patience 5 --batch_size 16 \
  --itr 1 --des 'illness_v2_24' --model_id illness_24 && \

# ===== pred_len=36 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 36 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 2 --d_proj 8 \
  --lambda_geo 0.0 --lambda_latent 0.01 \
  --use_proj_ln 1 --detach_temp 0 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.15 --learning_rate 0.00005 \
  --freq w \
  --train_epochs 15 --patience 5 --batch_size 16 \
  --itr 1 --des 'illness_v2_36' --model_id illness_36 && \

# ===== pred_len=48 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 48 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 2 --d_proj 8 \
  --lambda_geo 0.0 --lambda_latent 0.01 \
  --use_proj_ln 1 --detach_temp 0 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.15 --learning_rate 0.00005 \
  --freq w \
  --train_epochs 15 --patience 5 --batch_size 16 \
  --itr 1 --des 'illness_v2_48' --model_id illness_48 && \

# ===== pred_len=60 =====
python -u run.py \
  --is_training 1 --model Informer --data custom \
  --root_path ./dataset/ill/ --data_path national_illness.csv \
  --features M --seq_len 36 --label_len 18 --pred_len 60 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --num_fine 2 --d_proj 8 \
  --lambda_geo 0.0 --lambda_latent 0.01 \
  --use_proj_ln 1 --detach_temp 0 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.15 --learning_rate 0.00005 \
  --freq w \
  --train_epochs 15 --patience 5 --batch_size 16 \
  --itr 1 --des 'illness_v2_60' --model_id illness_60
