#!/bin/bash
# ================================================================
# ETTh2 pred_len=336: 验证 +DynT (gate=0) 最优配置
# ================================================================
# 统一超参: lr=1e-4, dropout=0.05
# 只跑 step4 (+DynT), 其余 3 步已有结果:
#   Baseline=3.539  +GeoRoute=2.831  +Recon=2.781
# ================================================================

LOG="ablation_etth2_dynT.log"
echo "========== ETTh2 336: +Recon +DynT (gate=0) ==========" | tee $LOG
echo "Start: $(date)" | tee -a $LOG

python -u run.py \
  --is_training 1 --model Informer --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 12 --patience 5 --batch_size 32 --itr 1 \
  --num_fine 4 --d_proj 16 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 \
  --no_offset 0 --no_dynamic_T 0 --gate_power 0 \
  --lambda_ortho 0 --lambda_latent 0 \
  --des 'abl_recon_dynT' --model_id abl_h2_336_recon_dynT 2>&1 | tee -a $LOG

echo -e "\n\n========== Done: $(date) ==========" | tee -a $LOG
