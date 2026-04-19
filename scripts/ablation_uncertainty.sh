#!/bin/bash
# ================================================================
# 不确定性模块调优 — ETTh1 pred_len=336
# ================================================================
# 基准: +Reconstruction (step3) = MSE 1.029
# 目标: 找到不确定性模块的正确配置
#
#   实验  | Dynamic T | gate_power | L_ortho | L_latent | 预期
#   ------|-----------|------------|---------|----------|------
#   A     |    ✗      |     0      |  0.001  |  0.001   | +正则
#   B     |    ✓      |     0      |    0    |    0     | +温度
#   C     |    ✓      |     1      |  0.001  |  0.001   | 软门控
#   D     |    ✗      |     1      |  0.001  |  0.001   | 只门控
# ================================================================

LOG="ablation_uncertainty.log"
echo "========== Uncertainty Module Tuning: ETTh1 pred_len=336 ==========" | tee $LOG
echo "Start: $(date)" | tee -a $LOG

STRUCT="--is_training 1 --model Informer --data ETTh1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 10 --patience 3 --batch_size 32 --itr 1"

GEO_COMMON="--num_fine 4 --d_proj 16 --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0"

# ===== A: +Reconstruction +Losses (无DynT, 无Gate, 有正则) =====
echo -e "\n\n========== [A] +Recon +Losses (gate=0, fixT) ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 0 --no_dynamic_T 1 --gate_power 0 \
  --lambda_ortho 0.001 --lambda_latent 0.001 \
  --des 'abl_recon_loss' --model_id abl_h1_336_recon_loss 2>&1 | tee -a $LOG

# ===== B: +Reconstruction +DynT (有自适应温度, 无Gate, 无正则) =====
echo -e "\n\n========== [B] +Recon +DynT (gate=0, no loss) ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 0 --no_dynamic_T 0 --gate_power 0 \
  --lambda_ortho 0 --lambda_latent 0 \
  --des 'abl_recon_dynT' --model_id abl_h1_336_recon_dynT 2>&1 | tee -a $LOG

# ===== C: Full with gate_power=1 (软门控 + DynT + Losses) =====
echo -e "\n\n========== [C] Full gate_power=1 ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 0 --no_dynamic_T 0 --gate_power 1 \
  --lambda_ortho 0.001 --lambda_latent 0.001 \
  --des 'abl_full_gp1' --model_id abl_h1_336_full_gp1 2>&1 | tee -a $LOG

# ===== D: gate_power=1 only (无DynT, 软门控 + Losses) =====
echo -e "\n\n========== [D] gate=1, fixT, +Losses ==========" | tee -a $LOG
python -u run.py $STRUCT $GEO_COMMON \
  --no_offset 0 --no_dynamic_T 1 --gate_power 1 \
  --lambda_ortho 0.001 --lambda_latent 0.001 \
  --des 'abl_gate1_fixT' --model_id abl_h1_336_gate1_fixT 2>&1 | tee -a $LOG

echo -e "\n\n========== All done: $(date) ==========" | tee -a $LOG
echo "Results saved to $LOG"
