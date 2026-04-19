#!/bin/bash

cd /root/autodl-tmp/HCAN-main/HCAN-main || exit 1

COMMON_ARGS="\
  --is_training 1 --model Informer --data ETTh2 \
  --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
  --features M --seq_len 96 --label_len 48 --pred_len 336 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 \
  --factor 5 --d_proj 16 --num_fine 4 \
  --lambda_geo 0.0 \
  --use_proj_ln 1 --detach_temp 1 --use_energy_gate 0 --gate_power 2 \
  --dropout 0.05 --learning_rate 0.0001 \
  --train_epochs 12 --patience 5 --batch_size 32 \
  --itr 1"

echo "===== Shared center point (336) ====="
python -u run.py $COMMON_ARGS \
  --lambda_latent 0.001 \
  --lambda_ortho 0.001 \
  --des 'sens_etth2_336_base' \
  --model_id sens_etth2_336_base

echo "===== Sensitivity on lambda_latent: {0, 0.001, 0.05} ====="
python -u run.py $COMMON_ARGS \
  --lambda_latent 0.0 \
  --lambda_ortho 0.001 \
  --des 'sens_etth2_336_lat0' \
  --model_id sens_etth2_336_lat0

python -u run.py $COMMON_ARGS \
  --lambda_latent 0.05 \
  --lambda_ortho 0.001 \
  --des 'sens_etth2_336_lat5e2' \
  --model_id sens_etth2_336_lat5e2

echo "===== Sensitivity on lambda_ortho: {0, 0.001, 0.01} ====="
python -u run.py $COMMON_ARGS \
  --lambda_latent 0.001 \
  --lambda_ortho 0.0 \
  --des 'sens_etth2_336_ortho0' \
  --model_id sens_etth2_336_ortho0

python -u run.py $COMMON_ARGS \
  --lambda_latent 0.001 \
  --lambda_ortho 0.01 \
  --des 'sens_etth2_336_ortho1e2' \
  --model_id sens_etth2_336_ortho1e2
