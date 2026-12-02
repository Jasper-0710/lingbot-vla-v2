cd /data1/wp_ws/lingbot-vla-v2

HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
python -u src/convert_lerobot_v21_to_v30.py \
  --input "$PWD/data/flip_150" \
  --output "$PWD/data/flip_150_v30"