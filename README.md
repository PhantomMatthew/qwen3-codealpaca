# qwen3-codealpaca
`python train_qwen3_code_lora.py \
  --model_name_or_path models/qwen3-8b/qwen/Qwen3-8B \
  --data_path ./data/code_alpaca_20k.json \
  --output_dir ./qwen3-code-lora \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --max_steps 50`