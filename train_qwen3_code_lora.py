# train_qwen3_code_lora.py
import os
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer
import argparse

def main(args):
    # ========================
    # 1. 加载本地 Qwen3-8B 模型
    # ========================
    model_path = str(Path(args.model_name_or_path).resolve())
    print(f"Using model from: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ========================
    # 2. 4-bit 量化配置
    # ========================
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    # ========================
    # 3. LoRA 配置
    # ========================
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ========================
    # 4. 加载原始数据集
    # ========================
    raw_dataset = load_dataset("json", data_files=args.data_path)["train"]

    # ========================
    # 5. 格式化函数（单样本，返回 str）
    # ========================
    def formatting_func(example):
        instruction = example["instruction"]
        input_text = example.get("input", "").strip()
        output = example["output"]

        if input_text:
            text = (
                "Below is an instruction that describes a task, paired with an input that provides further context. "
                "Write a response that appropriately completes the request.\n"
                f"### Instruction:\n{instruction}\n### Input:\n{input_text}\n### Response:\n{output}"
            )
        else:
            text = (
                "Below is an instruction that describes a task. "
                "Write a response that appropriately completes the request.\n"
                f"### Instruction:\n{instruction}\n### Response:\n{output}"
            )
        return text

    # ========================
    # 6. 训练参数（关闭 fp16 避免 BFloat16 错误）
    # ========================
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        optim="paged_adamw_8bit",      # 8-bit Adam
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        report_to="none",
        # 注意：不启用 fp16/bf16，QLoRA 已足够
    )

    # ========================
    # 7. SFT Trainer
    # ========================
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=raw_dataset,
        processing_class=tokenizer,
        formatting_func=formatting_func,  # 返回 str
    )

    # ========================
    # 8. 开始训练
    # ========================
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))
    print("✅ Training completed! Model saved to:", os.path.join(args.output_dir, "final"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA Fine-tuning for Qwen3-8B with Code Alpaca")
    parser.add_argument("--model_name_or_path", type=str, default="models/qwen3-8b/qwen/Qwen3-8B")
    parser.add_argument("--data_path", type=str, default="./data/code_alpaca_20k.json")
    parser.add_argument("--output_dir", type=str, default="./qwen3-code-lora")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--save_steps", type=int, default=25)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--max_seq_length", type=int, default=512)  # 仅用于参考，实际由 tokenizer 截断
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    args = parser.parse_args()
    main(args)