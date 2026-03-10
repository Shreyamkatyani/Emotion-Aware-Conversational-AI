import os
import time
import json
import torch
import argparse
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

def format_instruction(example):
    # ChatML-like format
    return f"### Human: {example['instruction']}\n### Assistant: {example['response']}"

def main():
    parser = argparse.ArgumentParser(description="Fine-tune an LLM on spot instances.")
    parser.add_argument("--model_name", type=str, default="NousResearch/Meta-Llama-3-8B-Instruct", help="Base model Name/Path")
    parser.add_argument("--dataset", type=str, default="cleaned_dataset.json", help="Path to JSON dataset")
    parser.add_argument("--output_dir", type=str, default="./model_output", help="Output directory")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per device")
    parser.add_argument("--hourly_cost", type=float, default=0.50, help="Estimated spot instance cost per hour (USD)")
    parser.add_argument("--limit", type=int, default=None, help="Limit dataset size for quicker testing")
    args = parser.parse_args()

    # Track runtime
    start_time = time.time()
    
    # Identify GPU Hardware
    gpu_type = "Unknown"
    if torch.cuda.is_available():
        gpu_type = torch.cuda.get_device_name(0)
    print(f"Starting training on GPU: {gpu_type}")

    # 1. Load Dataset
    print(f"Loading dataset from {args.dataset}...")
    dataset = load_dataset('json', data_files=args.dataset, split='train')

    # Example: If running on VERY constrained compute, we can sample the dataset.
    if args.limit:
        print(f"Limiting dataset to {args.limit} samples...")
        dataset = dataset.shuffle(seed=42).select(range(min(args.limit, len(dataset))))

    # Map the formatting function
    def format_ds(example):
        example['text'] = format_instruction(example)
        return example
    
    dataset = dataset.map(format_ds)
    print(f"Loaded {len(dataset)} examples.")

    # 2. Setup Quantization (4-bit BitsAndBytes)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    # 3. Load Tokenizer & Model
    print(f"Loading Base Model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.use_cache = False
    
    # Prepare model for standard PEFT setup
    model = prepare_model_for_kbit_training(model)

    # 4. Configure LoRA
    # Using target_modules often found in Llama architectures
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
    )
    model = get_peft_model(model, peft_config)

    # 5. Training Arguments
    training_steps = len(dataset) // (args.batch_size * 4) # approx limit if max_steps used
    
    training_arguments = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        weight_decay=0.001,
        fp16=True,
        bf16=False,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="cosine",
        report_to="wandb", # Track training loss
    )

    # 6. Initialize SFTTrainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_arguments,
    )

    # 7. Train
    print("Beginning Training Loop...")
    train_result = trainer.train()

    # 8. Save Weights
    print("Training Finished. Saving adapter weights...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 9. Cost and Hardware Tracking
    end_time = time.time()
    runtime_hrs = (end_time - start_time) / 3600
    estimated_cost = runtime_hrs * args.hourly_cost
    num_samples = len(dataset)
    cost_per_1k = (estimated_cost / num_samples) * 1000 if num_samples > 0 else 0

    metrics = {
        "Base Model": args.model_name,
        "GPU Type": gpu_type,
        "Total Training Samples": num_samples,
        "Runtime (Hours)": round(runtime_hrs, 4),
        "Spot Hourly Rate (USD)": args.hourly_cost,
        "Estimated Total Cost (USD)": round(estimated_cost, 4),
        "Cost per 1,000 Samples (USD)": round(cost_per_1k, 4),
        "Final Training Loss": train_result.metrics.get("train_loss", "N/A"),
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("\n--- Compute Discipline Report ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"\nAdapter weights saved to '{args.output_dir}'")
    print(f"Metrics saved to 'reports/training_metrics.json'")

if __name__ == "__main__":
    main()
