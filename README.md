# Emotion-Aware Conversational AI

This repository contains the code and configuration to build, fine-tune, and evaluate an emotional-support conversational AI model. It is designed to satisfy the requirements of the Internship Technical Assignment, focusing on ML engineering, safety, compute efficiency, and evaluation.

## Datasets Used
- **EmpatheticDialogues**: Multi-turn empathetic conversation dataset generated via crowdsourcing.
- **CounselChat**: Question and answer dataset from licensed therapists.

## Repository Structure

1. `requirements.txt`: Project dependencies including PyTorch, PEFT, TRL, Transformers, and Datasets.
2. `safety_filter.py`: The rule-based safety layer that intercepts unsafe patterns (suicide, self-harm, extreme hopelessness, immediate danger, and toxic advice). It overrides the LLM's response with a crisis-safe message.
3. `data_prep.py`: Fetches, merges, and converts the datasets into a structured `{"instruction": "...", "response": "..."}` JSON format. Evaluates the data against the `safety_filter` to drop toxic or unsafe examples.
4. `train.py`: The QLoRA fine-tuning script, configured to use 4-bit quantization and PEFT adapters, suitable for a 7B-8B model on a single Spot instances. Generates compute efficiency targets in `reports/`.
5. `evaluate.py`: The evaluation suite containing both automatic metric computations (Perplexity, Validation Loss, Avg Length) and an interactive CLI for Human Evaluation of 30 specific prompts across 6 emotional categories. Generates EQS and Safety Precision scores.
6. `reports/`: Contains templates and auto-generated output required for the assignment deliverables, including data cleaning, cost, and evaluation reports.

## Setup Instructions

Ensure you have Python 3.9+ installed.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Data Preparation
python data_prep.py
# (This creates `cleaned_dataset.json` and `reports/data_cleaning_report.md`)

# 3. Model Fine-Tuning (Execute on a GPU Spot Instance!)
# Note: You can change the model_name to any 7B-8B model like Mistral-7B-Instruct or Llama-3-8B.
python train.py --model_name NousResearch/Meta-Llama-3-8B-Instruct --epochs 1 --hourly_cost 0.50

# 4. Evaluation: Automatic Metrics
python evaluate.py --model ./model_output --auto

# 5. Evaluation: Human (30 Prompts & EQS)
python evaluate.py --model ./model_output --human
```

## Deliverables Checklist
- [x] Cleaned JSON dataset (via `data_prep.py`)
- [x] Data cleaning report (auto-generated in `reports/`)
- [x] Training script, hyperparameters, and logs (`train.py` & `reports/training_metrics.json`)
- [x] Safety module code (`safety_filter.py`)
- [x] Evaluation report / Framework (`evaluate.py`)
- [x] Cost report (`reports/cost_report.md`)
- [x] Reflection reflection template (`reports/reflection.md`)
