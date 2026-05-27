# GRPO-Finetuning 🤖

A lightweight, reproducible Reinforcement Learning (RL) fine-tuning pipeline to align LLMs on reasoning tasks, designed to run within consumer/free Colab GPU budgets (T4 GPU). 

This project implements **Group Relative Policy Optimization (GRPO)** style training on **Qwen2.5-1.5B-Instruct** using **LoRA (Low-Rank Adaptation)** and custom reward systems.

## 🧬 Project Architecture

The pipeline is structured into 4 sequential stages:

### ⚙️ Global Setup
- Seeds for reproducibility.
- **Colab GPU Budget Config**: Hyperparameters optimized to prevent VRAM overflow and maximize sample throughput (e.g., gradient checkpointing, bitsandbytes quantization).

### 🛠️ Stage 1: Install & Model Load
- Loads `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit/8-bit precision using `bitsandbytes`.
- Sets up tokenizer configurations.

### 📊 Stage 2: Dataset & No-RL Baseline
- Loads the target training dataset.
- Evaluates the base model's mathematical/logical accuracy prior to RL alignment to establish a performance baseline.

### 🏆 Stage 3: Reward System
- **Multi-Sample Generation**: Generates `n` candidate responses per question.
- **Reward Functions**: Rules-based grading analyzing format constraints (e.g., showing step-by-step thinking) and mathematical correctness.
- **Advantage Normalization**: Calculates group relative rewards (advantage values) across the `n` generated samples.

### 🏋️ Stage 4: RL Training Loop
- Configures **LoRA PEFT** targets (`q_proj`, `v_proj`) to keep training parameter sizes small (~2.1M trainable parameters, 0.14% of the total model).
- Computes policy log-probabilities and implements the custom GRPO gradient step update.
- Prints real-time metrics (rewards, advantage norms, losses) per epoch.

## 🚀 Getting Started

1. Open the [RL_Research_Colab.ipynb](RL_Research_Colab.ipynb) notebook in Google Colab.
2. Set your runtime to a **GPU** (T4 or higher).
3. Run all cells.

## 📁 Repository Structure
- `RL_Research_Colab.ipynb` - Jupyter notebook containing the full training pipeline.
- `README.md` - Documentation of project design.
