# SQLScale

How much does pretraining help text to SQL, and how much do fine tuning and reinforcement learning add on top?

SQLScale answers that in two parts. Part A pretrains nine small Qwen style decoder models (10M to 100M parameters)
from scratch on a SQL corpus with a custom BPE tokenizer and fits scaling curves of loss against parameters and
tokens. Part B takes Qwen2.5 Coder 0.5B and 1.5B, runs continued pretraining on SQL, compares LoRA, QLoRA and full
fine tuning, and then trains with GRPO using a sandboxed SQL execution reward. Every model is scored by execution
accuracy on Spider and BIRD against the base models and GPT 4o mini, and every run is tracked in MLflow.

## Status

In progress. Release v0.1 (execution harness, baselines, fine tuning comparison on 0.5B) is being built now.
Results will appear in `results/results.md`, and every number there cites its MLflow run ID.

## How this was built

The infrastructure code in this repo (data loaders, prompting, inference, training scripts, tracking, CI) was
written with AI assistance. I wrote the core components myself:

* execution check and result comparison
* cost per 1,000 queries, API and local
* LoRA layer and training memory estimate
* scaling law fit
* GRPO execution reward and group relative advantage

Runs are tracked with MLflow's file store, written locally on Colab and copied to Google Drive. MLflow 3 refuses
the file store by default, so `sqlscale.tracking` sets `MLFLOW_ALLOW_FILE_STORE=true`. A file store run is a plain
folder, which keeps the copy to Drive simple.

Training and evaluation run on Google Colab, plus two AWS SageMaker jobs for the 1.5B runs.
