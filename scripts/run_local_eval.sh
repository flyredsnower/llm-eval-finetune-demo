#!/usr/bin/env bash
# Local (CPU) eval of the small model: base vs LoRA (zero-shot) and base few-shot. Same task + scorers as the API runs.
# Needs ANTHROPIC_API_KEY (only for the rubric grader). Run AFTER scripts/run_finetune.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4
BASE=Qwen/Qwen2.5-0.5B-Instruct
LORA=models/qwen05b_lora_merged
ev() { # model shots epochs logdir
  inspect eval src/ecthr_eval.py --model "$1" -M device=cpu -T shots=$2 -T temperature=0.7 -T max_tokens=250 \
    --epochs $3 --log-dir "$4" --display plain
}
ev "hf/$BASE"       0 3 logs/local_base_shots0
ev "hf/$PWD/$LORA"  0 3 logs/local_lora_shots0
ev "hf/$BASE"       2 3 logs/local_base_shots2
