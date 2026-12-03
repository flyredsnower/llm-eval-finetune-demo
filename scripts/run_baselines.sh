#!/usr/bin/env bash
# Frontier-model baselines via API: zero-shot and 4-shot, repeated epochs. Needs ANTHROPIC_API_KEY in env.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { # model shots epochs
  inspect eval src/ecthr_eval.py --model "anthropic/$1" -T shots=$2 --epochs $3 \
    --log-dir "logs/api_$1_shots$2" --display plain
}
run claude-haiku-4-5 0 5
run claude-haiku-4-5 4 5
run claude-sonnet-4-6 0 5
run claude-sonnet-4-6 4 5
run claude-sonnet-5-5 0 5
run claude-sonnet-5-5 4 5
