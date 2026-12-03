#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/finetune_lora.py
