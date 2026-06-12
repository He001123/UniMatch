#!/bin/bash
set -e

config=configs/glue.yaml
model_path=${1:-exp/glue/unimatch/r50/latest.pth}
output_dir=${2:-output/glue}

python eval.py \
    --config "$config" \
    --model_path "$model_path" \
    --output_dir "$output_dir"
