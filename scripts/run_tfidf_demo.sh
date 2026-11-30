#!/usr/bin/env bash
set -e

python prepare_demo_data.py

python train_tfidf_lr.py \
  --train_file data/synthetic/train.jsonl \
  --val_file data/synthetic/val.jsonl \
  --test_file data/synthetic/test.jsonl \
  --output_dir outputs/tfidf_lr_demo
