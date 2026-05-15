#!/bin/bash

#######################  Profile attention layers  #######################

CUDA_VISIBLE_DEVICES=0 \
python -m profiler.attention.main \
  --model "/workspace/storage/Meta-Llama-3-70B" \
  --hardware H100 \
  --max-len 2048 \
  --tp-size "1" \
  --warmup 10 \
  --repeat 50 \
  --device cuda
