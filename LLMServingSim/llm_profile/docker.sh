#!/bin/bash

# launch pytorch docker
docker run --name llm_profile \
  --gpus all \
  -it \
  -e HUGGING_FACE_HUB_TOKEN="" \
  -v $(pwd):/workspace \
  --volume /storage/qirongx2/:/workspace/storage/ \
  --shm-size=16g \
  nvcr.io/nvidia/pytorch:25.01-py3 \
  bash -lc 'set -euo pipefail; \
    apt-get update && apt-get install -y git ninja-build cmake && \
    pip install -U pip setuptools wheel packaging==24.0 transformers==4.57.3 && \
    exec bash'
