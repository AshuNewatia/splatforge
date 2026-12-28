#!/usr/bin/env bash
# Fetch the model repos at the commits this code was written against, plus the LGM weights.
set -euo pipefail
cd "$(dirname "$0")/.."

fetch() {  # fetch <github repo> <folder> <commit>
  local dir="third_party/$2"
  [ -d "$dir/.git" ] || git clone "https://github.com/$1.git" "$dir"
  git -C "$dir" checkout -q "$3"
}
fetch 3DTopia/LGM LGM fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c
fetch huanngzh/MV-Adapter MV-Adapter 4277e0018232bac82bb2c103caf0893cedb711be
fetch microsoft/TRELLIS.2 TRELLIS.2 75fbf0183001ed9876c8dbb35de6b68552ee08bd

# LGM's renderer (CUDA build)
[ -d third_party/diff-gaussian-rasterization ] || git clone --recursive \
  https://github.com/ashawkey/diff-gaussian-rasterization third_party/diff-gaussian-rasterization
pip install ./third_party/diff-gaussian-rasterization

mkdir -p checkpoints
[ -f checkpoints/model_fp16_fixrot.safetensors ] || curl -L --fail \
  -o checkpoints/model_fp16_fixrot.safetensors \
  https://huggingface.co/ashawkey/LGM/resolve/main/model_fp16_fixrot.safetensors
