"""Prompt -> image -> background removed: python -m tools.image_test "a ceramic teapot" """
import sys
import time

import torch

from backend import config
from generation.remove_bg import cut_out
from generation.text_to_image import generate_image

prompt = sys.argv[1] if len(sys.argv) > 1 else "a ceramic teapot"
out = config.OUTPUT_DIR / "image_test"
out.mkdir(parents=True, exist_ok=True)

start = time.perf_counter()
image = generate_image(prompt)
image.save(out / "raw.png")
cut_out(image).save(out / "front.png")

print(f"time: {time.perf_counter() - start:.1f} s")
print(f"peak VRAM (PyTorch): {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
print("saved to", out)