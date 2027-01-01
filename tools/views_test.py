"""Photo -> 4 views (ImageDream) -> splats (route B, no LGM): python -m tools.views_test"""
import gc
import time

import numpy as np
import torch
from PIL import Image

from backend import config
from generation import multiview_mvdream as mv
from reconstruction.prune_compress import prune
from reconstruction.route_b_gsplat import optimize
from reconstruction.splat_io import write_ply, write_spz

out = config.OUTPUT_DIR / "views_test"
out.mkdir(parents=True, exist_ok=True)
front = Image.open(config.OUTPUT_DIR / "image_test" / "front.png")

start = time.perf_counter()
views = mv.generate_views(front)
strip = np.concatenate(list(views.images), axis=1)
Image.fromarray((strip.clip(0, 1) * 255).astype(np.uint8)).save(out / "views.png")
print(f"views: {time.perf_counter() - start:.1f} s, "
      f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

# Free the diffusion model before fitting
mv._pipe.cache_clear()
gc.collect()
torch.cuda.empty_cache()

start = time.perf_counter()
splats = optimize(views, None, steps=config.GSPLAT_STEPS)
write_ply(splats, out / "model.ply")
write_spz(prune(splats), out / "model.spz")
print(f"fit: {time.perf_counter() - start:.1f} s")
print("saved to", out)