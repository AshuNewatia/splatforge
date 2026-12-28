"""Render an orbit of a .ply for evaluation: python -m eval.render_views model.ply out_dir --views 8"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from reconstruction.cameras import intrinsics, orbit_viewmat
from reconstruction.render import render
from reconstruction.splat_io import read_ply


def render_orbit(ply: Path, out_dir: Path, views: int = 8, size: int = 512, device: str = "cuda"):
    g = read_ply(ply)
    params = {k: torch.tensor(getattr(g, k), device=device)
              for k in ("means", "quats", "scales", "opacities", "colors")}
    vms = torch.tensor(np.stack([orbit_viewmat(360 * i / views) for i in range(views)]), device=device)
    Ks = torch.tensor(np.stack([intrinsics(size)] * views), device=device)
    images = (render(params, vms, Ks, size).cpu().numpy() * 255).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        Image.fromarray(image).save(out_dir / f"{i:03d}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ply", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--views", type=int, default=8)
    a = p.parse_args()
    render_orbit(a.ply, a.out, a.views)
