"""Check route B (gsplat optimisation) on a small GPU. No model weights or downloads.

Renders a known object from 8 cameras, fits random Gaussians to those images,
then scores the fit on 8 cameras it never saw.

    python -m tools.gpu_fit_test              (run from the repo root)
"""
import argparse
import time

import numpy as np
import torch
from PIL import Image

from backend import config
from reconstruction.cameras import Views, intrinsics, orbit_viewmat
from reconstruction.mock import mock_gaussians
from reconstruction.prune_compress import prune
from reconstruction.render import render
from reconstruction.route_b_gsplat import _random_init, optimize
from reconstruction.splat_io import write_ply, write_spz


def draw(g, azimuths, size):
    """Render Gaussians from cameras 20 degrees above the horizon."""
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=config.DEVICE)
    params = {k: t(getattr(g, k)) for k in ("means", "quats", "scales", "opacities", "colors")}
    vms = np.stack([orbit_viewmat(a, 20) for a in azimuths])
    Ks = np.stack([intrinsics(size)] * len(azimuths))
    with torch.no_grad():
        images = render(params, t(vms), t(Ks), size).cpu().numpy()
    return Views(images, vms, Ks)


def psnr(a, b):
    return float(-10 * np.log10(np.mean((a - b) ** 2) + 1e-10))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()

    print("GPU:", torch.cuda.get_device_name(0))
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    target = mock_gaussians("a ceramic teapot")
    seen, unseen = np.arange(0, 360, 45), np.arange(22.5, 360, 45)
    train, held_out = draw(target, seen, a.size), draw(target, unseen, a.size)
    before = psnr(draw(_random_init(), unseen, a.size).images, held_out.images)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    fitted = optimize(train, None, steps=a.steps)
    seconds = time.perf_counter() - start

    result = draw(fitted, unseen, a.size).images
    print(f"time: {seconds:.1f} s for {a.steps} steps")
    print(f"peak VRAM (PyTorch): {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"held-out PSNR: {before:.1f} dB before, {psnr(result, held_out.images):.1f} dB after")

    out = config.OUTPUT_DIR / "fit_test"
    out.mkdir(parents=True, exist_ok=True)
    side_by_side = np.concatenate([held_out.images[0], result[0]], axis=1)
    Image.fromarray((side_by_side * 255).astype(np.uint8)).save(out / "compare.png")
    write_ply(fitted, out / "model.ply")
    write_spz(prune(fitted), out / "model.spz")
    print("saved to", out)


if __name__ == "__main__":
    main()