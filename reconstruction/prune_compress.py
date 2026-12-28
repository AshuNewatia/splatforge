"""Drop near-invisible Gaussians, cap the count, and write SPZ.

CLI: python -m reconstruction.prune_compress in.ply out.spz --max 100000
"""
import argparse
from pathlib import Path

import numpy as np

from reconstruction.splat_io import Gaussians, read_ply, write_spz


def prune(g: Gaussians, min_opacity: float = 0.02, max_count: int | None = 150_000) -> Gaussians:
    g = g.select(g.opacities >= min_opacity)
    if max_count is not None and len(g) > max_count:
        # Keep the splats that contribute most: opacity x the area of their two largest axes.
        largest = np.sort(g.scales, axis=1)[:, 1:]
        score = g.opacities * largest.prod(axis=1)
        g = g.select(np.argsort(score)[::-1][:max_count])
    return g


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--min-opacity", type=float, default=0.02)
    p.add_argument("--max", type=int, default=150_000)
    a = p.parse_args()
    out = prune(read_ply(a.src), a.min_opacity, a.max)
    write_spz(out, a.dst)
    print(f"{len(out)} Gaussians, {a.dst.stat().st_size / 1e6:.2f} MB")
