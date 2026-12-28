"""Mean LPIPS between neighbouring orbit views (lower = smoother). Count Janus failures by hand."""
import argparse
from pathlib import Path

import numpy as np


def consistency(image_dir: Path) -> float:
    import lpips
    import torch
    from PIL import Image

    paths = sorted(image_dir.glob("*.png"))
    if len(paths) < 2:
        raise ValueError("need at least two views")
    net = lpips.LPIPS(net="alex").eval()
    load = lambda p: torch.from_numpy(
        np.asarray(Image.open(p).convert("RGB"), np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    with torch.no_grad():
        return float(np.mean([float(net(load(a), load(b))) for a, b in zip(paths, paths[1:] + paths[:1])]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("renders", type=Path)
    print(consistency(p.parse_args().renders))
