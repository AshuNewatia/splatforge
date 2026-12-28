"""PSNR / SSIM / LPIPS between two folders of same-named renders (e.g. ours vs GSO ground truth).

Both sets must use identical cameras, object scale and background, or the numbers are meaningless.
"""
import argparse
from pathlib import Path

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else -10 * np.log10(mse)


def evaluate(pred_dir: Path, gt_dir: Path) -> dict:
    import lpips
    import torch
    from PIL import Image
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim

    net = lpips.LPIPS(net="vgg").eval()
    scores = {"psnr": [], "ssim": [], "lpips": []}
    for gt_path in sorted(gt_dir.glob("*.png")):
        gt = np.asarray(Image.open(gt_path).convert("RGB"), np.float32) / 255
        image = Image.open(pred_dir / gt_path.name).convert("RGB").resize(gt.shape[1::-1])
        pred = np.asarray(image, np.float32) / 255
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None]
        scores["psnr"].append(psnr(pred, gt))
        scores["ssim"].append(float(ssim(t(pred), t(gt), data_range=1.0)))
        with torch.no_grad():
            scores["lpips"].append(float(net(t(pred) * 2 - 1, t(gt) * 2 - 1)))
    if not scores["psnr"]:
        raise ValueError(f"no .png files in {gt_dir}")
    return {k: float(np.mean(v)) for k, v in scores.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pred", type=Path)
    p.add_argument("gt", type=Path)
    a = p.parse_args()
    print(evaluate(a.pred, a.gt))
