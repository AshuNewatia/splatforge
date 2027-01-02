"""Route A: LGM predicts Gaussians from four views in one forward pass."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from backend import config
from reconstruction.cameras import Views

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@lru_cache(maxsize=1)
def _model():
    if not (config.LGM_DIR / "core").is_dir():
        raise FileNotFoundError(f"LGM code not found at {config.LGM_DIR}; run tools/setup_third_party.sh")
    if not config.LGM_WEIGHTS.is_file():
        raise FileNotFoundError(f"LGM weights not found at {config.LGM_WEIGHTS}")
    sys.path.insert(0, str(config.LGM_DIR))
    from core.models import LGM
    from core.options import config_defaults
    from safetensors.torch import load_file

    opt = config_defaults["big"]
    model = LGM(opt)
    model.load_state_dict(load_file(str(config.LGM_WEIGHTS), device="cpu"), strict=False)
    model = model.half().to(config.DEVICE).eval()
    return model, opt, model.prepare_default_rays(config.DEVICE)


def reconstruct_lgm(views: Views, out_ply: Path) -> None:
    model, opt, rays = _model()
    x = torch.from_numpy(np.ascontiguousarray(views.images)).permute(0, 3, 1, 2).float().to(config.DEVICE)
    x = F.interpolate(x, (opt.input_size, opt.input_size), mode="bilinear", align_corners=False)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    x = torch.cat([(x - mean) / std, rays], dim=1).unsqueeze(0)  # [1, 4, 9, H, W]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        gaussians = model.forward_gaussians(x)
    model.gs.save_ply(gaussians, str(out_ply))
    rotate_y90(out_ply)


def rotate_y90(path: Path) -> None:
    """Turn LGM's splats 90 degrees about Y so the front matches cameras.py azimuth 0."""
    from reconstruction.splat_io import read_ply, write_ply
    g = read_ply(path)
    x, y, z = g.means.T
    g.means = np.stack([z, y, -x], axis=1)
    w, i, j, k = g.quats.T
    c = np.float32(np.sqrt(0.5))
    g.quats = c * np.stack([w - j, i + k, j + w, k - i], axis=1)
    write_ply(g, path)