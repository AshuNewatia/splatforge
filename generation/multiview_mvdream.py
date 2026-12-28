"""Four views at azimuth 0/90/180/270 from ImageDream, using the pipeline code in the LGM repo."""
import sys
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from backend import config
from reconstruction.cameras import Views, intrinsics, orbit_viewmat

AZIMUTHS = (0, 90, 180, 270)


@lru_cache(maxsize=1)
def _pipe():
    sys.path.insert(0, str(config.LGM_DIR))
    from mvdream.pipeline_mvdream import MVDreamPipeline
    pipe = MVDreamPipeline.from_pretrained(
        "ashawkey/imagedream-ipmv-diffusers", torch_dtype=torch.float16, trust_remote_code=True)
    return pipe.to(config.DEVICE)


def generate_views(front: Image.Image) -> Views:
    rgba = np.asarray(front.convert("RGBA").resize((256, 256)), np.float32) / 255
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    out = _pipe()("", rgb, guidance_scale=5.0, num_inference_steps=30, elevation=0)
    images = np.stack([out[1], out[2], out[3], out[0]])  # same reorder as LGM's infer.py
    return Views(
        images=images.astype(np.float32),
        viewmats=np.stack([orbit_viewmat(a) for a in AZIMUTHS]),
        Ks=np.stack([intrinsics(images.shape[1])] * 4),
    )
