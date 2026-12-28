"""Six orthographic 768 px views from MV-Adapter on SDXL.

`scripts.*` below is the MV-Adapter repo's folder, found via PYTHONPATH=third_party/MV-Adapter.
"""
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from backend import config
from reconstruction.cameras import Views, orbit_viewmat

AZIMUTHS = (0, 45, 90, 180, 270, 315)
SIZE, EXTENT = 768, 1.1  # EXTENT: world units covered by one orthographic view


@lru_cache(maxsize=1)
def _pipe():
    from scripts.inference_i2mv_sdxl import prepare_pipeline  # from the MV-Adapter repo
    return prepare_pipeline(
        base_model="stabilityai/stable-diffusion-xl-base-1.0",
        vae_model="madebyollin/sdxl-vae-fp16-fix", unet_model=None, lora_model=None,
        adapter_path="huanngzh/mv-adapter", scheduler=None, num_views=len(AZIMUTHS),
        device=config.DEVICE, dtype=torch.float16)


def generate_views(front: Image.Image, prompt: str) -> Views:
    from scripts.inference_i2mv_sdxl import run_pipeline
    images, _ = run_pipeline(
        _pipe(), num_views=len(AZIMUTHS), text=prompt, image=front, height=SIZE, width=SIZE,
        num_inference_steps=50, guidance_scale=3.0, seed=0, device=config.DEVICE,
        azimuth_deg=list(AZIMUTHS))
    stack = np.stack([np.asarray(i.convert("RGB"), np.float32) / 255 for i in images])
    # Outputs have a grey background. Cut it out and composite on white for training.
    from generation.remove_bg import _session
    import rembg
    for k, img in enumerate(images):
        alpha = np.asarray(rembg.remove(img, session=_session()), np.float32)[..., 3:] / 255
        stack[k] = stack[k] * alpha + (1 - alpha)
    f = SIZE / EXTENT
    K = np.array([[f, 0, SIZE / 2], [0, f, SIZE / 2], [0, 0, 1]], np.float32)
    return Views(stack, np.stack([orbit_viewmat(a, radius=1.8) for a in AZIMUTHS]),
                 np.stack([K] * len(AZIMUTHS)), ortho=True)
