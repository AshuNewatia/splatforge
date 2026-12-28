from functools import lru_cache

import torch
from diffusers import AutoPipelineForText2Image
from PIL import Image

from backend import config

SUFFIX = ", a single object, centred, full view, plain white background, studio lighting"


@lru_cache(maxsize=1)
def _pipe():
    pipe = AutoPipelineForText2Image.from_pretrained(config.T2I_MODEL, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()  # keeps peak VRAM low on a single 24 GB card
    return pipe


def generate_image(prompt: str, seed: int = 0) -> Image.Image:
    generator = torch.Generator("cpu").manual_seed(seed)
    # steps and guidance are SDXL-Turbo settings; change them if you change the model
    return _pipe()(prompt + SUFFIX, num_inference_steps=4, guidance_scale=0.0, generator=generator).images[0]
