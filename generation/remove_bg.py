from functools import lru_cache

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _session():
    import rembg
    return rembg.new_session()


def cut_out(image: Image.Image, border: float = 0.1, size: int = 768) -> Image.Image:
    """Return a square RGBA image with the foreground centred."""
    import rembg
    rgba = rembg.remove(image.convert("RGB"), session=_session()).convert("RGBA")
    return recenter(rgba, border, size)


def recenter(rgba: Image.Image, border: float = 0.1, size: int = 768) -> Image.Image:
    ys, xs = np.nonzero(np.asarray(rgba)[..., 3] > 8)
    if len(xs) == 0:
        raise ValueError("no foreground object found in the image")
    crop = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    scale = size * (1 - 2 * border) / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))))
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return canvas
