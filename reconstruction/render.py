"""Thin wrapper around gsplat.rasterization on a white background."""

from gsplat import rasterization


def render(params: dict, viewmats, Ks, size: int, ortho: bool = False):
    """params holds activated tensors. Returns (V, size, size, 3)."""
    rgb, alpha, _ = rasterization(
        params["means"], params["quats"], params["scales"], params["opacities"], params["colors"],
        viewmats, Ks, size, size, camera_model="ortho" if ortho else "pinhole")
    return (rgb + (1 - alpha)).clamp(0, 1)
