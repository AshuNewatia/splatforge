"""Prompt or photo -> foreground -> multi-view -> splats -> pruned SPZ."""
import time
from pathlib import Path
from typing import Callable

from backend import config
from reconstruction.prune_compress import prune
from reconstruction.splat_io import read_ply, write_ply, write_spz

Progress = Callable[[str, float], None]


def run_pipeline(prompt: str, route: str, out_dir: Path, image_path: Path | None = None,
                 on_stage: Progress = lambda stage, progress: None) -> Path:
    """Writes model.ply (full) and model.spz (compressed) to out_dir; returns the SPZ path."""
    if route not in ("lgm", "gsplat"):
        raise ValueError(f"unknown route {route!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ply, spz = out_dir / "model.ply", out_dir / "model.spz"

    if config.MOCK:
        from reconstruction.mock import mock_gaussians
        on_stage("Making a placeholder splat (mock mode)", 0.5)
        time.sleep(0.3)
        write_ply(mock_gaussians(prompt), ply)
    else:
        _run_models(prompt, route, out_dir, ply, image_path, on_stage)

    on_stage("Compressing", 0.95)
    write_spz(prune(read_ply(ply)), spz)
    return spz


def _run_models(prompt, route, out_dir, ply, image_path, on_stage):
    # Imported here so mock mode works without torch installed.
    from PIL import Image

    from generation.remove_bg import cut_out
    from generation.text_to_image import generate_image
    from reconstruction.route_a_lgm import reconstruct_lgm

    on_stage("Drawing the object", 0.1)
    image = Image.open(image_path) if image_path else generate_image(prompt)
    on_stage("Removing the background", 0.25)
    front = cut_out(image)
    front.save(out_dir / "front.png")

    use_mvadapter = config.VIEW_MODEL == "mvadapter"
    if use_mvadapter and route != "gsplat":
        raise ValueError("MV-Adapter views only work with route 'gsplat' (LGM needs ImageDream views)")

    on_stage("Generating more views", 0.4)
    if use_mvadapter:
        from generation.multiview_mvadapter import generate_views
        views, init = generate_views(front, prompt), None
    else:
        from generation.multiview_mvdream import generate_views
        views = generate_views(front)
        on_stage("Building splats", 0.6)
        reconstruct_lgm(views, ply)
        init = read_ply(ply)

    if route == "gsplat":
        from reconstruction.route_b_gsplat import optimize
        on_stage("Refining splats", 0.7)
        write_ply(optimize(views, init, steps=config.GSPLAT_STEPS), ply)
