"""Route B: optimise Gaussians against the generated views with gsplat.

With route A splats as the start point, extra in-between views are rendered from them and used
as weak targets. The Gaussian count is fixed; densification (gsplat DefaultStrategy) is a TODO.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure as ssim

from backend import config
from reconstruction.cameras import Views, intrinsics, orbit_viewmat
from reconstruction.render import render
from reconstruction.splat_io import Gaussians

EXTRA_AZIMUTHS = (45, 135, 225, 315)


def _logit(x):
    return torch.logit(x.clamp(1e-4, 1 - 1e-4))


def _random_init(n: int = 40_000) -> Gaussians:
    rng = np.random.default_rng(0)
    return Gaussians(
        rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32), np.full((n, 3), 0.5, np.float32),
        np.full(n, 0.1, np.float32), np.full((n, 3), 0.01, np.float32),
        np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)))


def optimize(views: Views, init: Gaussians | None, steps: int = 2000) -> Gaussians:
    device = config.DEVICE
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    start = init if init is not None else _random_init()
    raw = {
        "means": t(start.means), "quats": t(start.quats), "scales": t(start.scales).clamp_min(1e-6).log(),
        "opacities": _logit(t(start.opacities)), "colors": _logit(t(start.colors)),
    }
    for p in raw.values():
        p.requires_grad_(True)
    lrs = {"means": 1.6e-4, "quats": 1e-3, "scales": 5e-3, "opacities": 5e-2, "colors": 1e-2}
    optimizer = torch.optim.Adam([{"params": [raw[k]], "lr": lr} for k, lr in lrs.items()], eps=1e-15)
    activate = lambda: {
        "means": raw["means"], "quats": F.normalize(raw["quats"], dim=-1), "scales": raw["scales"].exp(),
        "opacities": raw["opacities"].sigmoid(), "colors": raw["colors"].sigmoid()}

    size = views.images.shape[1]
    targets = [(t(img), t(vm), t(K), 1.0) for img, vm, K in zip(views.images, views.viewmats, views.Ks)]
    if init is not None and not views.ortho:
        with torch.no_grad():
            for az in EXTRA_AZIMUTHS:
                vm, K = t(orbit_viewmat(az)), t(intrinsics(size))
                targets.append((render(activate(), vm[None], K[None], size)[0], vm, K, 0.25))

    for step in range(steps):
        target, vm, K, weight = targets[step % len(targets)]
        pred = render(activate(), vm[None], K[None], size, views.ortho)[0]
        nchw = lambda x: x.permute(2, 0, 1)[None]
        loss = 0.8 * (pred - target).abs().mean() + 0.2 * (1 - ssim(nchw(pred), nchw(target), data_range=1.0))
        optimizer.zero_grad(set_to_none=True)
        (weight * loss).backward()
        optimizer.step()

    with torch.no_grad():
        return Gaussians(**{k: v.cpu().numpy() for k, v in activate().items()})
