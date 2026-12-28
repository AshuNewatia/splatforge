"""Stand-in for the models: a deterministic coloured torus knot derived from the prompt."""
import hashlib

import numpy as np

from reconstruction.splat_io import Gaussians


def mock_gaussians(prompt: str, n: int = 12_000) -> Gaussians:
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "little"))
    p, q = [(2, 3), (3, 4), (2, 5), (3, 5)][rng.integers(4)]
    t = rng.uniform(0, 2 * np.pi, n)
    r = 0.4 + 0.15 * np.cos(q * t)
    curve = np.stack([r * np.cos(p * t), 0.2 * np.sin(q * t), r * np.sin(p * t)], axis=1)
    means = curve + rng.normal(0, 0.025, (n, 3))
    a, b = rng.uniform(0.1, 0.9, 3), rng.uniform(0.1, 0.9, 3)
    mix = (0.5 + 0.5 * np.sin(t))[:, None]
    return Gaussians(
        means=means.astype(np.float32),
        colors=(a * mix + b * (1 - mix)).astype(np.float32),
        opacities=np.full(n, 0.85, np.float32),
        scales=np.full((n, 3), 0.012, np.float32),
        quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
    )
