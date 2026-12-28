"""Camera maths shared by training and evaluation. World is Y-up; cameras are OpenCV."""
from dataclasses import dataclass

import numpy as np

LGM_FOVY = 49.1
LGM_RADIUS = 1.5


@dataclass
class Views:
    images: np.ndarray    # (V, H, W, 3) float 0..1 on white
    viewmats: np.ndarray  # (V, 4, 4) world-to-camera
    Ks: np.ndarray        # (V, 3, 3)
    ortho: bool = False


def orbit_viewmat(azimuth_deg: float, elevation_deg: float = 0.0, radius: float = LGM_RADIUS) -> np.ndarray:
    """World-to-camera for a camera looking at the origin. Azimuth 0 is on +Z, 90 on +X."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    pos = radius * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    forward = -pos / np.linalg.norm(pos)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, :4] = np.column_stack([right, down, forward, pos])
    return np.linalg.inv(c2w).astype(np.float32)


def intrinsics(size: int, fovy_deg: float = LGM_FOVY) -> np.ndarray:
    f = 0.5 * size / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float32)
