"""Gaussian splat container with PLY (INRIA 3DGS layout) and SPZ v2 I/O. NumPy only."""
import gzip
import struct
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
SPZ_MAGIC = 0x5053474E
_PLY_FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
               "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


@dataclass
class Gaussians:
    """All values are activated: linear scales, 0..1 opacity and colour, wxyz unit quaternions."""
    means: np.ndarray      # (N, 3)
    colors: np.ndarray     # (N, 3)
    opacities: np.ndarray  # (N,)
    scales: np.ndarray     # (N, 3)
    quats: np.ndarray      # (N, 4)

    def __len__(self) -> int:
        return len(self.means)

    def select(self, index) -> "Gaussians":
        return Gaussians(*(getattr(self, f.name)[index] for f in fields(self)))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def write_ply(g: Gaussians, path: Path) -> None:
    data = np.column_stack([
        g.means, (g.colors - 0.5) / SH_C0, _logit(g.opacities),
        np.log(np.maximum(g.scales, 1e-8)), g.quats,
    ]).astype("<f4")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(g)}",
              *[f"property float {n}" for n in _PLY_FIELDS], "end_header", ""]
    Path(path).write_bytes("\n".join(header).encode() + data.tobytes())


def read_ply(path: Path) -> Gaussians:
    """Reads binary little-endian, all-float PLY files (what LGM and write_ply produce)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    lines = raw[:end].decode().splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("only binary little-endian PLY is supported")
    props = [line.split() for line in lines if line.startswith("property ")]
    if any(p[1] not in ("float", "float32") for p in props):
        raise ValueError("only float properties are supported")
    n = int(next(line.split()[-1] for line in lines if line.startswith("element vertex")))
    table = np.frombuffer(raw, "<f4", count=n * len(props), offset=end).reshape(n, len(props))
    col = {p[2]: table[:, i] for i, p in enumerate(props)}
    stack = lambda *names: np.column_stack([col[k] for k in names]).astype(np.float32)
    quats = stack("rot_0", "rot_1", "rot_2", "rot_3")
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    return Gaussians(
        means=stack("x", "y", "z"),
        colors=np.clip(stack("f_dc_0", "f_dc_1", "f_dc_2") * SH_C0 + 0.5, 0, 1),
        opacities=(1 / (1 + np.exp(-col["opacity"]))).astype(np.float32),
        scales=np.exp(stack("scale_0", "scale_1", "scale_2")),
        quats=quats,
    )


def _u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def write_spz(g: Gaussians, path: Path, fractional_bits: int = 12) -> None:
    """SPZ v2, degree-0 colour only. Stores coordinates as given (no axis conversion)."""
    n = len(g)
    fixed = np.clip(np.round(g.means * (1 << fractional_bits)), -(2**23), 2**23 - 1).astype("<i4")
    positions = fixed.reshape(-1, 1).view(np.uint8)[:, :3]  # low 24 bits
    q = g.quats / (np.linalg.norm(g.quats, axis=1, keepdims=True) + 1e-12)
    q = np.where(q[:, :1] < 0, -q, q)  # w must be >= 0 because it is not stored
    body = b"".join([
        positions.tobytes(),
        _u8(g.opacities * 255).tobytes(),
        _u8((g.colors - 0.5) / SH_C0 * (0.15 * 255) + 0.5 * 255).tobytes(),
        _u8((np.log(np.maximum(g.scales, 1e-8)) + 10) * 16).tobytes(),
        _u8(q[:, 1:] * 127.5 + 127.5).tobytes(),
    ])
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, 2, n, 0, fractional_bits, 0, 0)
    Path(path).write_bytes(gzip.compress(header + body))


def read_spz(path: Path) -> Gaussians:
    raw = gzip.decompress(Path(path).read_bytes())
    magic, version, n, sh, bits, _, _ = struct.unpack("<IIIBBBB", raw[:16])
    if magic != SPZ_MAGIC or version != 2 or sh != 0:
        raise ValueError("only SPZ v2 with SH degree 0 is supported")
    data, offset = np.frombuffer(raw, np.uint8, offset=16), 0

    def take(count):
        nonlocal offset
        chunk = data[offset:offset + count]
        offset += count
        return chunk

    p = take(n * 9).reshape(-1, 3).astype(np.int32)
    fixed = p[:, 0] | (p[:, 1] << 8) | (p[:, 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    means = (fixed.reshape(n, 3) / (1 << bits)).astype(np.float32)
    opacities = take(n).astype(np.float32) / 255
    colors = (take(n * 3).reshape(n, 3).astype(np.float32) / 255 - 0.5) / 0.15 * SH_C0 + 0.5
    scales = np.exp(take(n * 3).reshape(n, 3).astype(np.float32) / 16 - 10)
    xyz = take(n * 3).reshape(n, 3).astype(np.float32) / 127.5 - 1
    w = np.sqrt(np.maximum(0, 1 - (xyz**2).sum(1, keepdims=True)))
    return Gaussians(means, np.clip(colors, 0, 1), opacities, scales, np.hstack([w, xyz]))
