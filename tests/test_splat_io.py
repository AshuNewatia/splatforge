import numpy as np

from reconstruction.mock import mock_gaussians
from reconstruction.prune_compress import prune
from reconstruction.splat_io import read_ply, read_spz, write_ply, write_spz


def _close(a, b, pos=1e-3):
    np.testing.assert_allclose(a.means, b.means, atol=pos)
    np.testing.assert_allclose(a.colors, b.colors, atol=0.01)
    np.testing.assert_allclose(a.opacities, b.opacities, atol=0.01)
    np.testing.assert_allclose(a.scales, b.scales, rtol=0.07)
    np.testing.assert_allclose(np.abs((a.quats * b.quats).sum(1)), 1, atol=0.01)


def _sample():
    g = mock_gaussians("teapot", 500)
    q = np.random.default_rng(1).normal(size=(500, 4)).astype(np.float32)
    g.quats = q / np.linalg.norm(q, axis=1, keepdims=True)
    return g


def test_ply_roundtrip(tmp_path):
    write_ply(_sample(), tmp_path / "a.ply")
    _close(read_ply(tmp_path / "a.ply"), _sample())


def test_spz_roundtrip(tmp_path):
    write_spz(_sample(), tmp_path / "a.spz")
    _close(read_spz(tmp_path / "a.spz"), _sample())


def test_prune_caps_count():
    assert len(prune(_sample(), max_count=100)) == 100
    assert len(prune(_sample(), min_opacity=0.99)) == 0
