"""Regenerate the placeholder gallery: python -m tools.make_sample"""
import json

from backend.config import FRONTEND_DIR
from reconstruction.mock import mock_gaussians
from reconstruction.splat_io import write_spz

items = []
for i, name in enumerate(["sample knot one", "sample knot two"], 1):
    write_spz(mock_gaussians(name), FRONTEND_DIR / "gallery" / f"sample{i}.spz")
    items.append({"title": f"Placeholder {i}", "file": f"sample{i}.spz"})
(FRONTEND_DIR / "gallery" / "manifest.json").write_text(json.dumps(items, indent=1) + "\n")
