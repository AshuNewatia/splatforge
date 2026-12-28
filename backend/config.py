"""All runtime settings, read once from environment variables (see .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.getenv("SPLATFORGE_OUTPUT", ROOT / "output"))
FRONTEND_DIR = ROOT / "frontend"

# Mock mode needs no GPU or model weights. It is the default so a fresh clone runs.
MOCK = os.getenv("SPLATFORGE_MOCK", "1") != "0"
DEVICE = os.getenv("SPLATFORGE_DEVICE", "cuda")

T2I_MODEL = os.getenv("SPLATFORGE_T2I_MODEL", "stabilityai/sdxl-turbo")
VIEW_MODEL = os.getenv("SPLATFORGE_VIEWS", "mvdream")  # "mvadapter" is for route gsplat only
LGM_DIR = Path(os.getenv("LGM_DIR", ROOT / "third_party" / "LGM"))
LGM_WEIGHTS = Path(os.getenv("LGM_WEIGHTS", ROOT / "checkpoints" / "model_fp16_fixrot.safetensors"))
GSPLAT_STEPS = int(os.getenv("SPLATFORGE_GSPLAT_STEPS", "2000"))

MAX_QUEUE = int(os.getenv("SPLATFORGE_MAX_QUEUE", "20"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
