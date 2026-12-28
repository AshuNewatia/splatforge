"""CLIP score of rendered views against the prompt: python -m eval.metrics_clip renders_dir "prompt" """
import argparse
import csv
from functools import lru_cache
from pathlib import Path

MODEL = "openai/clip-vit-large-patch14"


def write_summary_csv(rows: list[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=1)
def _clip():
    from transformers import CLIPModel, CLIPProcessor
    return CLIPModel.from_pretrained(MODEL).eval(), CLIPProcessor.from_pretrained(MODEL)


def clip_score(image_dir: Path, prompt: str) -> float:
    """Mean cosine similarity over all views, times 100."""
    import torch
    from PIL import Image
    model, processor = _clip()
    images = [Image.open(p).convert("RGB") for p in sorted(image_dir.glob("*.png"))]
    inputs = processor(text=[prompt], images=images, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        out = model(**inputs)
    # logits are cosine similarity times a learned temperature; divide it back out
    return float(out.logits_per_image.mean() / model.logit_scale.exp() * 100)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("renders", type=Path)
    p.add_argument("prompt")
    a = p.parse_args()
    print(f"CLIP score: {clip_score(a.renders, a.prompt):.2f}")
