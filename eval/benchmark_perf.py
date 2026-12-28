"""Time, size and Gaussian count over the prompt set: python -m eval.benchmark_perf --route lgm

In real mode the first object also includes model loading time; drop it from averages.
"""
import argparse
import json
import time
from pathlib import Path

from backend import config
from eval.metrics_clip import write_summary_csv
from reconstruction.pipeline import run_pipeline
from reconstruction.splat_io import read_spz

PROMPTS = config.ROOT / "generation" / "prompts" / "test_prompts_50.json"


def peak_vram_gb() -> float | None:
    if config.MOCK:
        return None
    import torch
    peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    return round(peak, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=["lgm", "gsplat"], default="lgm")
    p.add_argument("--limit", type=int, default=50)
    a = p.parse_args()
    rows = []
    for item in json.loads(PROMPTS.read_text(encoding="utf-8"))[: a.limit]:
        start = time.perf_counter()
        spz = run_pipeline(item["prompt"], a.route, config.OUTPUT_DIR / "bench" / a.route / item["id"])
        rows.append({
            "id": item["id"], "route": a.route, "mock": config.MOCK,
            "seconds": round(time.perf_counter() - start, 2), "gaussians": len(read_spz(spz)),
            "spz_mb": round(spz.stat().st_size / 1e6, 3), "peak_vram_gb": peak_vram_gb()})
        print(rows[-1])
    write_summary_csv(rows, Path(config.ROOT) / "eval" / "results" / f"perf_{a.route}.csv")


if __name__ == "__main__":
    main()
