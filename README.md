# SplatForge

Type a description or upload a photo, get a 3D object you can rotate in the browser, and download it as `.spz` or `.ply`.

```
prompt ─► SDXL-Turbo ─► background removal ─► 4 views (ImageDream) ─► LGM ─► prune ─► SPZ ─► Spark viewer
photo  ─────────────────┘                                              │
                                                  route B: gsplat refinement
```

## Status

| Part | State |
|---|---|
| API, job queue, image upload, web viewer, gallery | Works in mock mode, covered by tests |
| PLY and SPZ read/write, pruning | Works, covered by tests |
| Text-to-image, background removal, ImageDream, LGM | Written, **not yet run on a GPU** |
| gsplat route, MV-Adapter, TRELLIS.2 baseline | Written, **not yet run on a GPU** |
| Evaluation scripts | Written; only the speed/size benchmark has run (mock mode) |
| Docker image | Written, not yet built |

**Mock mode** is on by default. It skips every model and returns a coloured knot whose shape depends on the prompt, so you can work on the app, viewer and file formats on any laptop.

## Quick start (no GPU)

Needs Python 3.10 or newer. Run everything from the repo root.

```bash
git clone https://github.com/AshuNewatia/splatforge.git
cd splatforge
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn backend.main:app --reload
```

Open <http://localhost:8000>. The API docs are at <http://localhost:8000/docs>.

Run the tests with `pytest`.

The viewer loads three.js and Spark from a CDN, so the browser needs internet access.

## GPU setup

Linux, an NVIDIA card with 24 GB, Python 3.10, and a CUDA toolkit for compiling the rasterisers.

```bash
conda create -n splatforge python=3.10 -y && conda activate splatforge
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-gpu.txt
bash tools/setup_third_party.sh          # LGM, MV-Adapter, TRELLIS.2, LGM weights
export SPLATFORGE_MOCK=0
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Other model weights download from Hugging Face on first use, so the first job is slow.

Upstream package versions move. Once one setup works, run `pip freeze > requirements-lock.txt` and commit it.

**Docker:** run `tools/setup_third_party.sh`, then `docker compose -f docker/docker-compose.yml up --build`.

**MV-Adapter** (route B only): `pip install -e third_party/MV-Adapter`, then set `SPLATFORGE_VIEWS=mvadapter` and `PYTHONPATH=.:third_party/MV-Adapter`. It pulls in extra CUDA packages, so read its README first.

**TRELLIS.2** is a command-line baseline with its own environment. Follow `third_party/TRELLIS.2/setup.sh`, then see `reconstruction/baseline_trellis2.py`.

## Settings

Set these as environment variables, or copy `.env.example` to `.env` and add `--env-file .env` to the uvicorn command.

| Variable | Default | Meaning |
|---|---|---|
| `SPLATFORGE_MOCK` | `1` | `0` runs the real models |
| `SPLATFORGE_DEVICE` | `cuda` | Torch device |
| `SPLATFORGE_VIEWS` | `mvdream` | `mvadapter` for route B |
| `SPLATFORGE_GSPLAT_STEPS` | `2000` | Route B optimisation steps |
| `SPLATFORGE_MAX_QUEUE` | `20` | Jobs allowed to wait |
| `SPLATFORGE_T2I_MODEL` | `stabilityai/sdxl-turbo` | Text-to-image model |
| `LGM_DIR`, `LGM_WEIGHTS` | under `third_party/`, `checkpoints/` | LGM code and weights |

## API

| Method and path | Use |
|---|---|
| `POST /generate` | JSON `{"prompt": "...", "route": "lgm" or "gsplat"}` |
| `POST /generate/image` | Form upload: `file`, optional `route` and `prompt` |
| `GET /jobs/{id}` | Status, stage, progress and download links |
| `GET /health` | Mock flag and queue length |

Jobs run one at a time. The job list lives in memory and is lost on restart; files stay in `output/`.

## Layout

```
backend/          FastAPI app, job queue, settings
generation/       text-to-image, background removal, multi-view, prompt set
reconstruction/   pipeline, LGM, gsplat, cameras, splat file formats, TRELLIS.2
eval/             CLIP, PSNR/SSIM/LPIPS, consistency, speed and size
frontend/         viewer and static gallery (no build step)
tools/            third-party setup, sample generator
tests/            tests that run without a GPU
```

## Evaluation

```bash
python -m eval.benchmark_perf --route lgm                       # time, size, count, VRAM
python -m eval.render_views output/<job>/model.ply renders/x    # orbit renders (GPU)
python -m eval.metrics_clip renders/x "a ceramic teapot"
python -m eval.metrics_consistency renders/x
python -m eval.metrics_fidelity renders/x renders/ground_truth
```

For Google Scanned Objects, render the ground truth with the same cameras, object scale and white background. Mismatched alignment will dominate PSNR.

## Team and plan

| Role | Owns | Start in |
|---|---|---|
| Generation lead | Text-to-image, background removal, multi-view, prompts | `generation/` |
| Reconstruction lead | LGM, gsplat, compression, metrics, TRELLIS.2 | `reconstruction/`, `eval/` |
| App lead | Queue, viewer, upload and download, deployment, gallery | `backend/`, `frontend/` |

| Week | Done when |
|---|---|
| 1 | Everyone has run the LGM demo end to end |
| 2 | One command makes a `.ply` from a prompt |
| 3 | Routes A and B can be compared side by side |
| 4 | First results table, including TRELLIS.2 |
| 5 | MV-Adapter and compression tried, with a result either way |
| 6 | Classmates can use the app from their phones |
| 7 | Ablations and user study finished |
| 8 | Report, demo video, gallery of 30 objects |

## Open tasks

- [ ] Run route A on the GPU and fix whatever breaks.
- [ ] Check the up direction of real LGM output in the viewer. If it is upside down, set the default in `frontend/app.js`.
- [ ] Add densification to route B (`gsplat.DefaultStrategy`).
- [ ] Verify MV-Adapter camera alignment by overlaying a render on each input view.
- [ ] Add the 50 test images to `generation/prompts/test_images_50/`.
- [ ] Replace the placeholder gallery with 30 real objects.
- [ ] Choose a licence and check the terms of every model you use, especially SDXL-Turbo.

## Working together

- Branch from `main` as `name/short-topic` and open a pull request. One teammate reviews, and tests must pass.
- Never commit weights, outputs, `.env` or a virtual environment.
- Keep heavy imports (`torch`, `diffusers`) out of anything mock mode loads.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named backend` | Run the command from the repo root |
| `LGM code not found` | Run `bash tools/setup_third_party.sh` |
| CUDA build fails | Match the toolkit version to your torch build, or use Docker |
| Out of memory | Use a 24 GB card and stop other GPU processes; lower `SPLATFORGE_GSPLAT_STEPS` only saves time |
| Blank viewer | Check the browser console and your connection to the CDN |

## Built on

[LGM](https://github.com/3DTopia/LGM), [MV-Adapter](https://github.com/huanngzh/MV-Adapter), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [gsplat](https://github.com/nerfstudio-project/gsplat) and [Spark](https://github.com/sparkjsdev/spark).
