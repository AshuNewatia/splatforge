import queue
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.queue_worker import JobQueue
from backend.schemas import GenerateRequest, JobStatus, Route

config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SplatForge API")
JOBS: dict[str, JobStatus] = {}  # in memory: cleared on restart
WORKER = JobQueue(config.OUTPUT_DIR, config.MAX_QUEUE)


def _submit(prompt: str, route: Route, image: bytes | None = None) -> JobStatus:
    job = JobStatus(job_id=uuid.uuid4().hex[:12], prompt=prompt, route=route, status="queued")
    image_path = None
    if image is not None:
        image_path = config.OUTPUT_DIR / job.job_id / "input.img"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(image)
    try:
        WORKER.submit(job, image_path)
    except queue.Full:
        raise HTTPException(503, "The queue is full. Try again in a few minutes.")
    JOBS[job.job_id] = job
    return job


@app.get("/health")
def health():
    return {"status": "ok", "mock": config.MOCK, "queued": WORKER.queue.qsize()}


@app.post("/generate", response_model=JobStatus)
def generate(req: GenerateRequest):
    return _submit(req.prompt, req.route)


@app.post("/generate/image", response_model=JobStatus)
def generate_from_image(
    file: UploadFile = File(...),
    route: Route = Form("lgm"),
    prompt: str = Form("uploaded image", max_length=300),
):
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    if not data.startswith((b"\x89PNG", b"\xff\xd8\xff", b"RIFF")):
        raise HTTPException(415, "Upload a PNG, JPEG or WebP image.")
    return _submit(prompt, route, data)


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


app.mount("/output", StaticFiles(directory=config.OUTPUT_DIR), name="output")
# Mounted last so the API routes above take priority.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
