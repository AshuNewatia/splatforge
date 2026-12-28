import os
import tempfile
import time

os.environ["SPLATFORGE_MOCK"] = "1"
os.environ["SPLATFORGE_OUTPUT"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

client = TestClient(app)


def _wait(job_id):
    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.1)
    raise TimeoutError


def test_prompt_to_downloadable_splat():
    job = _wait(client.post("/generate", json={"prompt": "a teapot"}).json()["job_id"])
    assert job["status"] == "completed", job["error"]
    assert client.get(job["asset_url"]).status_code == 200
    assert client.get(job["ply_url"]).content.startswith(b"ply")


def test_image_upload():
    res = client.post("/generate/image", files={"file": ("a.png", b"\x89PNG fake", "image/png")})
    assert _wait(res.json()["job_id"])["status"] == "completed"


def test_bad_requests():
    assert client.post("/generate", json={"prompt": ""}).status_code == 422
    assert client.post("/generate", json={"prompt": "x", "route": "nope"}).status_code == 422
    assert client.post("/generate/image", files={"file": ("a.txt", b"hello")}).status_code == 415
    assert client.get("/jobs/missing").status_code == 404


def test_frontend_is_served():
    assert "SplatForge" in client.get("/").text
    assert client.get("/gallery/manifest.json").json()
