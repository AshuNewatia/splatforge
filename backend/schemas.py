from typing import Literal

from pydantic import BaseModel, Field

Route = Literal["lgm", "gsplat"]


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=300)
    route: Route = "lgm"


class JobStatus(BaseModel):
    job_id: str
    prompt: str
    route: Route
    status: Literal["queued", "running", "completed", "failed"]
    stage: str | None = None
    progress: float = 0.0
    asset_url: str | None = None
    ply_url: str | None = None
    size_bytes: int | None = None
    seconds: float | None = None
    error: str | None = None
