"""HTTP request and response schemas."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, field_validator, model_validator

JobStatus = Literal["queued", "stage1", "stage2", "refold", "completed", "failed"]


class Vec3(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat


class Point2D(BaseModel):
    x: FiniteFloat
    y: FiniteFloat


class ResidueRef(BaseModel):
    chain: str = Field(..., min_length=1, max_length=1)
    residue_number: int
    insertion_code: str = Field("", max_length=1)

    @field_validator("chain")
    @classmethod
    def normalize_chain(cls, value: str) -> str:
        return value.strip() or "_"

    @field_validator("insertion_code")
    @classmethod
    def normalize_insertion(cls, value: str) -> str:
        return value.strip()


class CameraState(BaseModel):
    position: Vec3
    target: Vec3
    up: Vec3
    fov_deg: float = Field(..., gt=1.0, lt=179.0)
    viewport_width: int = Field(..., ge=64, le=4096)
    viewport_height: int = Field(..., ge=64, le=4096)
    projection: Literal["perspective"] = "perspective"

    @model_validator(mode="after")
    def check_camera(self) -> "CameraState":
        if self.position == self.target:
            raise ValueError("Camera position and target must differ")
        if self.up.x == self.up.y == self.up.z == 0:
            raise ValueError("Camera up vector cannot be zero")
        return self


class RefoldOptions(BaseModel):
    enabled: bool = True
    num_designs: int = Field(4, ge=1, le=32)
    sampling_temp: float = Field(0.1, gt=0, le=2)


class CreateJobRequest(BaseModel):
    pdb_text: str = Field(..., min_length=1, max_length=10_000_000)
    left_anchor: ResidueRef
    right_anchor: ResidueRef
    generated_residue_count: int = Field(..., ge=1)
    # 0=coil, 1=helix, 2=strand, 3=unknown; None uses Stage 1 prediction.
    generated_sse: list[Literal[0, 1, 2, 3]] | None = None
    refold: RefoldOptions = Field(default_factory=RefoldOptions)
    sketch_points: list[Point2D] = Field(..., min_length=2, max_length=10_000)
    camera: CameraState
    # Accepted from older clients. Screenshots are only used by the browser.
    screenshot_data_url: str | None = Field(None, max_length=20_000_000, exclude=True)

    @model_validator(mode="after")
    def generated_sse_matches_generated_length(self) -> "CreateJobRequest":
        if self.generated_sse is not None and len(self.generated_sse) != self.generated_residue_count:
            raise ValueError("generated_sse must contain one label for every generated residue")
        if all(point == self.sketch_points[0] for point in self.sketch_points):
            raise ValueError("The sketch must contain at least two distinct points")
        if any(not (0 <= p.x <= self.camera.viewport_width and 0 <= p.y <= self.camera.viewport_height)
               for p in self.sketch_points):
            raise ValueError("Sketch points must be inside the camera viewport")
        return self


class JobResponse(BaseModel):
    id: str
    status: JobStatus
    progress: int = Field(..., ge=0, le=100)
    message: str
    result_url: str | None = None
    error: str | None = None
    refold_url: str | None = None
    refold_metrics_url: str | None = None
    refold_archive_url: str | None = None
    refold_summary: dict | None = None
