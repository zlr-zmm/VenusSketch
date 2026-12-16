"""FastAPI application and single-GPU FIFO inference queue."""
from __future__ import annotations

import asyncio
import json
import logging
import traceback
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import Settings
from .pdb import PdbValidationError, TraceLayout, build_trace_layout, parse_single_chain_pdb, write_composite_pdb
from .refold import run_refold
from .schemas import CreateJobRequest, JobResponse, JobStatus

if TYPE_CHECKING:
    from .pipeline import TwoStagePipeline


def _pipeline(settings: Settings) -> TwoStagePipeline:
    from .pipeline import TwoStagePipeline

    return TwoStagePipeline(settings)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    id: str
    status: JobStatus = "queued"
    progress: int = 0
    message: str = "Waiting for the GPU worker"
    error: str | None = None
    backbone_ready: bool = False
    refold_summary: dict | None = None

    def response(self) -> JobResponse:
        return JobResponse(
            id=self.id,
            status=self.status,
            progress=self.progress,
            message=self.message,
            result_url=f"/api/jobs/{self.id}/result.pdb" if self.backbone_ready else None,
            error=self.error,
            refold_url=f"/api/jobs/{self.id}/refold.pdb" if self.refold_summary else None,
            refold_metrics_url=f"/api/jobs/{self.id}/refold.json" if self.refold_summary else None,
            refold_archive_url=f"/api/jobs/{self.id}/refold.zip" if self.refold_summary else None,
            refold_summary=self.refold_summary,
        )


class JobManager:
    """In-memory FIFO queue backed by per-job artifact directories."""

    def __init__(
        self,
        settings: Settings,
        pipeline_factory: Callable[[Settings], TwoStagePipeline] = _pipeline,
    ) -> None:
        self.settings = settings
        self.pipeline_factory = pipeline_factory
        self.pipeline: TwoStagePipeline | None = None
        self.jobs: dict[str, Job] = {}
        self.queue: asyncio.Queue[tuple[Job, CreateJobRequest, TraceLayout]] = asyncio.Queue()
        self.worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self.settings.jobs_root.mkdir(parents=True, exist_ok=True)
        self.queue = asyncio.Queue()
        self.worker = asyncio.create_task(self._run(), name="venus-gpu-worker")

    async def stop(self) -> None:
        if self.worker is None:
            return
        self.worker.cancel()
        try:
            await self.worker
        except asyncio.CancelledError:
            pass
        self.worker = None

    async def submit(self, request: CreateJobRequest) -> Job:
        structure = parse_single_chain_pdb(request.pdb_text)
        layout = build_trace_layout(
            structure,
            request.left_anchor,
            request.right_anchor,
            request.generated_residue_count,
            max_residues=self.settings.max_residues,
        )
        job = Job(id=uuid.uuid4().hex)
        folder = self._job_dir(job.id)
        folder.mkdir(mode=0o700)
        (folder / "request.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")
        self._persist(job)
        self.jobs[job.id] = job
        await self.queue.put((job, request, layout))
        return job

    def get(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def result_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "stage2_result.pdb"

    async def _run(self) -> None:
        while True:
            item = await self.queue.get()
            try:
                await asyncio.to_thread(self._execute, *item)
            except Exception:
                # An unwritable status/traceback must not stop the entire FIFO.
                job = item[0]
                job.error = "Could not save job files. Check the server log."
                job.message = "Job storage failed"
                job.status = "failed"
                logging.exception("Job %s could not be persisted", job.id)
            finally:
                del item
                self.queue.task_done()

    def _execute(self, job: Job, request: CreateJobRequest, layout: TraceLayout) -> None:
        try:
            self._set(job, "stage1", 10, "Running Stage 1 sketch lifting and SSE prediction")
            if self.pipeline is None:
                self.pipeline = self.pipeline_factory(self.settings)
            stage1_out = self.pipeline.run_stage1(request, layout)
            self._set(job, "stage2", 65, "Running Stage 2 local refinement")
            refined_world = self.pipeline.run_stage2(
                stage1_out,
                seed=42,
                generated_sse=request.generated_sse,
            )
            self._set(job, "stage2", 95, "Writing final composite PDB")
            write_composite_pdb(self.result_path(job.id), layout, refined_world)
            job.backbone_ready = True
            if request.refold.enabled:
                self._set(job, "refold", 96, "Designing sequences with ProteinMPNN and refolding with ESMFold")
                del stage1_out
                self.pipeline.release()
                self.pipeline = None
                summary = run_refold(
                    self.result_path(job.id),
                    layout.repair_mask,
                    self._job_dir(job.id) / "refold",
                    request.refold,
                    self.settings,
                )
                message = (
                    "Refold complete: scTM > 0.5"
                    if summary["passes_scTM"]
                    else "Refold complete. No design passed scTM > 0.5."
                )
                job.refold_summary = summary
            else:
                message = "Stage 2 result is ready (refold disabled)"
            self._set(job, "completed", 100, message)
        except Exception:
            message = (
                "Refold failed. The Stage 2 PDB is still available."
                if job.backbone_ready
                else f"Inference failed during {job.status}."
            )
            self._set(job, "failed", 100, message, f"{message} See traceback.txt in the job directory.")
            self._job_dir(job.id).joinpath("traceback.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )

    def _set(self, job: Job, status: JobStatus, progress: int, message: str, error: str | None = None) -> None:
        job.progress = progress
        job.message = message
        job.error = error
        job.status = status
        self._persist(job)

    def _job_dir(self, job_id: str) -> Path:
        return self.settings.jobs_root / job_id

    def _persist(self, job: Job) -> None:
        folder = self._job_dir(job.id)
        temporary = folder / "status.json.tmp"
        temporary.write_text(
            json.dumps({"updated_at": _now(), **job.response().model_dump()}, indent=2), encoding="utf-8"
        )
        temporary.replace(folder / "status.json")


def create_app(
    settings: Settings | None = None,
    pipeline_factory: Callable[[Settings], TwoStagePipeline] = _pipeline,
) -> FastAPI:
    settings = settings or Settings.from_environment()
    manager = JobManager(settings, pipeline_factory=pipeline_factory)

    def _get_job(job_id: str) -> Job:
        try:
            return manager.get(job_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="job not found") from error

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await manager.start()
        try:
            yield
        finally:
            await manager.stop()

    app = FastAPI(title="VenusSketch", version="0.2.0", lifespan=lifespan)
    app.state.jobs = manager
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, exc: RequestValidationError) -> JSONResponse:
        # Avoid echoing entire uploads or non-finite JSON values in validation errors.
        detail = [{k: error[k] for k in ("loc", "msg", "type")} for error in exc.errors()[:10]]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/capabilities")
    def capabilities() -> dict:
        files = {
            "Stage 1 checkpoint": settings.stage1_checkpoint,
            "Stage 2 checkpoint": settings.stage2_checkpoint,
            "Stage 2 configuration": settings.stage2_config,
        }
        missing = [name for name, path in files.items() if not path.is_file()]
        for module, name in (("pymol", "PyMOL"), ("torch", "PyTorch"), ("PIL", "Pillow"),
                             ("yaml", "PyYAML"), ("einops", "einops")):
            if find_spec(module) is None:
                missing.append(name)
        evaluation_files = [
            settings.performance_eval_root / name for name in ("self_consistency.py", "pdb_utils.py", "metrics.py")
        ]
        return {
            "max_residues": settings.max_residues,
            "missing": missing,
            "refold_files_present": all(path.is_file() for path in evaluation_files)
            and (settings.proteinmpnn_root / "protein_mpnn_run.py").is_file()
            and (settings.proteinmpnn_root / "ca_model_weights").is_dir(),
        }

    @app.post("/api/jobs", response_model=JobResponse, status_code=202)
    async def create_job(request: CreateJobRequest) -> JobResponse:
        try:
            return (await manager.submit(request)).response()
        except PdbValidationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except OSError as error:
            raise HTTPException(status_code=503, detail="Could not save the job request") from error

    @app.get("/api/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        return _get_job(job_id).response()

    @app.get("/api/jobs/{job_id}/result.pdb")
    def download_result(job_id: str) -> FileResponse:
        job = _get_job(job_id)
        if not job.backbone_ready:
            raise HTTPException(status_code=409, detail="Stage 2 result is not ready")
        path = manager.result_path(job_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Result file is missing")
        return FileResponse(
            path,
            media_type="chemical/x-pdb",
            filename=f"venus_stage2_{job_id}.pdb",
        )

    @app.get("/api/jobs/{job_id}/refold.{extension}")
    def download_refold(job_id: str, extension: str) -> FileResponse:
        files = {
            "pdb": ("best_refold.pdb", "chemical/x-pdb"),
            "json": ("summary.json", "application/json"),
            "zip": ("refold_results.zip", "application/zip"),
        }
        if extension not in files:
            raise HTTPException(status_code=404, detail="Unknown refold artifact")
        job = _get_job(job_id)
        if not job.refold_summary:
            raise HTTPException(status_code=409, detail="Refold result is not ready")
        name, mime = files[extension]
        path = settings.jobs_root / job_id / "refold" / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Refold file is missing")
        return FileResponse(
            path,
            media_type=mime,
            filename=f"venus_refold_{job_id}.{extension}",
        )

    return app


app = create_app()
