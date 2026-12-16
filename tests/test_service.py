"""HTTP, file-format and queue regression tests using synthetic records."""
import json
import time
import zipfile
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from service import app as api
from service.config import Settings
from service.pdb import build_trace_layout, parse_single_chain_pdb, write_composite_pdb
from service.refold.worker import clean_json, write_archive
from service.schemas import CreateJobRequest


def atom(n, chain="A", insertion=" "):
    return (f"ATOM  {n:5}  CA  GLY {chain}{n:4}{insertion}   "
            f"{float(n):8.3f}{1.:8.3f}{0.:8.3f}  0.85 12.25           C")


@pytest.fixture
def payload():
    return {
        "pdb_text": "\n".join([atom(1), atom(2), atom(3, insertion="B"), atom(4)]),
        "left_anchor": {"chain": "A", "residue_number": 1, "insertion_code": " "},
        "right_anchor": {"chain": "A", "residue_number": 3, "insertion_code": "B"},
        "generated_residue_count": 2,
        "camera": {"position": {"x": 0, "y": 0, "z": 1}, "target": {"x": 0, "y": 0, "z": 0},
                   "up": {"x": 0, "y": 1, "z": 0}, "fov_deg": 45, "viewport_width": 200, "viewport_height": 200},
        "sketch_points": [{"x": 0, "y": 0}, {"x": 100, "y": 100}],
        "refold": {"enabled": False},
    }


class StubPipeline:
    def __init__(self, settings):
        pass

    def run_stage1(self, request, layout):
        return layout.total_count

    def run_stage2(self, size, **kwargs):
        return np.zeros((size, 3))

    def release(self):
        pass


@pytest.fixture
def client(tmp_path):
    settings = Settings(jobs_root=tmp_path, max_residues=8,
                        stage1_checkpoint=tmp_path / "missing.pt", performance_eval_root=tmp_path)
    with TestClient(api.create_app(settings, StubPipeline)) as client:
        yield client


def finish(client, job_id):
    for _ in range(200):
        state = client.get(f"/api/jobs/{job_id}").json()
        if state["status"] in ("completed", "failed"):
            return state
        time.sleep(.02)
    pytest.fail("Status never reached a terminal state")


def test_capabilities_are_separate_from_health(client):
    assert client.get("/openapi.json").json()["info"]["title"] == "VenusSketch"
    assert client.get("/api/health").json() == {"status": "ok"}
    info = client.get("/api/capabilities").json()
    assert "Stage 1 checkpoint" in info["missing"]
    assert info["max_residues"] == 8
    assert not info["refold_files_present"]
    assert client.get("/api/jobs/unknown").status_code == 404


def test_export_preserves_fixed_columns(client, payload, tmp_path):
    payload["screenshot_data_url"] = "a legacy browser screenshot"
    response = client.post("/api/jobs", json=payload)
    assert response.status_code == 202
    job_id = response.json()["id"]
    final = finish(client, job_id)
    assert final["status"] == "completed"
    records = [s for s in client.get(final["result_url"]).text.splitlines() if s.startswith("ATOM")]
    assert [int(line[22:26]) for line in records] == [1, 2, 3, 4, 5]
    assert records[3][26] == " "
    assert records[3][27:] == atom(3, insertion="B")[27:]
    assert all(record[76:78] == " C" for record in records)
    assert [line[60:66] for line in records] == [" 12.25", "  1.00", "  1.00", " 12.25", " 12.25"]
    saved = json.loads((tmp_path / job_id / "request.json").read_text())
    assert "screenshot_data_url" not in saved
    assert client.get(f"/api/jobs/{job_id}/refold.zip").status_code == 409
    (tmp_path / job_id / "stage2_result.pdb").unlink()
    assert client.get(final["result_url"]).status_code == 404


@pytest.mark.parametrize("bad", [
    {"generated_sse": [0]}, {"generated_residue_count": 6}, {"generated_residue_count": 1.2},
    {"refold": {"num_designs": 33}}, {"refold": {"sampling_temp": 0}},
    {"pdb_text": "MODEL        1\n" + atom(1) + "\nENDMDL\nMODEL        2\n" + atom(3)},
    {"pdb_text": atom(1) + "\n" + atom(3, "B", "B")},
    {"sketch_points": [{"x": 1, "y": 1}] * 2},
    {"sketch_points": [{"x": 1, "y": 1}, {"x": 201, "y": 1}]},
    {"right_anchor": {"chain": "A", "residue_number": 1}},
    {"right_anchor": {"chain": "A", "residue_number": 3}},
])
def test_invalid_request_never_enqueued(client, payload, bad):
    response = client.post("/api/jobs", json={**payload, **bad})
    assert response.status_code == 422
    assert "pdb_text" not in response.text or "ATOM" not in response.text
    assert not client.app.state.jobs.jobs


def test_projection_and_nonfinite_values(client, payload):
    payload["camera"]["projection"] = "orthographic"
    assert client.post("/api/jobs", json=payload).status_code == 422
    payload["camera"]["projection"] = "perspective"
    payload["camera"]["position"]["z"] = "nan"
    assert client.post("/api/jobs", json=payload).status_code == 422
    payload["camera"]["position"]["z"] = 1
    payload["pdb_text"] = payload["pdb_text"].replace("   1.000", "     nan")
    assert client.post("/api/jobs", json=payload).status_code == 422


def test_blank_chain_and_heteroatom():
    pdb = "\n".join([atom(1, " "), atom(2, " "), atom(3, "B").replace("ATOM  ", "HETATM")])
    structure = parse_single_chain_pdb(pdb)
    assert structure.chain == "_"
    assert len(structure.residues) == 2


def test_export_refuses_invalid_coordinates(payload, tmp_path):
    request = CreateJobRequest.model_validate(payload)
    layout = build_trace_layout(parse_single_chain_pdb(request.pdb_text), request.left_anchor,
                                request.right_anchor, 2, max_residues=10)
    for bad in (np.nan, np.inf, 10000.):
        with pytest.raises(ValueError):
            write_composite_pdb(tmp_path / "invalid.pdb", layout, np.full((5, 3), bad))
    assert not (tmp_path / "invalid.pdb").exists()


@pytest.mark.parametrize("fail", [False, True])
def test_partial_result_and_downloads(client, payload, monkeypatch, fail, tmp_path):
    def refold(pdb, mask, folder, options, settings):
        if fail:
            raise RuntimeError("private-server-path")
        folder.mkdir()
        (folder / "summary.json").write_text("{}")
        (folder / "best_refold.pdb").write_text("test")
        (folder / "refold_results.zip").write_bytes(b"test")
        return {"passes_scTM": False}

    monkeypatch.setattr(api, "run_refold", refold)
    payload["refold"]["enabled"] = True
    state = finish(client, client.post("/api/jobs", json=payload).json()["id"])
    assert state["status"] == ("failed" if fail else "completed")
    assert client.get(state["result_url"]).status_code == 200
    assert "private-server-path" not in str(state)
    for ext in ("pdb", "json", "zip"):
        assert client.get(f"/api/jobs/{state['id']}/refold.{ext}").status_code == (409 if fail else 200)
    assert (tmp_path / state["id"] / "traceback.txt").exists() == fail


def test_fifo_survives_an_exception(client, payload, monkeypatch):
    resume = Event()
    calls = []

    def stage1(self, request, layout):
        calls.append(layout.generated_count)
        if len(calls) == 1:
            resume.wait(4)
            raise ValueError("first job failed")
        return layout.total_count

    monkeypatch.setattr(StubPipeline, "run_stage1", stage1)
    first = client.post("/api/jobs", json=payload).json()["id"]
    second = client.post("/api/jobs", json=dict(payload, generated_residue_count=3)).json()["id"]
    try:
        assert client.get(f"/api/jobs/{first}/result.pdb").status_code == 409
        assert client.get(f"/api/jobs/{second}").json()["status"] == "queued"
    finally:
        resume.set()
    assert finish(client, first)["status"] == "failed"
    assert finish(client, second)["status"] == "completed"
    assert calls == [2, 3]


def test_archive_excludes_unrelated_files_and_paths(tmp_path):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    pdb = evaluation / "fake.pdb"
    pdb.write_text("test")
    for name in ("repair_mask.json", "summary.json", "best_refold.pdb", "sequences.fasta", "private.txt"):
        (tmp_path / name).write_text("test")
    (tmp_path / "protocol.json").write_text(json.dumps({"proteinmpnn_root": str(tmp_path)}))
    designs = clean_json([{"pdb": pdb, "index": np.int32(1), "scTM": np.nan, "extra": str(tmp_path)}])
    (tmp_path / "all_designs.json").write_text(json.dumps(designs, allow_nan=False))
    write_archive(tmp_path)
    with zipfile.ZipFile(tmp_path / "refold_results.zip") as archive:
        assert "private.txt" not in archive.namelist()
        assert all(str(tmp_path).encode() not in archive.read(name) for name in archive.namelist())
        design = json.loads(archive.read("all_designs.json"))[0]
        assert design["scTM"] is None
        assert archive.read(design["pdb"]) == b"test"


@pytest.mark.parametrize("options", [
    {"stage2_steps": 0}, {"stage2_t_start": float("nan")}, {"refold_timeout": -1},
    {"max_residues": 2}, {"stage1_image_size": 0},
])
def test_invalid_server_configuration(options):
    with pytest.raises(ValueError, match="VENUS_"):
        Settings(**options)


def test_storage_failure_does_not_create_ghost_job(client, payload, monkeypatch):
    def broken_storage(job):
        raise OSError("private-filesystem-detail")

    monkeypatch.setattr(client.app.state.jobs, "_persist", broken_storage)
    response = client.post("/api/jobs", json=payload)
    assert response.status_code == 503
    assert "private-filesystem-detail" not in response.text
    assert not client.app.state.jobs.jobs


def test_disk_failure_during_job_does_not_kill_worker(client, payload, monkeypatch):
    manager = client.app.state.jobs
    persist = manager._persist

    def fail_on_stage1(job):
        if job.status != "queued":
            raise OSError("private-filesystem-detail")
        persist(job)

    monkeypatch.setattr(manager, "_persist", fail_on_stage1)
    job_id = client.post("/api/jobs", json=payload).json()["id"]
    state = finish(client, job_id)
    assert state["status"] == "failed"
    assert "private-filesystem-detail" not in str(state)
    monkeypatch.setattr(manager, "_persist", persist)
    next_id = client.post("/api/jobs", json=payload).json()["id"]
    assert finish(client, next_id)["status"] == "completed"


def test_ui_example_matches_docs():
    from pathlib import Path
    sample = Path(__file__).resolve().parents[1] / "docs" / "synthetic-trace.pdb"
    structure = parse_single_chain_pdb(sample.read_text())
    assert len(structure.residues) == 29
    assert [structure.residues[i].key for i in (11, 16)] == [("A", 12, ""), ("A", 17, "")]


@pytest.mark.parametrize("bad", [["false", "true"], [False, 0], [[True]], None])
def test_invalid_cli_mask_does_not_overwrite_input(tmp_path, payload, bad):
    from types import SimpleNamespace
    from service.refold.worker import evaluate

    pdb = tmp_path / "input.pdb"
    mask = tmp_path / "mask.json"
    pdb.write_text(payload["pdb_text"])
    mask.write_text(json.dumps(bad))
    args = SimpleNamespace(pdb=pdb, mask=mask, output=tmp_path / "out", num_designs=1, sampling_temp=.1)
    with pytest.raises(ValueError, match="booleans"):
        evaluate(args)
    assert pdb.read_text() == payload["pdb_text"]
    assert not list(args.output.iterdir())
