"""Check the published example and the perspective view used for its sketch."""
from pathlib import Path

import numpy as np
import pytest

from service.pdb import build_trace_layout, parse_single_chain_pdb
from service.schemas import CreateJobRequest


EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "top7"


@pytest.fixture
def top7():
    job = CreateJobRequest.model_validate_json((EXAMPLE / "request.json").read_text())
    layout = build_trace_layout(
        parse_single_chain_pdb(job.pdb_text), job.left_anchor, job.right_anchor,
        job.generated_residue_count, max_residues=256,
    )
    return job, layout


def test_top7_requests_differ_only_in_user_labels(top7):
    job, _ = top7
    control = CreateJobRequest.model_validate_json((EXAMPLE / "unlabeled.json").read_text())
    assert job.generated_sse == [1] * 15
    assert control == job.model_copy(update={"generated_sse": None})


@pytest.mark.parametrize("filename", ["stage2_result.pdb", "unlabeled.pdb"])
def test_top7_saved_scaffold(top7, filename):
    job, layout = top7
    assert job.pdb_text == (EXAMPLE / "input.pdb").read_text()
    result = parse_single_chain_pdb((EXAMPLE / filename).read_text())
    assert len(result.residues) == layout.total_count == 100
    fixed = layout.structure.ca_coords[list(layout.fixed_indices)]
    assert len(fixed) == 85
    np.testing.assert_array_equal(result.ca_coords[~layout.repair_mask], fixed)


def test_pymol_perspective_keeps_scaffold_visible(top7):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    pytest.importorskip("pymol")
    from service.stage1.geometry import CameraFrame
    from service.stage1.render import _content_pdb, _pymol_view18, _render_pymol_context

    job, layout = top7
    xyz = layout.structure.ca_coords[list(layout.fixed_indices)]
    frame = CameraFrame.from_state(job.camera, xyz)
    view = _pymol_view18(frame, xyz)

    # Changing the PyMOL pivot must preserve the projected sketch coordinates.
    rotation = np.asarray(view[:9]).reshape(3, 3, order="F")
    camera = (xyz - view[12:15]) @ rotation.T + view[9:12]
    pixels = camera[:, :2] * [1, -1] * frame.focal_length_px / -camera[:, 2:]
    pixels += [frame.width / 2, frame.height / 2]
    np.testing.assert_allclose(pixels, frame.project(xyz), rtol=0, atol=1e-3)

    # A zero pivot distance can give a white image even with correct projections.
    image = _render_pymol_context(_content_pdb(layout), view, frame.width, frame.height)
    assert np.mean(np.asarray(image) < 245) > 0.01
