"""PyMOL perspective context renderer and 2D sketch overlay for Stage 1."""
from __future__ import annotations

from math import radians, tan
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw

from ..pdb import TraceLayout, iter_content_atoms
from ..schemas import CameraState, Point2D, Vec3
from .geometry import CameraFrame


TRAINING_FOV_DEG = 20.0
_PYMOL_LOCK = Lock()
_PYMOL_STARTED = False


class Stage1RenderError(RuntimeError):
    """Raised when the PyMOL Stage 1 input image cannot be rendered."""


def training_camera_state(state: CameraState, *, fov_deg: float = TRAINING_FOV_DEG) -> CameraState:
    """Canonicalize camera FOV while preserving target-plane magnification."""
    if state.projection != "perspective":
        raise Stage1RenderError("Stage 1 requires Mol* perspective projection; switch the camera mode to Perspective.")
    position = np.asarray([state.position.x, state.position.y, state.position.z], dtype=np.float64)
    target = np.asarray([state.target.x, state.target.y, state.target.z], dtype=np.float64)
    direction = target - position
    distance = float(np.linalg.norm(direction))
    if distance <= 1e-6:
        raise Stage1RenderError("camera position and target must differ")
    forward = direction / distance
    canonical_distance = distance * tan(radians(state.fov_deg) * 0.5) / tan(radians(fov_deg) * 0.5)
    canonical_position = target - forward * canonical_distance
    return CameraState(
        position=Vec3(x=float(canonical_position[0]), y=float(canonical_position[1]), z=float(canonical_position[2])),
        target=state.target,
        up=state.up,
        fov_deg=fov_deg,
        viewport_width=state.viewport_width,
        viewport_height=state.viewport_height,
        projection="perspective",
    )


def remap_points_to_training_fov(
    points: list[Point2D], state: CameraState, *, fov_deg: float = TRAINING_FOV_DEG,
) -> list[Point2D]:
    """Keep each hand-drawn pixel's viewing ray while changing the FOV."""
    source_focal = 0.5 * state.viewport_height / tan(radians(state.fov_deg) * 0.5)
    target_focal = 0.5 * state.viewport_height / tan(radians(fov_deg) * 0.5)
    scale = target_focal / source_focal
    center_x = state.viewport_width * 0.5
    center_y = state.viewport_height * 0.5
    return [
        Point2D(x=center_x + (point.x - center_x) * scale, y=center_y + (point.y - center_y) * scale)
        for point in points
    ]


def render_stage1_image(
    layout: TraceLayout,
    frame: CameraFrame,
    curve: list[Point2D],
) -> Image.Image:
    """Render the PyMOL scaffold context image with the 2D sketch overlay."""
    content_pdb = _content_pdb(layout)
    content_world = np.stack([residue.ca for _, residue in iter_content_atoms(layout)]).astype(np.float32)
    view18 = _pymol_view18(frame, content_world)
    background = _render_pymol_context(content_pdb, view18, frame.width, frame.height)
    return _draw_curve_overlay(background, curve)


def _content_pdb(layout: TraceLayout) -> str:
    lines: list[str] = []
    for source_index in layout.fixed_indices:
        lines.extend(layout.structure.residues[source_index].atom_lines)
    return "\n".join(lines) + "\nEND\n"


def _pymol_view18(frame: CameraFrame, content_world: np.ndarray) -> list[float]:
    # PyMOL rotation matrix rows: right, up, -forward.
    rotation = np.stack([frame.right, frame.up, -frame.forward], axis=0)
    depths = frame.depth(content_world)
    clip_padding = max(6.0, float(depths.max() - depths.min()) * 0.1)
    clip_near = max(0.01, float(depths.min()) - clip_padding)
    clip_far = float(depths.max()) + clip_padding
    # PyMOL needs a nonzero camera-to-origin distance for perspective rendering.
    # Move the pivot onto the viewing axis and compensate in camera space.
    distance = frame.reference_depth
    origin = frame.position + distance * frame.forward
    return [
        *rotation.reshape(-1, order="F").astype(float).tolist(),
        0.0, 0.0, -distance,
        *origin.astype(float).tolist(),
        clip_near, clip_far, -TRAINING_FOV_DEG,
    ]


def _render_pymol_context(content_pdb: str, view18: list[float], width: int, height: int) -> Image.Image:
    global _PYMOL_STARTED
    with _PYMOL_LOCK:
        try:
            import pymol
            from pymol import cmd
        except ImportError as error:
            raise Stage1RenderError("PyMOL is required to render the Stage 1 model input") from error
        if not _PYMOL_STARTED:
            pymol.finish_launching(["pymol", "-cq"])
            _PYMOL_STARTED = True
        cmd.reinitialize()
        cmd.read_pdbstr(content_pdb, "content")
        cmd.bg_color("white")
        cmd.set("opaque_background", 1)
        cmd.set("orthoscopic", "off")
        cmd.set("field_of_view", TRAINING_FOV_DEG)
        cmd.set("antialias", 0)
        cmd.set("depth_cue", 0)
        cmd.set("specular", 0)
        cmd.set("cartoon_gap_cutoff", 0)
        cmd.hide("everything", "all")
        cmd.show("cartoon", "content")
        cmd.set_color("content_gray", "[170, 170, 170]")
        cmd.color("content_gray", "content")
        cmd.set_view(view18)
        with TemporaryDirectory(prefix="venussketch_pymol_") as temporary:
            output = f"{temporary}/input.png"
            cmd.png(output, width=int(width), height=int(height), dpi=72, ray=0, quiet=1)
            with Image.open(output) as image:
                return image.convert("RGB").copy()


def _draw_curve_overlay(background: Image.Image, curve: list[Point2D]) -> Image.Image:
    scale = 3
    width, height = background.size
    base = background.convert("RGBA").resize((width * scale, height * scale), Image.Resampling.BICUBIC)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.line(
        [(point.x * scale, point.y * scale) for point in curve],
        fill=(40, 40, 40, 245),
        width=4 * scale,
        joint="curve",
    )
    return Image.alpha_composite(base, overlay).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
