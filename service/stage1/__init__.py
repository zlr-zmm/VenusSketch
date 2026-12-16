"""Stage 1: 2D sketch lifting and secondary-structure prediction."""
from .geometry import CameraFrame, GeometryError, interpolate_anchor_depths, resample_polyline
from .model import Stage1Model, Stage1Output, build_stage1_model
from .network import BackboneConfig, CurveRepairModel, Stage1ModelConfig
from .render import (
    TRAINING_FOV_DEG,
    Stage1RenderError,
    remap_points_to_training_fov,
    render_stage1_image,
    training_camera_state,
)

__all__ = [
    "BackboneConfig",
    "CameraFrame",
    "CurveRepairModel",
    "GeometryError",
    "Stage1Model",
    "Stage1ModelConfig",
    "Stage1Output",
    "Stage1RenderError",
    "TRAINING_FOV_DEG",
    "build_stage1_model",
    "interpolate_anchor_depths",
    "remap_points_to_training_fov",
    "render_stage1_image",
    "resample_polyline",
    "training_camera_state",
]
