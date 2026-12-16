"""Camera-frame transforms and 2D polyline resampling for Stage 1."""
from __future__ import annotations

from dataclasses import dataclass
from math import radians, tan

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..schemas import CameraState, Point2D, Vec3


class GeometryError(ValueError):
    pass


def _vector(value: Vec3) -> np.ndarray:
    return np.asarray([value.x, value.y, value.z], dtype=np.float32)


def _normalise(vector: np.ndarray, name: str) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        raise GeometryError(f"camera {name} vector must be non-zero")
    return vector / length


@dataclass(frozen=True)
class CameraFrame:
    """View frame with z = reference_depth - physical camera depth."""

    position: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    reference_depth: float
    focal_length_px: float
    width: int
    height: int

    @classmethod
    def from_state(cls, state: CameraState, content_world: np.ndarray) -> "CameraFrame":
        position = _vector(state.position)
        forward = _normalise(_vector(state.target) - position, "forward")
        right = _normalise(np.cross(forward, _vector(state.up)), "right")
        up = _normalise(np.cross(right, forward), "up")
        depths = (content_world - position[None, :]) @ forward
        if not np.isfinite(depths).all() or float(depths.min()) <= 1e-3:
            raise GeometryError("all content residues must be in front of the selected camera")
        focal = 0.5 * state.viewport_height / tan(radians(state.fov_deg) * 0.5)
        return cls(
            position=position,
            right=right,
            up=up,
            forward=forward,
            reference_depth=float(depths.mean()),
            focal_length_px=float(focal),
            width=state.viewport_width,
            height=state.viewport_height,
        )

    def depth(self, world: np.ndarray) -> np.ndarray:
        return (world - self.position[None, :]) @ self.forward

    def to_view(self, world: np.ndarray) -> np.ndarray:
        relative = world - self.position[None, :]
        depth = relative @ self.forward
        return np.stack(
            [relative @ self.right, relative @ self.up, self.reference_depth - depth], axis=-1
        ).astype(np.float32)

    def to_world(self, view: np.ndarray) -> np.ndarray:
        depth = self.reference_depth - view[:, 2]
        return (
            self.position[None, :]
            + view[:, 0:1] * self.right[None, :]
            + view[:, 1:2] * self.up[None, :]
            + depth[:, None] * self.forward[None, :]
        ).astype(np.float32)

    def project(self, world: np.ndarray) -> np.ndarray:
        relative = world - self.position[None, :]
        depth = relative @ self.forward
        return np.stack(
            [
                self.width * 0.5 + self.focal_length_px * (relative @ self.right) / depth,
                self.height * 0.5 - self.focal_length_px * (relative @ self.up) / depth,
            ],
            axis=-1,
        ).astype(np.float32)


def resample_polyline(points: list[Point2D], count: int) -> np.ndarray:
    """Sample a 2D polyline at evenly spaced arc-length intervals."""
    raw = np.asarray([[point.x, point.y] for point in points], dtype=np.float32)
    keep = np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-4]
    raw = raw[keep]
    if len(raw) < 2:
        raise GeometryError("sketch needs at least two distinct points")
    segments = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segments)]
    targets = np.linspace(0.0, cumulative[-1], count + 2, dtype=np.float32)[1:-1]
    x = np.interp(targets, cumulative, raw[:, 0])
    y = np.interp(targets, cumulative, raw[:, 1])
    return np.stack([x, y], axis=-1).astype(np.float32)


def interpolate_anchor_depths(left: float, right: float, generated_count: int) -> np.ndarray:
    return np.linspace(left, right, generated_count + 2, dtype=np.float32)[1:-1]


def pixel_to_perspective_ray(
    points_px: Tensor,
    focal_length_px: Tensor,
    image_width: Tensor,
    image_height: Tensor,
) -> Tensor:
    """Convert pixel coordinates to perspective camera-ray slopes (x/d, y/d)."""
    ray = torch.empty_like(points_px)
    ray[..., 0] = (points_px[..., 0] - image_width * 0.5) / focal_length_px
    ray[..., 1] = -(points_px[..., 1] - image_height * 0.5) / focal_length_px
    return ray


def bilinear_sample_2d(feature_map: Tensor, grid_xy: Tensor) -> Tensor:
    """Sample a (B, C, H, W) feature map at continuous grid coordinates (B, L, 2)."""
    _, _, height, width = feature_map.shape
    x = 2.0 * grid_xy[..., 0] / max(width - 1, 1) - 1.0
    y = 2.0 * grid_xy[..., 1] / max(height - 1, 1) - 1.0
    grid = torch.stack([x, y], dim=-1).unsqueeze(2)
    return F.grid_sample(feature_map, grid, mode="bilinear", align_corners=True).squeeze(-1).transpose(1, 2)
