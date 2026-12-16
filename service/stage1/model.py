"""Stage 1 model loader, perspective input builder, and 2D-to-3D lifting inference."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ..config import Settings
from ..pdb import TraceLayout, iter_content_atoms
from ..schemas import CreateJobRequest, Point2D
from .geometry import CameraFrame, interpolate_anchor_depths, resample_polyline
from .network import BackboneConfig, CurveRepairModel, Stage1ModelConfig
from .render import remap_points_to_training_fov, render_stage1_image, training_camera_state


_IMAGENET_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
_IMAGENET_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def _filter_dataclass_fields(cls: type, values: dict) -> dict:
    defaults = cls()
    return {key: value for key, value in values.items() if hasattr(defaults, key)}


def build_stage1_model(saved_model_cfg: dict | None = None) -> CurveRepairModel:
    values = dict(saved_model_cfg or {})
    backbone_values = _filter_dataclass_fields(BackboneConfig, dict(values.get("backbone", {})))
    # DINOv3 weights are already stored inside the Stage 1 checkpoint.
    backbone_values["pretrain_dir"] = None
    values["backbone"] = BackboneConfig(**backbone_values)
    config = Stage1ModelConfig(**_filter_dataclass_fields(Stage1ModelConfig, values))
    return CurveRepairModel(config)


@dataclass(frozen=True)
class Stage1Output:
    layout: TraceLayout
    frame: CameraFrame
    coords_view: torch.Tensor
    sse: torch.Tensor
    repair_mask: torch.Tensor
    valid_mask: torch.Tensor


class Stage1Model:
    """Lifts a 2D sketch + PyMOL context image into 3D view-frame CA coordinates and SSE labels."""

    def __init__(self, settings: Settings, device: torch.device) -> None:
        self.settings = settings
        self.device = device
        self.model: CurveRepairModel | None = None
        self.coordinate_scale: float = 10.0

    def load(self) -> None:
        if self.model is not None:
            return
        checkpoint = torch.load(self.settings.stage1_checkpoint, map_location="cpu", weights_only=True)
        model = build_stage1_model(checkpoint["config"].get("model"))
        state = {
            key: value
            for key, value in checkpoint["model"].items()
            if not key.startswith("heads.oct_head.")
        }
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        self.coordinate_scale = float(model.cfg.coordinate_scale_A)

    def predict(self, request: CreateJobRequest, layout: TraceLayout) -> Stage1Output:
        self.load()
        frame, batch = self._prepare_batch(request, layout)
        with torch.inference_mode():
            output = self.model(batch)
            scale = batch["coordinate_scale_A"][:, None, None]
            center = batch["content_center"][:, None, :]
            coords_view = output["xyz_pred_view_norm"].float() * scale + center
            sse = output["sse_logits"].argmax(dim=-1).long()
        return Stage1Output(
            layout=layout,
            frame=frame,
            coords_view=coords_view,
            sse=sse,
            repair_mask=batch["repair_mask"].bool(),
            valid_mask=batch["valid_mask"].bool(),
        )

    def _prepare_batch(self, request: CreateJobRequest, layout: TraceLayout) -> tuple[CameraFrame, dict[str, torch.Tensor]]:
        content_world = np.stack(
            [residue.ca for _, residue in iter_content_atoms(layout)], axis=0
        ).astype(np.float32)
        model_camera = training_camera_state(request.camera)
        frame = CameraFrame.from_state(model_camera, content_world)
        sketch_points = remap_points_to_training_fov(request.sketch_points, request.camera)
        initial_view, pixels, depths, curve = self._make_initial_trace(sketch_points, layout, frame)
        image = render_stage1_image(layout, frame, curve)

        image_size = self.settings.stage1_image_size
        sx = image_size / frame.width
        sy = image_size / frame.height
        pixels = pixels * np.asarray([sx, sy], dtype=np.float32)
        focal = frame.focal_length_px * sy
        image_tensor = self._image_tensor(image, image_size)

        repair = layout.repair_mask
        valid = np.ones(layout.total_count, dtype=bool)
        content = ~repair
        content_center = initial_view[content].mean(axis=0)
        xyz_norm = (initial_view - content_center[None, :]) / self.coordinate_scale
        rays = np.empty_like(pixels)
        rays[:, 0] = (pixels[:, 0] - image_size * 0.5) / focal
        rays[:, 1] = -(pixels[:, 1] - image_size * 0.5) / focal
        seq_position = np.linspace(0.0, 1.0, layout.total_count, dtype=np.float32)
        curve_input = np.concatenate(
            [rays, xyz_norm[:, 2:3], repair.astype(np.float32)[:, None], seq_position[:, None]],
            axis=-1,
        )
        grid = image_size // 16
        residue_grid = np.clip(pixels / image_size * grid, 0.0, grid - 1e-4)

        def tensor(value: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.as_tensor(value, dtype=dtype).unsqueeze(0).to(self.device)

        batch = {
            "images": image_tensor.unsqueeze(0).to(self.device),
            "residue_grid": tensor(residue_grid),
            "curve_input_norm": tensor(curve_input),
            "prior_xy_rel_norm": tensor(xyz_norm[:, :2]),
            "depth_prior_rel_norm": tensor(xyz_norm[:, 2]),
            "ray_input": tensor(rays),
            "coords2d_input_px": tensor(pixels),
            "focal_length_px": torch.tensor([focal], dtype=torch.float32, device=self.device),
            "image_width": torch.tensor([image_size], dtype=torch.float32, device=self.device),
            "image_height": torch.tensor([image_size], dtype=torch.float32, device=self.device),
            "camera_depth_prior_A": tensor(depths),
            "perspective_mask": torch.tensor([True], dtype=torch.bool, device=self.device),
            "coordinate_scale_A": torch.tensor([self.coordinate_scale], dtype=torch.float32, device=self.device),
            "camera_calibration": torch.tensor(
                [[focal / frame.reference_depth / self.coordinate_scale, 0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=self.device,
            ),
            "content_center": tensor(content_center),
            "xyz_input_view_norm": tensor(xyz_norm),
            "repair_mask": tensor(repair, torch.bool),
            "content_mask": tensor(content, torch.bool),
            "valid_mask": tensor(valid, torch.bool),
            "seq_idx": torch.arange(layout.total_count, dtype=torch.long, device=self.device).unsqueeze(0),
        }
        return frame, batch

    def _make_initial_trace(
        self, sketch_points: list[Point2D], layout: TraceLayout, frame: CameraFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Point2D]]:
        source = layout.structure
        left = source.residues[layout.left_index]
        right = source.residues[layout.right_index]
        anchor_pixels = frame.project(np.stack([left.ca, right.ca])).astype(np.float32)
        curve = [
            Point2D(x=float(anchor_pixels[0, 0]), y=float(anchor_pixels[0, 1])),
            *sketch_points,
            Point2D(x=float(anchor_pixels[1, 0]), y=float(anchor_pixels[1, 1])),
        ]
        generated_pixels = resample_polyline(curve, layout.generated_count + 2)[1:-1]
        anchor_depths = frame.depth(np.stack([left.ca, right.ca]))
        generated_depths = interpolate_anchor_depths(
            float(anchor_depths[0]), float(anchor_depths[1]), layout.generated_count
        )

        final_world: list[np.ndarray] = []
        final_pixels: list[np.ndarray] = []
        final_depths: list[float] = []
        for source_index in range(0, layout.left_index + 1):
            point = source.residues[source_index].ca
            final_world.append(point)
            final_pixels.append(frame.project(point[None, :])[0])
            final_depths.append(float(frame.depth(point[None, :])[0]))
        for pixel, depth in zip(generated_pixels, generated_depths):
            ray_x = (pixel[0] - frame.width * 0.5) / frame.focal_length_px
            ray_y = -(pixel[1] - frame.height * 0.5) / frame.focal_length_px
            world = (
                frame.position
                + ray_x * depth * frame.right
                + ray_y * depth * frame.up
                + depth * frame.forward
            ).astype(np.float32)
            final_world.append(world)
            final_pixels.append(pixel)
            final_depths.append(float(depth))
        for source_index in range(layout.right_index, len(source.residues)):
            point = source.residues[source_index].ca
            final_world.append(point)
            final_pixels.append(frame.project(point[None, :])[0])
            final_depths.append(float(frame.depth(point[None, :])[0]))
        return (
            frame.to_view(np.stack(final_world).astype(np.float32)),
            np.stack(final_pixels).astype(np.float32),
            np.asarray(final_depths, dtype=np.float32),
            curve,
        )

    @staticmethod
    def _image_tensor(image: Image.Image, size: int) -> torch.Tensor:
        resized = image.resize((size, size), Image.Resampling.LANCZOS)
        values = (np.asarray(resized, dtype=np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        return torch.from_numpy(values.transpose(2, 0, 1).copy())
