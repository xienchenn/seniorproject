# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""This file contains the render state machine, which is responsible for deciding when to render the image"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple, get_args

import numpy as np
import torch
import torch.nn.functional as F
from viser import ClientHandle

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.model_components.renderers import background_color_override_context
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.utils import colormaps, writer
from nerfstudio.utils.writer import GLOBAL_BUFFER, EventName, TimeWriter
from nerfstudio.viewer.utils import CameraState, get_camera
from nerfstudio.viewer_legacy.server import viewer_utils

if TYPE_CHECKING:
    from nerfstudio.viewer.viewer import Viewer

LOGGER = logging.getLogger(__name__)

RenderStates = Literal["low_move", "low_static", "high"]
RenderActions = Literal["rerender", "move", "static", "step"]


@dataclass
class RenderAction:
    """Message to the render state machine"""

    action: RenderActions
    """The action to take """
    camera_state: CameraState
    """The current camera state """


class RenderStateMachine(threading.Thread):
    """The render state machine is responsible for deciding how to render the image.
    It decides the resolution and whether to interrupt the current render.

    Args:
        viewer: the viewer state
    """

    def __init__(self, viewer: Viewer, viser_scale_ratio: float, client: ClientHandle):
        threading.Thread.__init__(self)
        self.transitions: Dict[RenderStates, Dict[RenderActions, RenderStates]] = {
            s: {} for s in get_args(RenderStates)
        }
        # by default, everything is a self-transition
        for a in get_args(RenderActions):
            for s in get_args(RenderStates):
                self.transitions[s][a] = s
        # then define the actions between states
        self.transitions["low_move"]["static"] = "low_static"
        self.transitions["low_static"]["static"] = "high"
        self.transitions["low_static"]["step"] = "high"
        self.transitions["low_static"]["move"] = "low_move"
        self.transitions["high"]["move"] = "low_move"
        self.transitions["high"]["rerender"] = "low_static"
        self.next_action: Optional[RenderAction] = None
        self.state: RenderStates = "low_static"
        self.render_trigger = threading.Event()
        self.target_fps = 30
        self.viewer = viewer
        self.interrupt_render_flag = False
        self.daemon = True
        self.output_keys = {}
        self.viser_scale_ratio = viser_scale_ratio
        self.client = client
        self.running = True
        self._toon_shade_missing_geom_warned = False
        self._toon_ray_origins: Optional[torch.Tensor] = None
        self._toon_ray_directions: Optional[torch.Tensor] = None
        self._prev_2d_frame: Optional[torch.Tensor] = None
        self._prev_2d_resolution: Optional[Tuple[int, int]] = None
        self._prev_style_mode: str = "off"

    def _gaussian_blur(self, tensor: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
        """Applies a separable Gaussian blur to (B, C, H, W) tensors."""
        if kernel_size % 2 == 0:
            kernel_size += 1
        radius = kernel_size // 2
        coords = torch.arange(kernel_size, dtype=tensor.dtype, device=tensor.device) - radius
        kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
        kernel_1d = (kernel_1d / kernel_1d.sum()).view(1, 1, kernel_size, 1)
        channels = int(tensor.shape[1])
        kernel_h = kernel_1d.expand(channels, -1, -1, -1).contiguous()
        padded = F.conv2d(tensor, kernel_h, padding=(radius, 0), groups=channels)
        kernel_v = kernel_1d.transpose(2, 3).expand(channels, -1, -1, -1).contiguous()
        return F.conv2d(padded, kernel_v, padding=(0, radius), groups=channels)

    def _sobel_gradients(self, tensor: torch.Tensor) -> torch.Tensor:
        """Returns gradient magnitude for (B, 1, H, W) tensors."""
        sobel_x = tensor.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]])
        sobel_y = tensor.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])
        sobel_x = sobel_x.view(1, 1, 3, 3)
        sobel_y = sobel_y.view(1, 1, 3, 3)
        grad_x = F.conv2d(tensor, sobel_x, padding=1)
        grad_y = F.conv2d(tensor, sobel_y, padding=1)
        return torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)

    def _prepare_depth_map(self, depth_tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Returns a 2D depth map if possible."""
        if depth_tensor is None:
            return None
        depth = depth_tensor
        while depth.ndim > 3:
            depth = depth[0]
        if depth.ndim == 3:
            if depth.shape[-1] == 1:
                depth = depth[..., 0]
            else:
                depth = depth.mean(dim=-1)
        if depth.ndim != 2:
            return None
        return depth

    def _prepare_normal_map(self, normal_tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Returns an HxWx3 normal map if the buffer exists."""
        if normal_tensor is None:
            return None
        normals = normal_tensor
        while normals.ndim > 3:
            normals = normals[0]
        if normals.ndim != 3 or normals.shape[-1] < 3:
            return None
        return normals[..., :3]

    def _estimate_normals_from_depth(
        self,
        depth_map: torch.Tensor,
        ray_origins: torch.Tensor,
        ray_directions: torch.Tensor,
    ) -> torch.Tensor:
        """Approximates world-space normals via finite differences on reconstructed surface points."""
        depth = depth_map
        if depth.ndim == 3:
            depth = depth[..., 0]
        origins = ray_origins.to(depth.device, depth.dtype)
        directions = F.normalize(ray_directions.to(depth.device, depth.dtype), dim=-1, eps=1e-6)
        depth = depth.clamp_min(0.0)
        depth_filtered = self._gaussian_blur(depth.unsqueeze(0).unsqueeze(0), kernel_size=9, sigma=2.0).squeeze(0).squeeze(0)
        positions = origins + directions * depth_filtered.unsqueeze(-1)
        diff_u = torch.zeros_like(positions)
        diff_v = torch.zeros_like(positions)
        diff_u[:, 1:-1, :] = positions[:, 2:, :] - positions[:, :-2, :]
        diff_v[1:-1, :, :] = positions[2:, :, :] - positions[:-2, :, :]
        diff_u[:, 0, :] = positions[:, 1, :] - positions[:, 0, :]
        diff_u[:, -1, :] = positions[:, -1, :] - positions[:, -2, :]
        diff_v[0, :, :] = positions[1, :, :] - positions[0, :, :]
        diff_v[-1, :, :] = positions[-1, :, :] - positions[-2, :, :]
        normals = torch.cross(diff_u, diff_v, dim=-1)
        normals = F.normalize(normals, dim=-1, eps=1e-6)
        return normals

    def _apply_toon_shading(self, image: torch.Tensor, outputs: Dict[str, Any]) -> torch.Tensor:
        """Stylize the RGB image according to the selected mode."""
        mode = getattr(self.viewer.control_panel, "stylization_mode", "off")
        two_d_modes = {"toon_2d", "posterization", "noise_dots", "pixel_art", "american_cartoon"}
        if mode == "off":
            self._prev_2d_frame = None
            self._prev_style_mode = "off"
            return image
        if mode not in two_d_modes:
            self._prev_2d_frame = None
            self._prev_style_mode = "off"
        if mode == "toon_3d":
            return self._apply_geometry_toon_shading(image, outputs)
        if mode == "posterization":
            return self._apply_temporal_consistency(self._apply_posterization_shading(image), mode)
        if mode == "noise_dots":
            return self._apply_temporal_consistency(self._apply_noise_dots_shading(image), mode)
        if mode == "pixel_art":
            return self._apply_temporal_consistency(self._apply_pixel_art_shading(image), mode)
        if mode == "american_cartoon":
            return self._apply_temporal_consistency(self._apply_american_cartoon_shading(image), mode)
        if mode == "ink_outline_3d":
            return self._apply_ink_outline_shading(image, outputs)
        if mode == "anime_bloom_3d":
            return self._apply_anime_bloom_shading(image, outputs)
        # Default to the classic 2D toon shading.
        return self._apply_temporal_consistency(self._apply_screen_space_toon_shading(image), "toon_2d")

    def _get_geometry_buffers(self, outputs: Dict[str, Any]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Fetches depth and normal maps from model outputs or reconstructs them."""
        depth_tensor = outputs.get("depth")
        if depth_tensor is None:
            depth_tensor = outputs.get("expected_depth") or outputs.get("gl_z_buf_depth")
        depth_buffer = self._prepare_depth_map(depth_tensor)

        normal_tensor = outputs.get("normals") or outputs.get("normal") or outputs.get("pred_normals")
        normal_buffer = self._prepare_normal_map(normal_tensor)
        if (
            normal_buffer is None
            and depth_buffer is not None
            and self._toon_ray_origins is not None
            and self._toon_ray_directions is not None
        ):
            normal_buffer = self._estimate_normals_from_depth(
                depth_buffer,
                self._toon_ray_origins,
                self._toon_ray_directions,
            )
        return depth_buffer, normal_buffer

    def _apply_geometry_toon_shading(self, image: torch.Tensor, outputs: Dict[str, Any]) -> torch.Tensor:
        """Use depth and normals to drive a geometry-aware toon shading pass."""
        depth_buffer, normal_buffer = self._get_geometry_buffers(outputs)
        if depth_buffer is None or normal_buffer is None:
            if not self._toon_shade_missing_geom_warned:
                missing = []
                if depth_buffer is None:
                    missing.append("depth")
                if normal_buffer is None:
                    missing.append("normals")
                LOGGER.warning(
                    "Viewer Toon shading 3D requested but missing %s buffer(s); falling back to 2D toon shading.",
                    " and ".join(missing),
                )
                self._toon_shade_missing_geom_warned = True
            return self._apply_screen_space_toon_shading(image)
        self._toon_shade_missing_geom_warned = False

        # Start from the 2D stylization to preserve colors, then inject geometry cues.
        img = image.clamp(0.0, 1.0)
        base_stylized = self._apply_screen_space_toon_shading(img)
        depth = depth_buffer.to(img.device, img.dtype)
        normals = normal_buffer.to(img.device, img.dtype)
        normals_4d = normals.permute(2, 0, 1).unsqueeze(0)
        normals = self._gaussian_blur(normals_4d, kernel_size=5, sigma=1.0).squeeze(0).permute(1, 2, 0)
        normals = F.normalize(normals, dim=-1, eps=1e-4)

        valid_depth = depth[depth > 0]
        if valid_depth.numel() > 0:
            depth_near = torch.quantile(valid_depth, 0.02)
            depth_far = torch.quantile(valid_depth, 0.98)
        else:
            depth_near = depth.amin()
            depth_far = depth.amax()
        depth_norm = ((depth - depth_near) / (depth_far - depth_near + 1e-6)).clamp(0.0, 1.0)
        depth_4d = depth_norm.unsqueeze(0).unsqueeze(0)
        depth_smooth = self._gaussian_blur(depth_4d, kernel_size=13, sigma=3.0).squeeze(0).squeeze(0)

        light_dirs = [
            F.normalize(img.new_tensor([0.42, 0.45, 0.79]), dim=0),
            F.normalize(img.new_tensor([-0.65, 0.1, 0.7]), dim=0),
        ]
        fill_dir = F.normalize(img.new_tensor([0.0, 0.0, 1.0]), dim=0)
        lighting = torch.stack([torch.clamp((normals * ld).sum(dim=-1), 0.0, 1.0) for ld in light_dirs])
        lighting = 0.7 * lighting[0] + 0.3 * lighting[1]
        lighting = lighting + 0.2 * torch.clamp((normals * fill_dir).sum(dim=-1), 0.0, 1.0)
        thresholds = img.new_tensor([0.28, 0.52, 0.78])
        shade_values = img.new_tensor([0.1, 0.4, 0.68, 0.95])
        bucket_ids = torch.bucketize(lighting, thresholds)
        tonal_factors = shade_values[bucket_ids].unsqueeze(-1)
        tonal_scale = 1.0 + 0.2 * (tonal_factors - 0.5)
        toon_rgb = torch.clamp(base_stylized * tonal_scale, 0.0, 1.0)

        if self._toon_ray_directions is not None:
            view_dirs = F.normalize(-self._toon_ray_directions.to(img.device, img.dtype), dim=-1, eps=1e-6)
            main_dir = light_dirs[0].view(1, 1, 3)
            half_vec = F.normalize(main_dir + view_dirs, dim=-1, eps=1e-6)
            specular = torch.clamp((normals * half_vec).sum(dim=-1), 0.0, 1.0) ** 24
            highlight_color = img.new_tensor([1.05, 0.95, 0.82])
            toon_rgb = toon_rgb + specular.unsqueeze(-1) * highlight_color * 0.35

        fog_color = img.new_tensor([0.99, 0.99, 1.0])
        fog = torch.exp(-depth_smooth * 0.6).unsqueeze(-1)
        toon_rgb = torch.lerp(toon_rgb, torch.lerp(toon_rgb, fog_color.view(1, 1, 3), 0.35), torch.clamp(fog * 0.3, 0.0, 1.0))

        depth_grad = self._sobel_gradients(depth_4d).squeeze(0).squeeze(0)
        normal_energy = (normals**2).sum(dim=-1, keepdim=True)
        normal_grad = self._sobel_gradients(normal_energy.permute(2, 0, 1).unsqueeze(0)).squeeze(0).squeeze(0)
        edges = torch.clamp(0.45 * depth_grad + 0.55 * normal_grad, 0.0, 1.0)
        edges = self._gaussian_blur(edges.unsqueeze(0).unsqueeze(0), kernel_size=5, sigma=1.0).squeeze(0).squeeze(0)
        toon_rgb = torch.lerp(toon_rgb, toon_rgb * (1.0 - 0.35 * edges.unsqueeze(-1)), 0.5)

        img_4d = img.permute(2, 0, 1).unsqueeze(0)
        smooth = self._gaussian_blur(img_4d, kernel_size=11, sigma=2.2).squeeze(0).permute(1, 2, 0)
        detail = (base_stylized - smooth).clamp(-0.15, 0.15)
        toon_rgb = toon_rgb + detail * 0.2

        # Per-channel color correction to stay close to the original stylized palette.
        base_mean = base_stylized.mean(dim=(0, 1))
        toon_mean = toon_rgb.mean(dim=(0, 1)) + 1e-4
        color_gain = torch.clamp(base_mean / toon_mean, 0.9, 1.1)
        toon_rgb = torch.clamp(toon_rgb * color_gain.view(1, 1, 3), 0.0, 1.0)

        # Combine with the base stylized palette to preserve the original look.
        toon_rgb = torch.lerp(base_stylized, toon_rgb, 0.35)
        # Apply a slight gamma curve and saturation boost for contrast.
        toon_rgb = torch.pow(torch.clamp(toon_rgb, 0.0, 1.0), 0.9)
        gray = toon_rgb.mean(dim=-1, keepdim=True)
        toon_rgb = torch.clamp(gray + (toon_rgb - gray) * 1.15, 0.0, 1.0)

        accum = outputs.get("accumulation")
        if isinstance(accum, torch.Tensor):
            accum_map = accum.squeeze(-1) if accum.ndim == 3 else accum
            toon_rgb = toon_rgb * accum_map.unsqueeze(-1) + img * (1.0 - accum_map.unsqueeze(-1)) * 0.2

        toon_rgb = torch.clamp(toon_rgb * 1.12 + 0.03, 0.0, 1.0)

        return toon_rgb.clamp(0.0, 1.0)

    def _compute_edge_mask(
        self,
        depth_buffer: Optional[torch.Tensor],
        normal_buffer: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Computes a normalized edge mask from depth and normals."""
        if depth_buffer is None:
            return None
        depth = depth_buffer.to(device=device, dtype=dtype)
        valid = depth[depth > 0]
        if valid.numel() > 0:
            depth_near = torch.quantile(valid, 0.02)
            depth_far = torch.quantile(valid, 0.98)
        else:
            depth_near = depth.amin()
            depth_far = depth.amax()
        depth_norm = ((depth - depth_near) / (depth_far - depth_near + 1e-6)).clamp(0.0, 1.0)
        depth_4d = depth_norm.unsqueeze(0).unsqueeze(0)
        depth_grad = self._sobel_gradients(depth_4d).squeeze(0).squeeze(0)
        normal_grad = 0.0
        if normal_buffer is not None:
            normals = normal_buffer.to(device=device, dtype=dtype)
            normal_energy = (normals**2).sum(dim=-1, keepdim=True)
            normal_grad = self._sobel_gradients(normal_energy.permute(2, 0, 1).unsqueeze(0)).squeeze(0).squeeze(0)
        edge_mask = torch.clamp(0.6 * depth_grad + 0.4 * normal_grad, 0.0, 1.0)
        return edge_mask / (edge_mask.amax() + 1e-6)

    def _apply_temporal_consistency(self, image: torch.Tensor, mode: str) -> torch.Tensor:
        """Blends with previous 2D stylized frame to reduce flicker."""
        if (
            self._prev_2d_frame is not None
            and self._prev_2d_resolution == (image.shape[0], image.shape[1])
            and self._prev_style_mode == mode
        ):
            image = torch.lerp(self._prev_2d_frame.to(image.device), image, 0.85)
        self._prev_2d_frame = image.detach()
        self._prev_2d_resolution = (image.shape[0], image.shape[1])
        self._prev_style_mode = mode
        return image

    def _apply_posterization_shading(self, image: torch.Tensor) -> torch.Tensor:
        """2D-only posterization."""
        if image.ndim != 3 or image.shape[-1] != 3:
            return image
        img = image.clamp(0.0, 1.0)
        levels = img.new_tensor([6.0, 6.0, 6.0])
        poster = torch.round(img * (levels - 1.0)) / torch.clamp(levels - 1.0, min=1.0)
        poster = torch.clamp((poster - 0.5) * 1.15 + 0.5 + 0.03, 0.0, 1.0)
        poster = torch.pow(poster, 0.95)
        return poster

    def _apply_noise_dots_shading(self, image: torch.Tensor) -> torch.Tensor:
        """Watercolor-like smoothing with soft noise dots."""
        if image.ndim != 3 or image.shape[-1] != 3:
            return image
        img = image.clamp(0.0, 1.0)
        smooth = self._gaussian_blur(img.permute(2, 0, 1).unsqueeze(0), kernel_size=11, sigma=3.0).squeeze(0).permute(1, 2, 0)
        bleed = self._gaussian_blur(img.permute(2, 0, 1).unsqueeze(0), kernel_size=21, sigma=5.0).squeeze(0).permute(1, 2, 0)
        blend = torch.lerp(smooth, bleed, 0.6)
        highlight = torch.clamp(blend + 0.08, 0.0, 1.0)
        pastel = torch.pow(highlight, 0.92)
        texture = torch.randn_like(pastel) * 0.02
        pastel = torch.clamp(pastel + texture, 0.0, 1.0)
        return pastel

    def _apply_pixel_art_shading(self, image: torch.Tensor) -> torch.Tensor:
        """Pixel-art style quantization."""
        if image.ndim != 3 or image.shape[-1] != 3:
            return image
        img = image.clamp(0.0, 1.0)
        img_4d = img.permute(2, 0, 1).unsqueeze(0)
        down_h = max(4, img.shape[0] // 6)
        down_w = max(4, img.shape[1] // 6)
        small = F.interpolate(img_4d, size=(down_h, down_w), mode="bilinear", align_corners=False)
        small_quant = torch.round(small * 7.0) / 7.0
        pixel = F.interpolate(small_quant, size=img.shape[:2], mode="nearest").squeeze(0).permute(1, 2, 0)
        gray = (pixel * pixel.new_tensor([0.299, 0.587, 0.114])).sum(dim=-1, keepdim=True)
        grad = self._sobel_gradients(gray.permute(2, 0, 1).unsqueeze(0)).squeeze(0).squeeze(0)
        edge = torch.clamp(grad / (grad.amax() + 1e-6), 0.0, 1.0)
        pixel = torch.clamp(pixel - edge.unsqueeze(-1) * 0.35, 0.0, 1.0)
        return pixel

    def _apply_american_cartoon_shading(self, image: torch.Tensor) -> torch.Tensor:
        """Flat colors with bold black outlines."""
        base = self._apply_screen_space_toon_shading(image)
        boosted = torch.clamp((base - 0.5) * 1.2 + 0.5, 0.0, 1.0)
        gray = (boosted * boosted.new_tensor([0.299, 0.587, 0.114])).sum(dim=-1, keepdim=True)
        grad = self._sobel_gradients(gray.permute(2, 0, 1).unsqueeze(0)).squeeze(0).squeeze(0)
        edges = torch.clamp(grad / (grad.amax() + 1e-6), 0.0, 1.0)
        edges = F.max_pool2d(edges.unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
        cartoon = torch.clamp(boosted * (1.0 - 0.9 * edges.unsqueeze(-1)) + 0.02, 0.0, 1.0)
        return cartoon

    def _apply_ink_outline_shading(self, image: torch.Tensor, outputs: Dict[str, Any]) -> torch.Tensor:
        """Borderlands-like ink outlines driven by geometry."""
        base = self._apply_geometry_toon_shading(image, outputs)
        depth_buffer, normal_buffer = self._get_geometry_buffers(outputs)
        edge_mask = self._compute_edge_mask(depth_buffer, normal_buffer, base.device, base.dtype)
        if edge_mask is None:
            return base
        outlines = F.max_pool2d(edge_mask.unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
        outlines = torch.pow(outlines, 0.9).unsqueeze(-1)
        flat = torch.clamp(base * 1.05 - 0.02, 0.0, 1.0)
        ink = torch.clamp(flat * (1.0 - 0.9 * outlines) + outlines * 0.02, 0.0, 1.0)
        return ink

    def _apply_anime_bloom_shading(self, image: torch.Tensor, outputs: Dict[str, Any]) -> torch.Tensor:
        """Anime bloom and rim highlights using depth and normals."""
        base = self._apply_geometry_toon_shading(image, outputs)
        depth_buffer, normal_buffer = self._get_geometry_buffers(outputs)
        if depth_buffer is None or normal_buffer is None:
            return base
        depth = depth_buffer.to(base.device, base.dtype)
        valid = depth[depth > 0]
        if valid.numel() > 0:
            depth_near = torch.quantile(valid, 0.05)
            depth_far = torch.quantile(valid, 0.95)
        else:
            depth_near = depth.amin()
            depth_far = depth.amax()
        depth_norm = ((depth - depth_near) / (depth_far - depth_near + 1e-6)).clamp(0.0, 1.0)
        glow = torch.exp(-depth_norm * 2.0).unsqueeze(-1)
        glow_color = base.new_tensor([1.0, 0.9, 0.8]).view(1, 1, 3)
        normals = F.normalize(normal_buffer.to(base.device, base.dtype), dim=-1, eps=1e-6)
        light_dir = base.new_tensor([0.2, 0.4, 0.88])
        light_dir = F.normalize(light_dir, dim=0)
        spec = torch.clamp((normals * light_dir).sum(dim=-1, keepdim=True), 0.0, 1.0) ** 16
        rim = torch.clamp(1.0 - normals[..., 2:3], 0.0, 1.0) ** 2.0
        bloom = torch.clamp(base + glow * glow_color * 0.35 + spec * 0.45 + rim * 0.2, 0.0, 1.0)
        return torch.lerp(base, bloom, 0.7)

    def _apply_screen_space_toon_shading(self, image: torch.Tensor) -> torch.Tensor:
        """Stylize the RGB image with a layered, anime-inspired shading pipeline."""
        if image.ndim != 3 or image.shape[-1] != 3:
            return image

        # Clamp to valid range and build a softly denoised base to anchor the shading.
        img = image.clamp(0.0, 1.0)
        img_4d = img.permute(2, 0, 1).unsqueeze(0)
        base = self._gaussian_blur(img_4d, kernel_size=7, sigma=1.1).squeeze(0).permute(1, 2, 0)
        macro = self._gaussian_blur(img_4d, kernel_size=17, sigma=3.0).squeeze(0).permute(1, 2, 0)
        detail = (img - macro).clamp(-0.25, 0.25)

        # Adaptive luminance buckets to capture soft shadow bands similar to cel paint.
        luminance = (base * img.new_tensor([0.299, 0.587, 0.114])).sum(dim=-1, keepdim=True)
        percentiles = torch.tensor([0.25, 0.5, 0.75], device=image.device, dtype=image.dtype)
        thresholds = torch.quantile(luminance.view(-1), percentiles)
        t0, t1, t2 = thresholds
        shade_levels = torch.tensor([0.08, 0.32, 0.58, 0.92], device=image.device, dtype=image.dtype)
        shade = torch.where(
            luminance < t0,
            shade_levels[0],
            torch.where(
                luminance < t1,
                shade_levels[1],
                torch.where(luminance < t2, shade_levels[2], shade_levels[3]),
            ),
        )
        tonal_mix = torch.sigmoid((luminance - luminance.mean()) * 8.0)
        stylized_lum = shade * (1.0 - 0.25 * tonal_mix) + luminance * 0.25
        lighting_ratio = stylized_lum / (luminance + 1e-6)
        toon_rgb = base * lighting_ratio

        # Push chroma for mid/high lights and keep shadows slightly desaturated.
        saturation_mask = torch.clamp((stylized_lum - shade_levels[0]) / (shade_levels[-1] - shade_levels[0] + 1e-6), 0.0, 1.0)
        mean_color = toon_rgb.mean(dim=-1, keepdim=True)
        toon_rgb = torch.lerp(mean_color, toon_rgb, 0.55 + 0.35 * saturation_mask)

        # Brighter regions share a subtle rim-light derived from multi-scale glow masks.
        bright_mask = torch.clamp((luminance - t2) / (1.0 - t2 + 1e-6), 0.0, 1.0)
        bright_4d = bright_mask.permute(2, 0, 1).unsqueeze(0)
        glow = self._gaussian_blur(bright_4d, kernel_size=15, sigma=4.0).squeeze(0).permute(1, 2, 0)
        glow = torch.pow(glow, 1.25)
        highlight_color = (img * bright_mask).sum(dim=(0, 1)) / (bright_mask.sum() + 1e-6)
        toon_rgb = toon_rgb + glow * highlight_color.view(1, 1, 3) * 0.45

        # Cross-scale edge detector for inked contours and gradient-driven accent shadows.
        gray = (img * img.new_tensor([0.299, 0.587, 0.114])).sum(dim=-1, keepdim=True)
        gray_4d = gray.permute(2, 0, 1).unsqueeze(0)
        gray_small = self._gaussian_blur(gray_4d, kernel_size=5, sigma=0.9)
        gray_large = self._gaussian_blur(gray_4d, kernel_size=11, sigma=2.2)
        grad_small = self._sobel_gradients(gray_small)
        grad_large = self._sobel_gradients(gray_large)
        edge_strength = 0.65 * grad_small + 0.35 * grad_large
        edge_strength = edge_strength.squeeze(0).squeeze(0)
        edge_strength = edge_strength / (edge_strength.amax() + 1e-6)
        line_mask = torch.pow(torch.clamp(edge_strength, 0.0, 1.0), 1.2)
        ink = 1.0 - line_mask.unsqueeze(-1) * 0.85
        toon_rgb = toon_rgb * ink

        # Blend back a touch of original micro-detail to avoid overly flat regions.
        toon_rgb = toon_rgb + detail * 0.28

        return toon_rgb.clamp(0.0, 1.0)

    def action(self, action: RenderAction):
        """Takes an action and updates the state machine

        Args:
            action: the action to take
        """
        if self.next_action is None:
            self.next_action = action
        elif action.action == "step" and (self.state == "low_move" or self.next_action.action in ("move", "rerender")):
            # ignore steps if:
            #  1. we are in low_moving state
            #  2. the current next_action is move, static, or rerender
            return
        elif self.next_action.action == "rerender":
            # never overwrite rerenders
            pass
        elif action.action == "static" and self.next_action.action == "move":
            # don't overwrite a move action with a static: static is always self-fired
            return
        else:
            #  monimal use case, just set the next action
            self.next_action = action

        # handle interrupt logic
        if self.state == "high" and self.next_action.action in ("move", "rerender"):
            self.interrupt_render_flag = True
        self.render_trigger.set()

    def _render_img(self, camera_state: CameraState):
        """Takes the current camera, generates rays, and renders the image

        Args:
            camera_state: the current camera state
        """
        # initialize the camera ray bundle
        if self.viewer.control_panel.crop_viewport:
            obb = self.viewer.control_panel.crop_obb
        else:
            obb = None

        image_height, image_width = self._calculate_image_res(camera_state.aspect)

        # These 2 lines make the control panel's time option independent from the render panel's.
        # When outside of render preview, it will use the control panel's time.
        if not self.viewer.render_tab_state.preview_render and self.viewer.include_time:
            camera_state.time = self.viewer.control_panel.time
        camera = get_camera(camera_state, image_height, image_width)
        camera = camera.to(self.viewer.get_model().device)
        assert isinstance(camera, Cameras)
        assert camera is not None, "render called before viewer connected"

        ray_bundle_for_toon = None
        if self.viewer.control_panel.toon_shading_3d and not isinstance(self.viewer.get_model(), SplatfactoModel):
            ray_bundle_for_toon = camera.generate_rays(camera_indices=0, keep_shape=True, obb_box=obb)
            ray_bundle_for_toon = ray_bundle_for_toon.to(self.viewer.get_model().device)
            self._toon_ray_origins = ray_bundle_for_toon.origins.detach()
            self._toon_ray_directions = ray_bundle_for_toon.directions.detach()
        else:
            self._toon_ray_origins = None
            self._toon_ray_directions = None

        with TimeWriter(None, None, write=False) as vis_t:
            with self.viewer.train_lock if self.viewer.train_lock is not None else contextlib.nullcontext():
                if isinstance(self.viewer.get_model(), SplatfactoModel):
                    color = self.viewer.control_panel.background_color
                    background_color = torch.tensor(
                        [color[0] / 255.0, color[1] / 255.0, color[2] / 255.0],
                        device=self.viewer.get_model().device,
                    )
                    self.viewer.get_model().set_background(background_color)  # type: ignore[reportCallIssue]
                was_training = self.viewer.get_model().training
                self.viewer.get_model().eval()
                try:
                    if self.viewer.control_panel.crop_viewport:
                        color = self.viewer.control_panel.background_color
                        if color is None:
                            background_color = torch.tensor([0.0, 0.0, 0.0], device=self.viewer.pipeline.model.device)
                        else:
                            background_color = torch.tensor(
                                [color[0] / 255.0, color[1] / 255.0, color[2] / 255.0],
                                device=self.viewer.get_model().device,
                            )
                        with background_color_override_context(
                            background_color
                        ), torch.no_grad(), viewer_utils.SetTrace(self.check_interrupt):
                            if ray_bundle_for_toon is not None:
                                outputs = self.viewer.get_model().get_outputs_for_camera_ray_bundle(ray_bundle_for_toon)
                            else:
                                outputs = self.viewer.get_model().get_outputs_for_camera(camera, obb_box=obb)
                    else:
                        with torch.no_grad(), viewer_utils.SetTrace(self.check_interrupt):
                            if ray_bundle_for_toon is not None:
                                outputs = self.viewer.get_model().get_outputs_for_camera_ray_bundle(ray_bundle_for_toon)
                            else:
                                outputs = self.viewer.get_model().get_outputs_for_camera(camera, obb_box=obb)
                except viewer_utils.IOChangeException:
                    raise
                finally:
                    if was_training:
                        self.viewer.get_model().train()
            num_rays = (camera.height * camera.width).item()
            if self.viewer.control_panel.layer_depth:
                if isinstance(self.viewer.get_model(), SplatfactoModel):
                    # Gaussians render much faster than we can send depth images, so we do some downsampling.
                    assert len(outputs["depth"].shape) == 3
                    assert outputs["depth"].shape[-1] == 1

                    desired_depth_pixels = {"low_move": 128, "low_static": 128, "high": 512}[self.state] ** 2
                    current_depth_pixels = outputs["depth"].shape[0] * outputs["depth"].shape[1]

                    # from the panel of ns-viewer, it is possible for user to enter zero resolution
                    scale = min(desired_depth_pixels / max(1, current_depth_pixels), 1.0)

                    outputs["gl_z_buf_depth"] = F.interpolate(
                        outputs["depth"].squeeze(dim=-1)[None, None, ...],
                        size=(int(outputs["depth"].shape[0] * scale), int(outputs["depth"].shape[1] * scale)),
                        mode="bilinear",
                    )[0, 0, :, :, None]
                else:
                    # Convert to z_depth if depth compositing is enabled.
                    R = camera.camera_to_worlds[0, 0:3, 0:3].T
                    camera_ray_bundle = camera.generate_rays(camera_indices=0, obb_box=obb)
                    pts = camera_ray_bundle.directions * outputs["depth"]
                    pts = (R @ (pts.view(-1, 3).T)).T.view(*camera_ray_bundle.directions.shape)
                    outputs["gl_z_buf_depth"] = -pts[..., 2:3]  # negative z axis is the coordinate convention
        render_time = vis_t.duration
        if writer.is_initialized() and render_time != 0:
            writer.put_time(
                name=EventName.VIS_RAYS_PER_SEC,
                duration=num_rays / render_time,
                step=self.viewer.step,
                avg_over_steps=True,
            )
        return outputs

    def run(self):
        """Main loop for the render thread"""
        while self.running:
            if not self.viewer.ready:
                time.sleep(0.1)
                continue
            if not self.render_trigger.wait(0.2):
                # if we haven't received a trigger in a while, send a static action
                self.action(RenderAction(action="static", camera_state=self.viewer.get_camera_state(self.client)))
            action = self.next_action
            self.render_trigger.clear()
            if action is None:
                continue
            self.next_action = None
            if self.state == "high" and action.action == "static":
                # if we are in high res and we get a static action, we don't need to do anything
                continue
            self.state = self.transitions[self.state][action.action]
            try:
                outputs = self._render_img(action.camera_state)
            except viewer_utils.IOChangeException:
                # if we got interrupted, don't send the output to the viewer
                continue
            self._send_output_to_viewer(outputs, static_render=(action.action in ["static", "step"]))

    def check_interrupt(self, frame, event, arg):
        """Raises interrupt when flag has been set and not already on lowest resolution.
        Used in conjunction with SetTrace.
        """
        if event == "line":
            if self.interrupt_render_flag:
                self.interrupt_render_flag = False
                raise viewer_utils.IOChangeException
        return self.check_interrupt

    def _send_output_to_viewer(self, outputs: Dict[str, Any], static_render: bool = True):
        """Chooses the correct output and sends it to the viewer

        Args:
            outputs: the dictionary of outputs to choose from, from the model
        """
        output_keys = set(outputs.keys())
        if self.output_keys != output_keys:
            self.output_keys = output_keys
            self.viewer.control_panel.update_output_options(list(outputs.keys()))

        output_render = self.viewer.control_panel.output_render
        self.viewer.update_colormap_options(
            dimensions=outputs[output_render].shape[-1], dtype=outputs[output_render].dtype
        )
        selected_output = colormaps.apply_colormap(
            image=outputs[self.viewer.control_panel.output_render],
            colormap_options=self.viewer.control_panel.colormap_options,
        )

        if self.viewer.control_panel.split:
            split_output_render = self.viewer.control_panel.split_output_render
            self.viewer.update_split_colormap_options(
                dimensions=outputs[split_output_render].shape[-1], dtype=outputs[split_output_render].dtype
            )
            split_output = colormaps.apply_colormap(
                image=outputs[self.viewer.control_panel.split_output_render],
                colormap_options=self.viewer.control_panel.split_colormap_options,
            )
            split_index = min(
                int(self.viewer.control_panel.split_percentage * selected_output.shape[1]),
                selected_output.shape[1] - 1,
            )
            selected_output = torch.cat([selected_output[:, :split_index], split_output[:, split_index:]], dim=1)
            selected_output[:, split_index] = torch.tensor([0.133, 0.157, 0.192], device=selected_output.device)

        if getattr(self.viewer.control_panel, "stylization_mode", "off") != "off":
            selected_output = self._apply_toon_shading(selected_output, outputs)

        selected_output = (selected_output * 255).type(torch.uint8)
        depth = (
            outputs["gl_z_buf_depth"].cpu().numpy() * self.viser_scale_ratio if "gl_z_buf_depth" in outputs else None
        )

        # Convert to numpy.
        selected_output = selected_output.cpu().numpy()
        assert selected_output.shape[-1] == 3

        # Pad image if the aspect ratio (W/H) doesn't match the client!
        current_h, current_w = selected_output.shape[:2]
        desired_aspect = self.client.camera.aspect
        pad_width = int(max(0, (desired_aspect * current_h - current_w) // 2))
        pad_height = int(max(0, (current_w / desired_aspect - current_h) // 2))
        if pad_width > 5 or pad_height > 5:
            selected_output = np.pad(
                selected_output,
                ((pad_height, pad_height), (pad_width, pad_width), (0, 0)),
                mode="constant",
                constant_values=0,
            )

        jpg_quality = (
            self.viewer.config.jpeg_quality
            if static_render
            else 75
            if self.viewer.render_tab_state.preview_render
            else 40
        )
        self.client.scene.set_background_image(
            selected_output,
            format=self.viewer.config.image_format,
            jpeg_quality=jpg_quality,
            depth=depth,
        )
        res = f"{selected_output.shape[1]}x{selected_output.shape[0]}px"
        self.viewer.stats_markdown.content = self.viewer.make_stats_markdown(None, res)

    def _calculate_image_res(self, aspect_ratio: float) -> Tuple[int, int]:
        """Calculate the maximum image height that can be rendered in the time budget

        Args:
            apect_ratio: the aspect ratio of the current view
        Returns:
            image_height: the maximum image height that can be rendered in the time budget
            image_width: the maximum image width that can be rendered in the time budget
        """
        max_res = self.viewer.control_panel.max_res
        if self.state == "high":
            # high res is always static
            image_height = max_res
            image_width = int(image_height * aspect_ratio)
            if image_width > max_res:
                image_width = max_res
                image_height = int(image_width / aspect_ratio)
        elif self.state in ("low_move", "low_static"):
            if writer.is_initialized() and EventName.VIS_RAYS_PER_SEC.value in GLOBAL_BUFFER["events"]:
                vis_rays_per_sec = GLOBAL_BUFFER["events"][EventName.VIS_RAYS_PER_SEC.value]["avg"]
            else:
                vis_rays_per_sec = 100000
            target_fps = self.target_fps
            num_vis_rays = vis_rays_per_sec / target_fps
            image_height = (num_vis_rays / aspect_ratio) ** 0.5
            image_height = int(round(image_height, -1))
            image_height = max(min(max_res, image_height), 30)
            image_width = int(image_height * aspect_ratio)
            if image_width > max_res:
                image_width = max_res
                image_height = int(image_width / aspect_ratio)
        else:
            raise ValueError(f"Invalid state: {self.state}")

        return image_height, image_width
