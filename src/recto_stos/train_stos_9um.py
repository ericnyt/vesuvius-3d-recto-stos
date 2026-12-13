# SPDX-License-Identifier: MIT
"""Active-FiLM 9 um stos model, CDF intensity matching, scale ablation, and curriculum trainer."""

from __future__ import annotations

import os
import sys

if os.environ.get("MPLBACKEND", "").startswith("module://matplotlib_inline"):
    os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLBACKEND", "Agg")
for _mod_name in tuple(sys.modules):
    if _mod_name == "matplotlib_inline" or _mod_name.startswith("matplotlib_inline."):
        sys.modules.pop(_mod_name, None)

import argparse
import copy
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STAGES = 6
KINDS = ("residual", "plain")
BLOCKS = {"residual": (1, 3, 4, 6, 6, 6), "plain": (2, 2, 2, 2, 2, 2)}
JOIN_CONVOLUTIONS = {"residual": 1, "plain": 2}
STEMS = ("unet", "strided")
NORMS = ("spacing", "plain")
STANDARDIZATIONS = ("none", "view")
FIELD_STRIDES = (1, 2, 4)
INK_HEADS = ("prototypes", "linear")
DEEPEST_STRIDE = 2 ** (STAGES - 1)
BLOCK = DEEPEST_STRIDE // 2
FILM_HIDDEN = 16
SLOPE = 0.01
SPREAD_EPSILON = 1e-6
ATTENTION_HEADS = 4
MLP_RATIO = 4
TEMPERATURE = 0.1
INK_WIDTH = 64
INK_PROTOTYPES = 8

BASE_STOS_PITCH_UM = 2.40
CATEGORIES = ("ink", "no_ink", "verso", "verso_fibre", "air")
CATEGORY_SHARES = np.array([0.50, 0.30, 0.10, 0.05, 0.05], dtype=np.float64)
CATEGORY_INDEX = {name: idx for idx, name in enumerate(CATEGORIES)}
OFF_RECTO_CATEGORY_INDICES = frozenset(
    {CATEGORY_INDEX["verso"], CATEGORY_INDEX["verso_fibre"], CATEGORY_INDEX["air"]}
)


class KillSwitchTriggered(RuntimeError):
    """Raised when held-out 9 um validation AUC falls below the step gate."""


@dataclass(frozen=True)
class StosConfig:
    net: str = "residual"
    widths: tuple[int, ...] = (16, 32, 64, 128, 160, 160)
    blocks: tuple[int, ...] | None = None
    stem: str = "strided"
    norm: str = "spacing"
    field_width: int = 48
    field_stride: int = 4
    attention: int = 0
    standardization: str = "none"
    ink_head: str = "linear"
    view_side: int = 128

    def resolved_blocks(self) -> tuple[int, ...]:
        if self.blocks is not None:
            return tuple(int(v) for v in self.blocks)
        return BLOCKS[self.net]

    def validate(self) -> None:
        if self.net not in KINDS:
            raise ValueError(f"net {self.net!r}: expected one of {KINDS}")
        if self.stem not in STEMS:
            raise ValueError(f"stem {self.stem!r}: expected one of {STEMS}")
        if self.norm not in NORMS:
            raise ValueError(f"norm {self.norm!r}: expected one of {NORMS}")
        if self.standardization not in STANDARDIZATIONS:
            raise ValueError(f"standardization {self.standardization!r}: expected one of {STANDARDIZATIONS}")
        if self.field_stride not in FIELD_STRIDES:
            raise ValueError(f"field_stride {self.field_stride}: expected one of {FIELD_STRIDES}")
        if self.stem == "strided" and self.field_stride != 4:
            raise ValueError("strided stem requires field_stride == 4")
        if self.ink_head not in INK_HEADS:
            raise ValueError(f"ink_head {self.ink_head!r}: expected one of {INK_HEADS}")
        blocks = self.resolved_blocks()
        if len(self.widths) != STAGES or any(int(v) < 1 for v in self.widths):
            raise ValueError(f"widths {self.widths}: expected {STAGES} positive integers")
        if len(blocks) != STAGES or any(int(v) < 1 for v in blocks):
            raise ValueError(f"blocks {blocks}: expected {STAGES} positive integers")
        if self.field_width < 1:
            raise ValueError(f"field_width {self.field_width}: expected positive integer")
        if self.attention < 0:
            raise ValueError(f"attention {self.attention}: expected non-negative integer")
        if self.view_side <= 0 or self.view_side % DEEPEST_STRIDE != 0:
            raise ValueError(f"view_side {self.view_side}: expected positive multiple of {DEEPEST_STRIDE}")


stos_config = StosConfig


def compute_spacing_factor(
    voxel_pitch_um: float | torch.Tensor,
    *,
    upsample_factor: float = 1.0,
    base_pitch_um: float = BASE_STOS_PITCH_UM,
) -> float | torch.Tensor:
    if not math.isfinite(upsample_factor) or upsample_factor <= 0.0:
        raise ValueError(f"upsample_factor {upsample_factor}: expected positive finite float")
    if not math.isfinite(base_pitch_um) or base_pitch_um <= 0.0:
        raise ValueError(f"base_pitch_um {base_pitch_um}: expected positive finite float")
    denom = float(upsample_factor) * float(base_pitch_um)
    if isinstance(voxel_pitch_um, torch.Tensor):
        if voxel_pitch_um.numel() == 0 or not torch.isfinite(voxel_pitch_um).all() or (voxel_pitch_um <= 0).any():
            raise ValueError("voxel_pitch_um tensor must be non-empty, finite, and strictly positive")
        return voxel_pitch_um.to(torch.float64) / denom
    pitch = float(voxel_pitch_um)
    if not math.isfinite(pitch) or pitch <= 0.0:
        raise ValueError(f"voxel_pitch_um {voxel_pitch_um}: expected positive finite float")
    return pitch / denom


def shown_ct(ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, standardization: str) -> torch.Tensor:
    if standardization == "none":
        return torch.where(valid_VDHW, ct_VDHW, 0)
    orig_dtype = ct_VDHW.dtype
    ct_f32 = ct_VDHW if orig_dtype in (torch.float32, torch.float64) else ct_VDHW.float()
    seen_VDHW = valid_VDHW.to(ct_f32.dtype)
    count_V111 = seen_VDHW.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1)
    mean_V111 = (ct_f32 * seen_VDHW).sum(dim=(1, 2, 3), keepdim=True) / count_V111
    variance_V111 = ((ct_f32 - mean_V111).square() * seen_VDHW).sum(dim=(1, 2, 3), keepdim=True) / count_V111
    normed = (ct_f32 - mean_V111) / (variance_V111 + SPREAD_EPSILON).sqrt()
    return torch.where(valid_VDHW, normed.to(orig_dtype), 0)


class Norm(nn.Module):
    def __init__(self, channels: int, norm: str, gain: float) -> None:
        super().__init__()
        self.norm = norm
        self.channels = int(channels)
        self.initial_gain = float(gain)
        if norm == "plain":
            self.gain_C = nn.Parameter(torch.full((channels,), gain))
            self.offset_C = nn.Parameter(torch.zeros(channels))
        else:
            self.film = nn.Sequential(
                nn.Linear(1, FILM_HIDDEN),
                nn.GELU(),
                nn.Linear(FILM_HIDDEN, 2 * channels),
            )
            nn.init.normal_(self.film[0].weight, std=0.25)
            nn.init.zeros_(self.film[0].bias)
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)
            with torch.no_grad():
                self.film[2].bias[:channels] = gain - 1.0

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        orig_dtype = x_VCDHW.dtype
        x_acc = x_VCDHW if orig_dtype in (torch.float32, torch.float64) else x_VCDHW.float()
        mean_VC111 = x_acc.mean(dim=(2, 3, 4), keepdim=True)
        variance_VC111 = (x_acc - mean_VC111).square().mean(dim=(2, 3, 4), keepdim=True)
        normalized_VCDHW = ((x_acc - mean_VC111) / torch.sqrt(variance_VC111 + 1e-5)).to(orig_dtype)
        if self.norm == "plain":
            gain_c = self.gain_C.to(orig_dtype)[:, None, None, None]
            off_c = self.offset_C.to(orig_dtype)[:, None, None, None]
            return gain_c * normalized_VCDHW + off_c
        log_sp_V1 = torch.log2(spacing_V.reshape(-1, 1)).to(self.film[0].weight.dtype)
        gain_VC, offset_VC = self.film(log_sp_V1).to(orig_dtype).chunk(2, dim=1)
        return (1 + gain_VC[:, :, None, None, None]) * normalized_VCDHW + offset_VC[:, :, None, None, None]


class Convolution(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int,
        norm: str,
        bias: bool = True,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2, bias=bias)
        nn.init.kaiming_normal_(self.conv.weight, a=SLOPE)
        if bias:
            nn.init.zeros_(self.conv.bias)
        self.norm = Norm(out_channels, norm, gain)

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x_VCDHW), spacing_V)


def activated(x_VCDHW: torch.Tensor) -> torch.Tensor:
    return F.leaky_relu(x_VCDHW, SLOPE)


class PlainBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, norm: str) -> None:
        super().__init__()
        self.convolution = Convolution(in_channels, out_channels, 3, stride, norm)

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        return activated(self.convolution(x_VCDHW, spacing_V))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, norm: str) -> None:
        super().__init__()
        self.stride = stride
        self.first = Convolution(in_channels, out_channels, 3, stride, norm)
        self.second = Convolution(out_channels, out_channels, 3, 1, norm, gain=0.0)
        self.projection = None
        if in_channels != out_channels:
            self.projection = Convolution(in_channels, out_channels, 1, 1, norm, bias=False)

    def forward(self, x_VCDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
        skip_VCDHW = x_VCDHW if self.stride == 1 else F.avg_pool3d(x_VCDHW, self.stride)
        if self.projection is not None:
            skip_VCDHW = self.projection(skip_VCDHW, spacing_V)
        first_VCDHW = activated(self.first(x_VCDHW, spacing_V))
        branch_VCDHW = self.second(first_VCDHW, spacing_V)
        return activated(branch_VCDHW + skip_VCDHW)


class Encoder(nn.Module):
    def __init__(
        self,
        kind: str,
        widths: tuple[int, ...],
        blocks: tuple[int, ...],
        stem: str,
        norm: str,
        standardization: str,
    ) -> None:
        super().__init__()
        self.standardization = standardization
        block_cls = ResidualBlock if kind == "residual" else PlainBlock
        if stem == "strided":
            strides, first = [2, 2], 2
        else:
            strides, first = ([1] if kind == "residual" else []), 0
        channels = 2
        stem_layers = []
        for index, stride in enumerate(strides):
            stem_layers.append(PlainBlock(channels, widths[index], stride, norm))
            channels = widths[index]
        self.stem = nn.ModuleList(stem_layers)
        stages = []
        for stage in range(first, STAGES):
            stage_layers = [block_cls(channels, widths[stage], 1 if stage == first else 2, norm)]
            stage_layers.extend(block_cls(widths[stage], widths[stage], 1, norm) for _ in range(blocks[stage] - 1))
            stages.append(nn.ModuleList(stage_layers))
            channels = widths[stage]
        self.stages = nn.ModuleList(stages)

    def forward(
        self, ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, spacing_V: torch.Tensor
    ) -> list[torch.Tensor]:
        shown_VDHW = shown_ct(ct_VDHW, valid_VDHW, self.standardization)
        x_VCDHW = torch.stack([shown_VDHW, valid_VDHW.to(ct_VDHW.dtype)], dim=1)
        for layer in self.stem:
            x_VCDHW = layer(x_VCDHW, spacing_V)
        maps = []
        for stage in self.stages:
            for layer in stage:
                x_VCDHW = layer(x_VCDHW, spacing_V)
            maps.append(x_VCDHW)
        return maps


class Join(nn.Module):
    def __init__(self, deep: int, shallow: int, convolutions: int, norm: str) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(deep, shallow, 2, stride=2)
        nn.init.kaiming_normal_(self.up.weight, a=SLOPE)
        nn.init.zeros_(self.up.bias)
        self.blocks = nn.ModuleList(
            [PlainBlock(2 * shallow if index == 0 else shallow, shallow, 1, norm) for index in range(convolutions)]
        )

    def forward(
        self, deep_VCDHW: torch.Tensor, skip_VCDHW: torch.Tensor, spacing_V: torch.Tensor
    ) -> torch.Tensor:
        x_VCDHW = torch.cat([self.up(deep_VCDHW), skip_VCDHW], dim=1)
        for block in self.blocks:
            x_VCDHW = block(x_VCDHW, spacing_V)
        return x_VCDHW


def cell_encoding(sides: tuple[int, ...], width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    freq_count = width // 6
    frequency_F = 10_000.0 ** (-torch.arange(freq_count, device=device, dtype=torch.float64) / freq_count)
    axes = torch.meshgrid(*[torch.arange(n, device=device, dtype=torch.float64) for n in sides], indexing="ij")
    angle_N3F = torch.stack([axis.flatten() for axis in axes], dim=1)[:, :, None] * frequency_F
    encoding_NC = torch.cat([angle_N3F.sin().flatten(1), angle_N3F.cos().flatten(1)], dim=1)
    return F.pad(encoding_NC, (0, width - 6 * freq_count)).to(dtype)


class AttentionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        if width % ATTENTION_HEADS != 0:
            raise ValueError(f"deepest width {width}: expected multiple of {ATTENTION_HEADS}")
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.mixed = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, MLP_RATIO * width), nn.GELU(), nn.Linear(MLP_RATIO * width, width))
        for last in (self.mixed, self.mlp[2]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x_VNC: torch.Tensor, encoding_NC: torch.Tensor) -> torch.Tensor:
        V, N, C = x_VNC.shape
        read_VNC = self.attention_norm(x_VNC) + encoding_NC
        query_VHNK, key_VHNK, value_VHNK = (
            self.query_key_value(read_VNC)
            .view(V, N, 3, ATTENTION_HEADS, C // ATTENTION_HEADS)
            .permute(2, 0, 3, 1, 4)
        )
        attended_VHNK = F.scaled_dot_product_attention(query_VHNK, key_VHNK, value_VHNK)
        x_VNC = x_VNC + self.mixed(attended_VHNK.transpose(1, 2).reshape(V, N, C))
        return x_VNC + self.mlp(self.mlp_norm(x_VNC))


class Decoder(nn.Module):
    def __init__(
        self, kind: str, widths: tuple[int, ...], norm: str, field_width: int, field_stride: int
    ) -> None:
        super().__init__()
        self.field_stride = field_stride
        joins = 1 + int(math.log2(BLOCK // field_stride))
        self.joins = nn.ModuleList(
            [
                Join(widths[STAGES - 1 - index], widths[STAGES - 2 - index], JOIN_CONVOLUTIONS[kind], norm)
                for index in range(joins)
            ]
        )
        self.field = nn.Conv3d(widths[STAGES - 1 - joins], field_width, 1)
        nn.init.kaiming_normal_(self.field.weight, a=SLOPE)
        nn.init.zeros_(self.field.bias)

    def forward(self, maps: list[torch.Tensor], spacing_V: torch.Tensor) -> torch.Tensor:
        x_VCDHW = self.joins[0](maps[-1], maps[-2], spacing_V)
        for join, skip_VCDHW in zip(self.joins[1:], maps[-3 : -2 - len(self.joins) : -1]):
            x_VCDHW = join(x_VCDHW, skip_VCDHW, spacing_V)
        return self.field(x_VCDHW)


class InkVectors(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.map = nn.Linear(field_width, INK_WIDTH, bias=False)
        self.prototype_SLK = nn.Parameter(torch.randn(2, INK_PROTOTYPES, INK_WIDTH) / math.sqrt(INK_WIDTH))

    def forward(self, features_QC: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.map(features_QC), dim=1)


class LinearInk(nn.Module):
    def __init__(self, field_width: int) -> None:
        super().__init__()
        self.linear = nn.Linear(field_width, 1)

    def forward(self, features_QC: torch.Tensor) -> torch.Tensor:
        return self.linear(features_QC)[:, 0]


class StosNet(nn.Module):
    """Residual 3D U-Net with active spacing_V FiLM conditioning compatible with scrollprize/stos."""

    def __init__(self, config: StosConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.field_stride = config.field_stride
        self.ink_head = config.ink_head
        blocks = config.resolved_blocks()
        self.encoder = Encoder(config.net, config.widths, blocks, config.stem, config.norm, config.standardization)
        self.attention = nn.ModuleList([AttentionBlock(config.widths[-1]) for _ in range(config.attention)])
        self.decoder = Decoder(config.net, config.widths, config.norm, config.field_width, config.field_stride)
        self.ink: nn.Module = (
            LinearInk(config.field_width) if config.ink_head == "linear" else InkVectors(config.field_width)
        )

    def _resolve_spacing_tensor(
        self,
        V: int,
        device: torch.device,
        spacing_V: torch.Tensor | float | None,
    ) -> torch.Tensor:
        if spacing_V is None:
            return torch.ones(V, dtype=torch.float64, device=device)
        if isinstance(spacing_V, (int, float)):
            val = float(spacing_V)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"spacing_V {spacing_V}: expected positive finite scalar")
            return torch.full((V,), val, dtype=torch.float64, device=device)
        sp = spacing_V.to(device=device, dtype=torch.float64).reshape(-1)
        if sp.numel() == 1 and V > 1:
            sp = sp.expand(V)
        if sp.shape != (V,):
            raise ValueError(f"spacing_V shape {tuple(spacing_V.shape)}: expected ({V},) or scalar")
        if not torch.isfinite(sp).all() or (sp <= 0.0).any():
            raise ValueError("spacing_V values must be finite and strictly positive")
        return sp

    def forward(
        self,
        ct_VDHW: torch.Tensor,
        valid_VDHW: torch.Tensor,
        spacing_V: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        V, *sides = ct_VDHW.shape
        if ct_VDHW.ndim != 4 or not ct_VDHW.is_floating_point() or any(n <= 0 or n % DEEPEST_STRIDE != 0 for n in sides):
            raise ValueError(
                f"ct shape {tuple(ct_VDHW.shape)}: expected floating V x D x H x W multiples of {DEEPEST_STRIDE}"
            )
        if valid_VDHW.dtype != torch.bool or valid_VDHW.shape != ct_VDHW.shape:
            raise ValueError(f"valid {valid_VDHW.dtype} {tuple(valid_VDHW.shape)}: expected bool matching CT")
        sp_V = self._resolve_spacing_tensor(V, ct_VDHW.device, spacing_V)
        maps = self.encoder(ct_VDHW, valid_VDHW, sp_V)
        if len(self.attention) > 0:
            deep_VCDHW = maps[-1]
            _, C, *deep_sides = deep_VCDHW.shape
            x_VNC = deep_VCDHW.flatten(2).transpose(1, 2)
            encoding_NC = cell_encoding(tuple(deep_sides), C, deep_VCDHW.device, x_VNC.dtype)
            for block in self.attention:
                x_VNC = block(x_VNC, encoding_NC)
            maps[-1] = x_VNC.transpose(1, 2).reshape(V, C, *deep_sides)
        return self.decoder(maps, sp_V)


stos = StosNet


def activate_dormant_film_heads(
    model: nn.Module,
    *,
    init_std: float = 0.02,
    seed: int = 1337,
) -> int:
    """Wake cold-initialized FiLM heads while keeping spacing_V == 1.0 bit-identical.

    At spacing_V == 1.0, log2(1.0) == 0.0. Whenever film[0].bias is identically zero,
    GELU(film[0](0.0)) == 0.0 regardless of film[2].weight, so initializing an all-zero
    film[2].weight leaves output at spacing_V == 1.0 unchanged to the last bit while
    enabling non-zero modulation and step-0 gradients at spacing_V != 1.0.
    """
    if init_std <= 0.0 or not math.isfinite(init_std):
        raise ValueError(f"init_std {init_std}: expected positive finite float")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    woken = 0
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, Norm) and mod.norm == "spacing":
                b0 = mod.film[0].bias
                w2 = mod.film[2].weight
                if float(b0.abs().max().item()) == 0.0 and float(w2.abs().max().item()) == 0.0:
                    noise = torch.randn(w2.shape, generator=gen, dtype=torch.float32) * float(init_std)
                    w2.copy_(noise.to(device=w2.device, dtype=w2.dtype))
                    woken += 1
    return woken


def field_reach(field_CDHW: torch.Tensor, field_stride: int) -> torch.Tensor:
    return field_stride * (torch.tensor(field_CDHW.shape[1:], device=field_CDHW.device, dtype=torch.float32) - 1.0)


def sample_field(field_CDHW: torch.Tensor, voxel_Q3: torch.Tensor, field_stride: int) -> torch.Tensor:
    dtype = torch.promote_types(field_CDHW.dtype, torch.float32)
    reach_3 = field_reach(field_CDHW, field_stride).to(dtype)
    grid_zyx_Q3 = 2.0 * voxel_Q3.to(dtype) / reach_3 - 1.0
    grid_xyz_1Q113 = grid_zyx_Q3.flip(1)[None, :, None, None]
    read_1CQ11 = F.grid_sample(field_CDHW[None].to(dtype), grid_xyz_1Q113, align_corners=True)
    return read_1CQ11[0, :, :, 0, 0].T


def sample_field_batch(field_VCDHW: torch.Tensor, voxel_VQ3: torch.Tensor, field_stride: int) -> torch.Tensor:
    dtype = torch.promote_types(field_VCDHW.dtype, torch.float32)
    reach_3 = field_stride * (
        torch.tensor(field_VCDHW.shape[2:], device=field_VCDHW.device, dtype=dtype) - 1.0
    )
    grid_zyx_VQ3 = 2.0 * voxel_VQ3.to(dtype) / reach_3 - 1.0
    grid_xyz_VQ113 = grid_zyx_VQ3.flip(2)[:, :, None, None]
    read_VCQ11 = F.grid_sample(field_VCDHW.to(dtype), grid_xyz_VQ113, align_corners=True)
    return read_VCQ11[:, :, :, 0, 0].transpose(1, 2)


def ink_logits(ink: nn.Module, features_QC: torch.Tensor) -> torch.Tensor:
    if isinstance(ink, LinearInk):
        return ink(features_QC.to(ink.linear.weight.dtype)).float()
    features_QC = features_QC.to(ink.prototype_SLK.dtype)
    u_QK = ink(features_QC)
    prototype_SLK = F.normalize(ink.prototype_SLK, dim=2)
    logit_QSL = (u_QK @ prototype_SLK.flatten(0, 1).mT / TEMPERATURE).unflatten(1, prototype_SLK.shape[:2])
    logit_QS = logit_QSL.logsumexp(dim=2)
    return (logit_QS[:, 1] - logit_QS[:, 0]).float()


def ink_loss(
    ink: nn.Module,
    features_QC: torch.Tensor,
    target_Q: torch.Tensor,
    weight_Q: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(ink, LinearInk):
        logit_Q = ink(features_QC.to(ink.linear.weight.dtype))
        loss_Q = F.binary_cross_entropy_with_logits(logit_Q, target_Q.to(logit_Q.dtype), reduction="none")
    else:
        u_QK = ink(features_QC.to(ink.prototype_SLK.dtype))
        prototype_SLK = F.normalize(ink.prototype_SLK, dim=2)
        logit_QS = (
            (u_QK @ prototype_SLK.flatten(0, 1).mT / TEMPERATURE)
            .unflatten(1, prototype_SLK.shape[:2])
            .logsumexp(dim=2)
        )
        if target_Q.dtype == torch.bool:
            loss_Q = F.cross_entropy(logit_QS, target_Q.to(torch.int64), reduction="none")
        else:
            log_p_QS = F.log_softmax(logit_QS, dim=1)
            prob_Q = target_Q.to(log_p_QS.dtype)
            loss_Q = -(prob_Q * log_p_QS[:, 1] + (1.0 - prob_Q) * log_p_QS[:, 0])
    if weight_Q is None:
        return loss_Q.mean()
    total = weight_Q.sum().to(loss_Q.dtype).clamp(min=1e-12)
    return (loss_Q * weight_Q.to(loss_Q.dtype)).sum() / total


def compute_scribble_query_weights(
    category_Q: np.ndarray | torch.Tensor,
    scribble_id_Q: np.ndarray | torch.Tensor,
    *,
    ink_loss_share: float = 0.50,
    recto_bleed_penalty_weight: float = 0.25,
) -> torch.Tensor:
    """Per-scribble 1/count normalization with category balance and off-recto bleed upweighting."""
    if not (0.0 < ink_loss_share < 1.0) or not math.isfinite(ink_loss_share):
        raise ValueError(f"ink_loss_share {ink_loss_share}: expected finite float in (0, 1)")
    if recto_bleed_penalty_weight < 0.0 or not math.isfinite(recto_bleed_penalty_weight):
        raise ValueError("recto_bleed_penalty_weight must be finite and non-negative")

    cat_np = category_Q.detach().cpu().numpy() if isinstance(category_Q, torch.Tensor) else np.asarray(category_Q)
    sid_np = scribble_id_Q.detach().cpu().numpy() if isinstance(scribble_id_Q, torch.Tensor) else np.asarray(scribble_id_Q)
    cat_np = cat_np.reshape(-1).astype(np.int64)
    sid_np = sid_np.reshape(-1).astype(np.int64)
    if cat_np.shape != sid_np.shape:
        raise ValueError("category_Q and scribble_id_Q must have matching length")
    if cat_np.size == 0:
        return torch.empty(0, dtype=torch.float32)

    _, inv_sid, sid_counts = np.unique(sid_np, return_inverse=True, return_counts=True)
    inv_count_Q = 1.0 / np.maximum(sid_counts[inv_sid].astype(np.float64), 1.0)

    present_T = np.array([(cat_np == idx).any() for idx in range(len(CATEGORIES))], dtype=np.bool_)
    shares_T = CATEGORY_SHARES * present_T.astype(np.float64)
    if present_T[0] and present_T[1:].any():
        shares_T[0] = ink_loss_share
        shares_T[1:] = (1.0 - ink_loss_share) * shares_T[1:] / shares_T[1:].sum()
    if shares_T.sum() > 0:
        shares_T /= shares_T.sum()

    weight_Q = np.zeros_like(inv_count_Q, dtype=np.float64)
    for cat_idx in range(len(CATEGORIES)):
        mask = cat_np == cat_idx
        if not mask.any():
            continue
        cat_sum = inv_count_Q[mask].sum()
        if cat_sum > 0:
            mult = 1.0 + (recto_bleed_penalty_weight if cat_idx in OFF_RECTO_CATEGORY_INDICES else 0.0)
            weight_Q[mask] = mult * shares_T[cat_idx] * (inv_count_Q[mask] / cat_sum)

    if weight_Q.sum() > 0:
        weight_Q /= weight_Q.sum()
    device = category_Q.device if isinstance(category_Q, torch.Tensor) else torch.device("cpu")
    return torch.from_numpy(weight_Q.astype(np.float32)).to(device)


def compute_recto_bleed_loss(
    ink: nn.Module,
    features_QC: torch.Tensor,
    target_Q: torch.Tensor,
    weight_Q: torch.Tensor | None = None,
    *,
    off_recto_mask_Q: torch.Tensor | None = None,
    bleed_margin_prob: float = 0.08,
    bleed_penalty_weight: float = 0.25,
) -> torch.Tensor:
    base = ink_loss(ink, features_QC, target_Q, weight_Q)
    if off_recto_mask_Q is None or bleed_penalty_weight <= 0.0 or not bool(off_recto_mask_Q.any()):
        return base
    off_feats = features_QC[off_recto_mask_Q]
    off_probs = torch.sigmoid(ink_logits(ink, off_feats))
    excess = F.relu(off_probs - float(bleed_margin_prob))
    return base + float(bleed_penalty_weight) * excess.square().mean()


def decayed_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [
        module.weight
        for module in model.modules()
        if isinstance(module, (nn.Linear, nn.Conv3d, nn.ConvTranspose3d))
    ]


def teacher_copy(student: StosNet) -> StosNet:
    return copy.deepcopy(student).requires_grad_(False)


def update_ema(teacher: StosNet, student: StosNet, momentum: float = 0.994) -> None:
    with torch.no_grad():
        t_params = list(teacher.parameters())
        s_params = list(student.parameters())
        for tp, sp in zip(t_params, s_params):
            tp.mul_(momentum).add_(sp, alpha=1.0 - momentum)


def config_from_settings(settings: dict[str, Any]) -> StosConfig:
    net = settings.get("net", settings.get("kind", "residual"))
    widths = tuple(int(v) for v in settings.get("widths", (16, 32, 64, 128, 160, 160)))
    raw_blocks = settings.get("blocks")
    blocks = None if raw_blocks is None else tuple(int(v) for v in raw_blocks)
    return StosConfig(
        net=str(net),
        widths=widths,
        blocks=blocks,
        stem=str(settings.get("stem", "strided")),
        norm=str(settings.get("norm", "spacing")),
        field_width=int(settings.get("field_width", 48)),
        field_stride=int(settings.get("field_stride", 4)),
        attention=int(settings.get("attention", 0)),
        standardization=str(settings.get("standardization", "none")),
        ink_head=str(settings.get("ink_head", "linear")),
        view_side=int(settings.get("view_side", 128)),
    )


def save_checkpoint(
    path: str | Path,
    student: StosNet,
    teacher: StosNet,
    optimizer: torch.optim.Optimizer | None,
    update: int,
    extra: dict[str, Any] | None = None,
) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "student": student.state_dict(),
        "teacher": teacher.state_dict(),
        "update": int(update),
        "settings": asdict(student.config),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra is not None:
        payload.update(extra)
    partial = out_path.with_suffix(out_path.suffix + ".partial")
    torch.save(payload, partial)
    partial.replace(out_path)


def load_checkpoint(
    path: str | Path,
    *,
    weights: str = "teacher",
    device: str | torch.device = "cpu",
) -> tuple[StosNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "settings" not in checkpoint:
        raise ValueError(f"checkpoint {path} is missing 'settings'")
    if weights not in checkpoint:
        raise ValueError(f"checkpoint {path} has no '{weights}' state dict")
    config = config_from_settings(checkpoint["settings"])
    model = StosNet(config)
    raw_state = checkpoint[weights]
    state = {k.removeprefix("_orig_mod."): v for k, v in raw_state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device), checkpoint


def build_active_film_stos(
    config: StosConfig | None = None,
    *,
    init_from: str | Path | None = None,
    weights: str = "teacher",
    device: str | torch.device = "cpu",
    wake_cold_film: bool = True,
    film_init_std: float = 0.02,
    seed: int = 1337,
) -> tuple[StosNet, dict[str, Any]]:
    """Construct or warm-start StosNet with active spacing_V FiLM conditioning."""
    cfg = config if config is not None else StosConfig()
    if init_from is None:
        torch.manual_seed(int(seed))
        model = StosNet(cfg)
        woken = activate_dormant_film_heads(model, init_std=film_init_std, seed=seed) if wake_cold_film else 0
        return model.to(device), {"loaded_tensors": 0, "total_tensors": len(model.state_dict()), "woken_film_heads": woken}

    ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
    raw_state = ckpt.get(weights, ckpt.get("student", ckpt))
    clean_state = {k.removeprefix("_orig_mod."): v for k, v in raw_state.items()}
    if config is None and "settings" in ckpt:
        cfg = config_from_settings(ckpt["settings"])
    model = StosNet(cfg)
    target_state = model.state_dict()
    woken = 0
    if set(clean_state.keys()) == set(target_state.keys()) and all(
        clean_state[k].shape == target_state[k].shape for k in target_state
    ):
        model.load_state_dict(clean_state, strict=True)
        matched = len(target_state)
        if wake_cold_film:
            woken = activate_dormant_film_heads(model, init_std=film_init_std, seed=seed)
    else:
        compatible = {
            k: v for k, v in clean_state.items() if k in target_state and target_state[k].shape == v.shape
        }
        # Map encoder stages when switching between strided (4 stages: 2..5) and unet (6 stages: 0..5).
        if cfg.stem == "unet" and "encoder.stages.0.0.first.conv.weight" in clean_state:
            src_cfg = config_from_settings(ckpt["settings"]) if "settings" in ckpt else StosConfig()
            if src_cfg.stem == "strided":
                for src_stage_idx in range(4):
                    dst_stage_idx = src_stage_idx + 2
                    src_prefix = f"encoder.stages.{src_stage_idx}."
                    dst_prefix = f"encoder.stages.{dst_stage_idx}."
                    for k, v in clean_state.items():
                        if k.startswith(src_prefix):
                            dst_key = dst_prefix + k[len(src_prefix) :]
                            if dst_key in target_state and target_state[dst_key].shape == v.shape:
                                compatible[dst_key] = v
        merged = dict(target_state)
        merged.update(compatible)
        model.load_state_dict(merged, strict=True)
        matched = len(compatible)
        if wake_cold_film:
            woken = activate_dormant_film_heads(model, init_std=film_init_std, seed=seed)
    return model.to(device), {
        "loaded_tensors": matched,
        "total_tensors": len(target_state),
        "woken_film_heads": woken,
        "source_update": int(ckpt.get("update", 0)) if isinstance(ckpt, dict) else 0,
    }


def fit_ct_cdf_lut(
    source_samples_u8: np.ndarray,
    target_samples_u8: np.ndarray,
    *,
    ignore_zero: bool = True,
) -> np.ndarray:
    """Build a 256-entry monotonic float32 LUT in [0, 1] matching uint8 source CDF to target CDF."""
    src = np.asarray(source_samples_u8, dtype=np.uint8).ravel()
    tgt = np.asarray(target_samples_u8, dtype=np.uint8).ravel()
    if ignore_zero:
        src = src[src > 0]
        tgt = tgt[tgt > 0]
    if src.size == 0 or tgt.size == 0:
        raise ValueError("source_samples_u8 and target_samples_u8 must contain non-empty foreground samples")

    src_hist = np.bincount(src, minlength=256).astype(np.float64)
    tgt_hist = np.bincount(tgt, minlength=256).astype(np.float64)
    if ignore_zero:
        src_hist[0] = 0.0
        tgt_hist[0] = 0.0

    src_cdf = np.cumsum(src_hist)
    src_cdf /= max(src_cdf[-1], 1.0)
    tgt_cdf = np.cumsum(tgt_hist)
    tgt_cdf /= max(tgt_cdf[-1], 1.0)

    levels = np.arange(256, dtype=np.float64)
    mapped = np.interp(src_cdf, tgt_cdf, levels) / 255.0
    mapped = np.clip(mapped, 0.0, 1.0).astype(np.float32)
    if ignore_zero:
        mapped[0] = 0.0
    return np.maximum.accumulate(mapped)


def match_ct_cdf(
    raw_u8: np.ndarray | torch.Tensor,
    lut_256: np.ndarray | torch.Tensor,
    valid_mask: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Apply a 256-entry [0, 1] CDF LUT to uint8 CT data."""
    if isinstance(raw_u8, torch.Tensor):
        if raw_u8.dtype != torch.uint8:
            idx = raw_u8.clamp(0, 255).to(torch.long)
        else:
            idx = raw_u8.to(torch.long)
        lut_t = (
            lut_256.to(device=raw_u8.device, dtype=torch.float32)
            if isinstance(lut_256, torch.Tensor)
            else torch.from_numpy(np.asarray(lut_256, dtype=np.float32)).to(raw_u8.device)
        )
        if lut_t.shape != (256,):
            raise ValueError(f"lut_256 shape {tuple(lut_t.shape)}: expected (256,)")
        out = lut_t[idx]
        if valid_mask is not None:
            vm = valid_mask if isinstance(valid_mask, torch.Tensor) else torch.from_numpy(np.asarray(valid_mask, dtype=bool))
            out = torch.where(vm.to(device=out.device, dtype=torch.bool), out, torch.zeros_like(out))
        return out

    arr = np.asarray(raw_u8)
    idx_np = np.clip(arr, 0, 255).astype(np.int64)
    lut_np = lut_256.detach().cpu().numpy() if isinstance(lut_256, torch.Tensor) else np.asarray(lut_256, dtype=np.float32)
    if lut_np.shape != (256,):
        raise ValueError(f"lut_256 shape {lut_np.shape}: expected (256,)")
    out_np = lut_np[idx_np].astype(np.float32, copy=False)
    if valid_mask is not None:
        out_np = np.where(np.asarray(valid_mask, dtype=bool), out_np, np.float32(0.0))
    return out_np


def resample_crop_for_scale_arm(
    ct_VDHW: torch.Tensor,
    valid_VDHW: torch.Tensor,
    voxel_VQ3: torch.Tensor,
    *,
    upsample_factor: int = 1,
    target_view_side: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resample native 9 um crops by 1x/2x/4x while mapping query coordinates into [0, target_view_side - 1]."""
    if upsample_factor not in (1, 2, 4):
        raise ValueError(f"upsample_factor {upsample_factor}: expected 1, 2, or 4")
    V, D, H, W = ct_VDHW.shape
    if upsample_factor == 1 and (D, H, W) == (target_view_side, target_view_side, target_view_side):
        return ct_VDHW, valid_VDHW, voxel_VQ3

    crop_side = target_view_side // upsample_factor
    if D > crop_side:
        start = (D - crop_side) // 2
        ct_sub = ct_VDHW[:, start : start + crop_side, start : start + crop_side, start : start + crop_side]
        val_sub = valid_VDHW[:, start : start + crop_side, start : start + crop_side, start : start + crop_side]
        vox_shifted = (voxel_VQ3 - float(start)).clamp(0.0, float(crop_side - 1))
    elif D == crop_side:
        ct_sub = ct_VDHW
        val_sub = valid_VDHW
        vox_shifted = voxel_VQ3.clamp(0.0, float(crop_side - 1))
    else:
        raise ValueError(f"input crop side {D} smaller than required {crop_side}")

    if upsample_factor == 1:
        return ct_sub, val_sub, vox_shifted

    ct_up = F.interpolate(
        ct_sub[:, None].float(),
        size=(target_view_side, target_view_side, target_view_side),
        mode="trilinear",
        align_corners=True,
    )[:, 0].to(ct_VDHW.dtype)
    val_up = (
        F.interpolate(
            val_sub[:, None].float(),
            size=(target_view_side, target_view_side, target_view_side),
            mode="nearest",
        )[:, 0]
        > 0.5
    )
    scale_coord = float(target_view_side - 1) / float(max(crop_side - 1, 1))
    vox_up = vox_shifted * scale_coord
    return ct_up, val_up, vox_up


@dataclass(frozen=True)
class ScaleAblationArm:
    name: str
    stem: str
    field_stride: int
    upsample_factor: int


DEFAULT_SCALE_ABLATION_ARMS: tuple[ScaleAblationArm, ...] = (
    ScaleAblationArm(name="strided_fs4_up4x", stem="strided", field_stride=4, upsample_factor=4),
    ScaleAblationArm(name="strided_fs4_up2x", stem="strided", field_stride=4, upsample_factor=2),
    ScaleAblationArm(name="unet_fs1_native", stem="unet", field_stride=1, upsample_factor=1),
)


def _prepare_query_bounds(voxel_VQ3: torch.Tensor, view_side: int, field_stride: int) -> torch.Tensor:
    reach = float(view_side - field_stride)
    return voxel_VQ3.to(torch.float32).clamp(0.0, reach)


def run_scale_ablation(
    batch_iter_factory: Callable[[ScaleAblationArm], Iterable[dict[str, Any]]],
    eval_fn: Callable[[StosNet, ScaleAblationArm], dict[str, float]],
    *,
    base_config: StosConfig | None = None,
    init_from: str | Path | None = None,
    arms: tuple[ScaleAblationArm, ...] = DEFAULT_SCALE_ABLATION_ARMS,
    updates_per_arm: int = 200,
    max_minutes_per_arm: float = 10.0,
    learning_rate: float = 2e-4,
    bleed_penalty_weight: float = 0.25,
    device: str | torch.device = "cpu",
    precision: str = "bfloat16",
    seed: int = 1337,
) -> dict[str, Any]:
    """Benchmark 4x/2x strided fs=4 vs 1x unet fs=1 on 9 um data within a ~30-min budget."""
    dev = torch.device(device)
    template = base_config if base_config is not None else StosConfig()
    use_autocast = dev.type == "cuda" and precision == "bfloat16"
    results: list[dict[str, Any]] = []

    for arm_idx, arm in enumerate(arms):
        arm_cfg = replace(template, stem=arm.stem, field_stride=arm.field_stride)
        student, load_info = build_active_film_stos(
            arm_cfg,
            init_from=init_from,
            device=dev,
            seed=seed + arm_idx,
        )
        teacher = teacher_copy(student)
        shrunk = decayed_parameters(student)
        shrunk_ids = {id(p) for p in shrunk}
        kept = [p for p in student.parameters() if id(p) not in shrunk_ids]
        optimizer = torch.optim.AdamW(
            [{"params": shrunk}, {"params": kept, "weight_decay": 0.0}],
            lr=learning_rate,
            betas=(0.9, 0.99),
            weight_decay=0.04,
        )

        it = iter(batch_iter_factory(arm))
        t0 = time.monotonic()
        steps_done = 0
        last_loss = float("nan")
        for _ in range(int(updates_per_arm)):
            if (time.monotonic() - t0) / 60.0 >= float(max_minutes_per_arm) and steps_done > 0:
                break
            batch = next(it)
            ct_VDHW = batch["ct_VDHW"].to(dev)
            valid_VDHW = batch["valid_VDHW"].to(dev)
            vox_VQ3 = batch["voxel_VQ3"].to(dev)
            pitch_um = batch.get("voxel_pitch_um", 9.362)

            ct_in, val_in, vox_in = resample_crop_for_scale_arm(
                ct_VDHW,
                valid_VDHW,
                vox_VQ3,
                upsample_factor=arm.upsample_factor,
                target_view_side=arm_cfg.view_side,
            )
            vox_in = _prepare_query_bounds(vox_in, arm_cfg.view_side, arm_cfg.field_stride)
            spacing_V = compute_spacing_factor(pitch_um, upsample_factor=float(arm.upsample_factor))
            if isinstance(spacing_V, torch.Tensor):
                spacing_V = spacing_V.to(dev)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_autocast):
                field_VCDHW = student(ct_in, val_in, spacing_V=spacing_V)
                feats_VQC = sample_field_batch(field_VCDHW, vox_in, arm_cfg.field_stride)
                weight_flat = batch["weight_VQ"].to(dev).flatten(0, 1) if "weight_VQ" in batch else None
                off_mask = batch["off_recto_VQ"].to(dev).flatten(0, 1) if "off_recto_VQ" in batch else None
                loss = compute_recto_bleed_loss(
                    student.ink,
                    feats_VQC.flatten(0, 1),
                    batch["ink_VQ"].to(dev).flatten(0, 1),
                    weight_flat,
                    off_recto_mask_Q=off_mask,
                    bleed_penalty_weight=bleed_penalty_weight,
                )
            if bool(torch.isfinite(loss)):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                optimizer.step()
                update_ema(teacher, student)
                last_loss = float(loss.detach().item())
            steps_done += 1

        teacher.eval()
        metrics = dict(eval_fn(teacher, arm))
        score = float(metrics.get("band_max_auc", metrics.get("val_auc", 0.0)))
        bleed = float(metrics.get("off_recto_bleed_fraction", 0.0))
        results.append(
            {
                "arm": arm.name,
                "stem": arm.stem,
                "field_stride": arm.field_stride,
                "upsample_factor": arm.upsample_factor,
                "updates": steps_done,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "final_loss": last_loss,
                "score": score,
                "off_recto_bleed_fraction": bleed,
                "metrics": metrics,
                "load_info": load_info,
            }
        )
        del student, teacher, optimizer
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ranked = sorted(results, key=lambda r: (r["score"], -r["off_recto_bleed_fraction"]), reverse=True)
    return {"winner": ranked[0], "arms": ranked}


@dataclass(frozen=True)
class CurriculumConfig:
    updates: int = 25_000
    warmup_updates: int = 1_500
    cooldown_from: int = 20_000
    learning_rate: float = 2e-4
    final_learning_rate: float = 2e-5
    weight_decay: float = 0.04
    ema_momentum: float = 0.994
    bleed_penalty_weight: float = 0.25
    upsample_factor: int = 1
    precision: str = "bfloat16"
    checkpoint_every: int = 5_000
    killswitch_step: int = 10_000
    killswitch_min_auc: float = 0.65
    raise_on_killswitch: bool = False


def _curriculum_lr(step: int, cfg: CurriculumConfig) -> float:
    if cfg.warmup_updates > 0 and step < cfg.warmup_updates:
        return cfg.learning_rate * float(step + 1) / float(cfg.warmup_updates)
    if step < cfg.cooldown_from or cfg.updates <= cfg.cooldown_from:
        return cfg.learning_rate
    progress = min((step - cfg.cooldown_from) / float(max(cfg.updates - cfg.cooldown_from, 1)), 1.0)
    return cfg.final_learning_rate + (cfg.learning_rate - cfg.final_learning_rate) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


def train_stos_9um_curriculum(
    student: StosNet,
    batch_iterable: Iterable[dict[str, Any]],
    *,
    curriculum: CurriculumConfig | None = None,
    run_dir: str | Path | None = None,
    eval_fn: Callable[[StosNet, int], dict[str, float]] | None = None,
    cdf_lut_256: np.ndarray | None = None,
    device: str | torch.device | None = None,
    resume_from: str | Path | None = None,
    latest_checkpoint_path: str | Path | None = None,
    pipeline_rev: str | None = None,
) -> dict[str, Any]:
    """Fine-tune StosNet with active spacing_V FiLM, recto-bleed suppression, and 10k kill-switch."""
    cfg = curriculum if curriculum is not None else CurriculumConfig()
    dev = torch.device(device) if device is not None else next(student.parameters()).device
    student = student.to(dev)
    teacher = teacher_copy(student)

    shrunk = decayed_parameters(student)
    shrunk_ids = {id(p) for p in shrunk}
    kept = [p for p in student.parameters() if id(p) not in shrunk_ids]
    optimizer = torch.optim.AdamW(
        [{"params": shrunk}, {"params": kept, "weight_decay": 0.0}],
        lr=cfg.learning_rate,
        betas=(0.9, 0.99),
        weight_decay=cfg.weight_decay,
    )

    out_dir = Path(run_dir) if run_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_p = Path(latest_checkpoint_path) if latest_checkpoint_path is not None else None

    use_autocast = dev.type == "cuda" and cfg.precision == "bfloat16"
    it = iter(batch_iterable)
    history: list[dict[str, Any]] = []
    halted_by_killswitch = False
    last_eval: dict[str, float] = {}
    start_step = 0

    if resume_from is not None and Path(resume_from).is_file():
        r_ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        if "student" in r_ckpt:
            s_state = {k.removeprefix("_orig_mod."): v for k, v in r_ckpt["student"].items()}
            student.load_state_dict(s_state, strict=True)
        if "teacher" in r_ckpt:
            t_state = {k.removeprefix("_orig_mod."): v for k, v in r_ckpt["teacher"].items()}
            teacher.load_state_dict(t_state, strict=True)
        if "optimizer" in r_ckpt and r_ckpt["optimizer"] is not None:
            optimizer.load_state_dict(r_ckpt["optimizer"])
        start_step = max(0, int(r_ckpt.get("update", 0)))
        if isinstance(r_ckpt.get("history"), list):
            history = list(r_ckpt["history"])
        if isinstance(r_ckpt.get("eval"), dict):
            last_eval = dict(r_ckpt["eval"])
        if bool(r_ckpt.get("halted_by_killswitch", False)):
            halted_by_killswitch = True

    extra_meta: dict[str, Any] = {
        "upsample_factor": int(cfg.upsample_factor),
        "base_pitch_um": BASE_STOS_PITCH_UM,
    }
    if pipeline_rev is not None:
        extra_meta["pipeline_rev"] = str(pipeline_rev)
    if cdf_lut_256 is not None:
        extra_meta["cdf_lut_256"] = np.asarray(cdf_lut_256, dtype=np.float32).tolist()

    best_eval_auc = -1.0
    best_eval_rec: dict[str, Any] = {}
    best_teacher_state: dict[str, torch.Tensor] | None = None
    best_step = 0

    t_train0 = time.monotonic()
    loss_acc = 0.0
    pos_acc = 0.0
    n_acc = 0
    log_every = 500 if int(cfg.updates) >= 1000 else 0

    for step in range(start_step, int(cfg.updates)):
        if halted_by_killswitch:
            break
        lr = _curriculum_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch = next(it)
        valid_VDHW = batch["valid_VDHW"].to(dev)
        if "raw_u8_VDHW" in batch and cdf_lut_256 is not None:
            ct_VDHW = match_ct_cdf(batch["raw_u8_VDHW"].to(dev), cdf_lut_256, valid_VDHW)
        else:
            ct_VDHW = batch["ct_VDHW"].to(dev)

        vox_VQ3 = batch["voxel_VQ3"].to(dev)
        ct_in, val_in, vox_in = resample_crop_for_scale_arm(
            ct_VDHW,
            valid_VDHW,
            vox_VQ3,
            upsample_factor=cfg.upsample_factor,
            target_view_side=student.config.view_side,
        )
        vox_in = _prepare_query_bounds(vox_in, student.config.view_side, student.config.field_stride)

        pitch_um = batch.get("voxel_pitch_um", 9.362)
        spacing_V = compute_spacing_factor(pitch_um, upsample_factor=float(cfg.upsample_factor))
        if isinstance(spacing_V, torch.Tensor):
            spacing_V = spacing_V.to(dev)

        if "weight_VQ" in batch:
            weight_flat = batch["weight_VQ"].to(dev).flatten(0, 1)
        elif "category_VQ" in batch and "scribble_VQ" in batch:
            weight_flat = compute_scribble_query_weights(
                batch["category_VQ"].to(dev).flatten(0, 1),
                batch["scribble_VQ"].to(dev).flatten(0, 1),
                recto_bleed_penalty_weight=cfg.bleed_penalty_weight,
            )
        else:
            weight_flat = None

        off_mask = batch["off_recto_VQ"].to(dev).flatten(0, 1) if "off_recto_VQ" in batch else None
        ink_flat = batch["ink_VQ"].to(dev).flatten(0, 1)
        stage_bleed_w = cfg.bleed_penalty_weight * (1.5 if step >= cfg.cooldown_from else 1.0)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_autocast):
            field_VCDHW = student(ct_in, val_in, spacing_V=spacing_V)
            feats_VQC = sample_field_batch(field_VCDHW, vox_in, student.config.field_stride)
            loss = compute_recto_bleed_loss(
                student.ink,
                feats_VQC.flatten(0, 1),
                ink_flat,
                weight_flat,
                off_recto_mask_Q=off_mask,
                bleed_penalty_weight=stage_bleed_w,
            )

        if bool(torch.isfinite(loss)):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            update_ema(teacher, student, momentum=cfg.ema_momentum)
            loss_acc += float(loss.detach().item())
            pos_acc += float(ink_flat.float().mean().item())
            n_acc += 1

        step_num = step + 1
        rec: dict[str, Any] = {"update": step_num, "loss": float(loss.detach().item()), "lr": lr}
        if log_every > 0 and (step_num % log_every == 0 or step_num == start_step + 1):
            elapsed_s = max(time.monotonic() - t_train0, 1e-6)
            sps = float(step_num - start_step) / elapsed_s
            mean_l = loss_acc / max(n_acc, 1)
            mean_p = pos_acc / max(n_acc, 1)
            print(
                f"[stos-train] step={step_num}/{int(cfg.updates)} loss={mean_l:.4f} "
                f"pos_frac={mean_p:.3f} lr={lr:.2e} sps={sps:.2f}",
                file=sys.stderr,
                flush=True,
            )
            loss_acc = 0.0
            pos_acc = 0.0
            n_acc = 0

        is_eval_step = (
            step_num == cfg.killswitch_step
            or step_num == cfg.updates
            or (cfg.checkpoint_every > 0 and step_num % cfg.checkpoint_every == 0)
        )
        if eval_fn is not None and is_eval_step:
            teacher.eval()
            last_eval = dict(eval_fn(teacher, step_num))
            rec["eval"] = last_eval
            auc_val = float(last_eval.get("band_max_auc", last_eval.get("val_auc", 1.0)))
            bleed_val = float(last_eval.get("off_recto_bleed_fraction", 0.0))
            if log_every > 0:
                extra_parts = []
                for k_ev, v_ev in last_eval.items():
                    if k_ev not in ("band_max_auc", "val_auc", "off_recto_bleed_fraction"):
                        if isinstance(v_ev, float):
                            extra_parts.append(f"{k_ev}={v_ev:.4f}")
                        else:
                            extra_parts.append(f"{k_ev}={v_ev}")
                extra_txt = (" " + " ".join(extra_parts)) if extra_parts else ""
                print(
                    f"[stos-eval] step={step_num}/{int(cfg.updates)} "
                    f"band_max_auc={auc_val:.4f} off_recto_bleed={bleed_val:.4f}{extra_txt}",
                    file=sys.stderr,
                    flush=True,
                )
            if math.isfinite(auc_val) and auc_val > best_eval_auc and bleed_val < 0.25:
                best_eval_auc = auc_val
                best_eval_rec = dict(last_eval)
                best_step = step_num
                best_teacher_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
                if out_dir is not None:
                    save_checkpoint(
                        out_dir / "checkpoint-best.pt",
                        student,
                        teacher,
                        None,
                        step_num,
                        extra={**extra_meta, "eval": last_eval, "best_step": step_num},
                    )
            if step_num == cfg.killswitch_step and auc_val < float(cfg.killswitch_min_auc):
                halted_by_killswitch = True
                history.append(rec)
                ks_extra = {**extra_meta, "halted_by_killswitch": True, "eval": last_eval, "history": history}
                if out_dir is not None:
                    save_checkpoint(
                        out_dir / f"checkpoint-killswitch-{step_num}.pt",
                        student,
                        teacher,
                        optimizer,
                        step_num,
                        extra=ks_extra,
                    )
                if latest_ckpt_p is not None:
                    save_checkpoint(latest_ckpt_p, student, teacher, optimizer, step_num, extra=ks_extra)
                if cfg.raise_on_killswitch:
                    raise KillSwitchTriggered(
                        f"step {step_num} held-out AUC {auc_val:.4f} < {cfg.killswitch_min_auc:.4f}"
                    )
                break

        history.append(rec)
        if step_num % cfg.checkpoint_every == 0 or step_num == cfg.updates:
            ckpt_extra = {**extra_meta, "eval": last_eval, "history": history}
            if out_dir is not None:
                save_checkpoint(
                    out_dir / f"checkpoint-{step_num}.pt",
                    student,
                    teacher,
                    optimizer,
                    step_num,
                    extra=ckpt_extra,
                )
            if latest_ckpt_p is not None:
                save_checkpoint(
                    latest_ckpt_p,
                    student,
                    teacher,
                    optimizer,
                    step_num,
                    extra=ckpt_extra,
                )

    final_auc = float(last_eval.get("band_max_auc", last_eval.get("val_auc", -1.0))) if last_eval else -1.0
    if not halted_by_killswitch and best_teacher_state is not None and best_eval_auc > final_auc + 0.005:
        teacher.load_state_dict({k: v.to(dev) for k, v in best_teacher_state.items()}, strict=True)
        last_eval = dict(best_eval_rec)

    updates_done = int(history[-1]["update"]) if history else start_step
    return {
        "student": student,
        "teacher": teacher,
        "updates_completed": updates_done,
        "resumed_from_step": start_step,
        "halted_by_killswitch": halted_by_killswitch,
        "last_eval": last_eval,
        "best_eval": best_eval_rec,
        "best_step": best_step,
        "history": history,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Active-FiLM 9 um stos fine-tuning runner.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--stem", choices=STEMS, default="strided")
    parser.add_argument("--field-stride", type=int, choices=FIELD_STRIDES, default=4)
    parser.add_argument("--upsample-factor", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--standardization", choices=STANDARDIZATIONS, default="none")
    parser.add_argument("--view-side", type=int, default=128)
    parser.add_argument("--updates", type=int, default=25_000)
    parser.add_argument("--killswitch-step", type=int, default=10_000)
    parser.add_argument("--killswitch-min-auc", type=float, default=0.65)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = StosConfig(
        stem=args.stem,
        field_stride=args.field_stride,
        standardization=args.standardization,
        view_side=args.view_side,
    )
    cfg.validate()
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, info = build_active_film_stos(cfg, init_from=args.init_from, device=dev)
    sp = compute_spacing_factor(9.362, upsample_factor=float(args.upsample_factor))
    summary = {
        "status": "dry_run_ok" if args.dry_run else "configured",
        "params": sum(p.numel() for p in model.parameters()),
        "spacing_V_at_9p362um": round(float(sp), 6),
        "load_info": info,
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
