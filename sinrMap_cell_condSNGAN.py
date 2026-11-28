#!/usr/bin/env python3
"""Cell-conditioned SNGAN for the 3 x 6 indoor-factory SINR maps.

Why this version is cell based
------------------------------
The supplied ``sinr_dataset.mat`` file contains 355 maps of shape
60 x 120.  Each map is a 3 x 6 mosaic of 20 x 20 serving-cell regions.
Neighbouring pixels are very smooth inside a cell, while the cell seams are
intentionally discontinuous.  Training a conditional 20 x 20 patch model and
stitching its 18 outputs therefore matches this dataset substantially better
than globally upsampling a map and smoothing across those seams.

The only condition present for every training example is the cell identity;
there is no sample-varying scheduling, blockage, or traffic label in the MAT
file.  Accordingly, this is a genuine *cell-conditioned* generator, not a
generator that can extrapolate to unseen network scenarios.  Such scenario
conditioning requires corresponding per-map labels in the dataset.

Main improvements over the original script
-------------------------------------------
* exact 20 x 20 generation (no 504 x 984 intermediate tensor);
* train-only global z-score normalization without clipping SINR tails;
* learned cell embedding plus a train-only mean template;
* local cell latents plus a shared map latent for cross-cell dependence;
* hinge SNGAN, cell-projection and full-map critics, lazy R1, and EMA;
* balanced training on all 18 cells from every map batch;
* differentiable tile-quantile, outage-CDF, within-cell spatial, map-level,
  and seam-matching losses;
* train/validation/test split and fixed-latent checkpoint selection;
* quantitative dB-domain evaluation, including spatial structure, seams,
  outage maps, multiscale patch sliced-Wasserstein distance, and diversity;
* non-blocking diagnostic plots and MATLAB export of generated maps.

Example
-------
    python sinrMap_cell_condSNGAN.py --epochs 250 --device auto

Fast shape/gradient test (does not read the MAT file):
    python sinrMap_cell_condSNGAN.py --smoke-test --device cpu
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.stats import wasserstein_distance
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, TensorDataset


GRID_ROWS = 3
GRID_COLS = 6
NUM_CELLS = GRID_ROWS * GRID_COLS
MAP_HEIGHT = 60
MAP_WIDTH = 120
CELL_HEIGHT = MAP_HEIGHT // GRID_ROWS
CELL_WIDTH = MAP_WIDTH // GRID_COLS


@dataclass(frozen=True)
class ZScoreNormalizer:
    """Global train-only normalization; never normalize maps individually."""

    mean: float
    std: float

    @classmethod
    def fit(cls, train_maps_db: np.ndarray) -> "ZScoreNormalizer":
        mean = float(np.mean(train_maps_db, dtype=np.float64))
        std = float(np.std(train_maps_db, dtype=np.float64))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
            raise ValueError(f"Invalid training normalization: mean={mean}, std={std}")
        return cls(mean=mean, std=std)

    def transform(self, maps_db: np.ndarray) -> np.ndarray:
        return ((maps_db - self.mean) / self.std).astype(np.float32)

    def inverse(self, maps_normalized: np.ndarray) -> np.ndarray:
        return (maps_normalized * self.std + self.mean).astype(np.float32)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_data_path(value: Optional[str]) -> Path:
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    script_dir = Path(__file__).resolve().parent
    candidates = (
        script_dir / "sinr_dataset.mat",
        Path.cwd() / "sinr_dataset.mat",
        Path.cwd() / "upload" / "sinr_dataset.mat",
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find sinr_dataset.mat. Pass --data explicitly. "
        f"Tried:\n  {tried}"
    )


def load_sinr_maps(path: Path, key: str = "sinr_map") -> Tuple[np.ndarray, dict]:
    mat = scipy.io.loadmat(path)
    if key not in mat:
        public_keys = sorted(k for k in mat if not k.startswith("__"))
        raise KeyError(f"'{key}' is absent from {path}. Available keys: {public_keys}")

    value = np.asarray(mat[key])
    if value.dtype == object:
        cells: List[np.ndarray] = []
        for i, item in enumerate(value.ravel()):
            array = np.asarray(item, dtype=np.float32).squeeze()
            if array.ndim != 2:
                raise ValueError(f"{key}[{i}] is not 2-D: shape={array.shape}")
            cells.append(array)
        maps = np.stack(cells, axis=0)
    elif value.ndim == 3:
        maps = value.astype(np.float32, copy=False)
        # Accept MATLAB-style [H,W,N] as well as [N,H,W].
        if maps.shape[:2] == (MAP_HEIGHT, MAP_WIDTH):
            maps = np.moveaxis(maps, -1, 0)
    else:
        raise ValueError(
            f"Expected a MATLAB cell array or a 3-D numeric array for {key}; "
            f"got shape={value.shape}, dtype={value.dtype}"
        )

    if maps.ndim != 3 or maps.shape[1:] != (MAP_HEIGHT, MAP_WIDTH):
        raise ValueError(
            f"Expected maps shaped [N,{MAP_HEIGHT},{MAP_WIDTH}], got {maps.shape}"
        )
    if maps.shape[0] < 10:
        raise ValueError(f"Only {maps.shape[0]} maps were found; at least 10 are required")
    if not np.isfinite(maps).all():
        bad = int(np.size(maps) - np.isfinite(maps).sum())
        raise ValueError(f"Dataset contains {bad} NaN/Inf values")
    return np.ascontiguousarray(maps, dtype=np.float32), mat


def split_indices(
    n: int, val_fraction: float, test_fraction: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < val_fraction < 0.5 or not 0.0 < test_fraction < 0.5:
        raise ValueError("--val-fraction and --test-fraction must both be in (0, 0.5)")
    if val_fraction + test_fraction >= 0.6:
        raise ValueError("Validation plus test fraction must be below 0.6")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    n_test = max(1, int(round(test_fraction * n)))
    n_val = max(1, int(round(val_fraction * n)))
    n_train = n - n_val - n_test
    if n_train < 2:
        raise ValueError("Split leaves fewer than two training maps")
    return indices[:n_train], indices[n_train : n_train + n_val], indices[n_train + n_val :]


def split_tiles_torch(
    maps: torch.Tensor, rows: int = GRID_ROWS, cols: int = GRID_COLS
) -> torch.Tensor:
    """[B,1,H,W] -> [B,rows*cols,1,H/rows,W/cols], row-major."""
    if maps.ndim != 4 or maps.shape[1] != 1:
        raise ValueError(f"Expected [B,1,H,W], got {tuple(maps.shape)}")
    b, channels, height, width = maps.shape
    if height % rows or width % cols:
        raise ValueError(f"Map size {(height, width)} is not divisible by {(rows, cols)}")
    tile_h, tile_w = height // rows, width // cols
    tiles = maps.reshape(b, channels, rows, tile_h, cols, tile_w)
    return tiles.permute(0, 2, 4, 1, 3, 5).reshape(
        b, rows * cols, channels, tile_h, tile_w
    )


def stitch_tiles_torch(
    tiles: torch.Tensor, rows: int = GRID_ROWS, cols: int = GRID_COLS
) -> torch.Tensor:
    """Inverse of :func:`split_tiles_torch`."""
    if tiles.ndim != 5 or tiles.shape[1] != rows * cols:
        raise ValueError(f"Expected [B,{rows * cols},C,h,w], got {tuple(tiles.shape)}")
    b, _, channels, tile_h, tile_w = tiles.shape
    maps = tiles.reshape(b, rows, cols, channels, tile_h, tile_w)
    return maps.permute(0, 3, 1, 4, 2, 5).reshape(
        b, channels, rows * tile_h, cols * tile_w
    )


def split_tiles_numpy(
    maps: np.ndarray, rows: int = GRID_ROWS, cols: int = GRID_COLS
) -> np.ndarray:
    """[N,H,W] -> [N,rows*cols,H/rows,W/cols], row-major."""
    if maps.ndim != 3:
        raise ValueError(f"Expected [N,H,W], got {maps.shape}")
    n, height, width = maps.shape
    if height % rows or width % cols:
        raise ValueError(f"Map size {(height, width)} is not divisible by {(rows, cols)}")
    tile_h, tile_w = height // rows, width // cols
    return (
        maps.reshape(n, rows, tile_h, cols, tile_w)
        .transpose(0, 1, 3, 2, 4)
        .reshape(n, rows * cols, tile_h, tile_w)
    )


def group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=scale, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CellConditionedGenerator(nn.Module):
    """Generate one normalized 20 x 20 residual patch conditioned on cell ID."""

    def __init__(
        self,
        mean_templates: torch.Tensor,
        z_dim: int = 32,
        embedding_dim: int = 24,
        base_channels: int = 192,
    ):
        super().__init__()
        if tuple(mean_templates.shape) != (NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH):
            raise ValueError(
                "mean_templates must have shape "
                f"({NUM_CELLS},1,{CELL_HEIGHT},{CELL_WIDTH}), got "
                f"{tuple(mean_templates.shape)}"
            )
        self.z_dim = z_dim
        self.num_cells = NUM_CELLS
        self.cell_embedding = nn.Embedding(NUM_CELLS, embedding_dim)
        self.fc = nn.Linear(z_dim + embedding_dim, base_channels * 5 * 5)
        self.up1 = UpsampleBlock(base_channels, 128, scale=2)  # 5 -> 10
        self.up2 = UpsampleBlock(128, 64, scale=2)  # 10 -> 20
        self.to_residual = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )
        self.register_buffer("mean_templates", mean_templates.detach().clone())
        self.apply(initialize_weights)
        # Start close to the physically meaningful train-only mean template.
        nn.init.normal_(self.to_residual[-1].weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.to_residual[-1].bias)

    def forward(self, z: torch.Tensor, cell_ids: torch.Tensor) -> torch.Tensor:
        if z.ndim != 2 or z.shape[1] != self.z_dim:
            raise ValueError(f"Expected z=[B,{self.z_dim}], got {tuple(z.shape)}")
        if cell_ids.ndim != 1 or cell_ids.shape[0] != z.shape[0]:
            raise ValueError("cell_ids must be a vector with one ID per latent vector")
        embedding = self.cell_embedding(cell_ids)
        x = self.fc(torch.cat((z, embedding), dim=1))
        x = x.reshape(z.shape[0], -1, 5, 5)
        x = self.up1(x)
        x = self.up2(x)
        residual = self.to_residual(x)
        return self.mean_templates[cell_ids] + residual


class CellProjectionDiscriminator(nn.Module):
    """Spectral-normalized projection discriminator for 20 x 20 cell patches."""

    def __init__(self, num_cells: int = NUM_CELLS, feature_dim: int = 256):
        super().__init__()
        self.c1 = spectral_norm(nn.Conv2d(1, 64, 3, stride=2, padding=1))  # 10
        self.c2 = spectral_norm(nn.Conv2d(64, 128, 3, stride=2, padding=1))  # 5
        self.c3 = spectral_norm(nn.Conv2d(128, feature_dim, 3, stride=2, padding=1))  # 3
        self.c4 = spectral_norm(nn.Conv2d(feature_dim, feature_dim, 3, padding=1))
        self.head = spectral_norm(nn.Linear(feature_dim, 1))
        self.cell_embedding = nn.Embedding(num_cells, feature_dim)
        self.feature_dim = feature_dim
        self.apply(initialize_weights)

    def forward(
        self, x: torch.Tensor, cell_ids: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        h1 = F.leaky_relu(self.c1(x), negative_slope=0.2, inplace=False)
        h2 = F.leaky_relu(self.c2(h1), negative_slope=0.2, inplace=False)
        h3 = F.leaky_relu(self.c3(h2), negative_slope=0.2, inplace=False)
        h4 = F.leaky_relu(self.c4(h3), negative_slope=0.2, inplace=False)
        pooled = h4.mean(dim=(2, 3))
        # Row normalization prevents the conditional projection branch from
        # escaping the spectral constraints by growing the embedding norm.
        conditional_vector = F.normalize(self.cell_embedding(cell_ids), dim=1)
        projection = (pooled * conditional_vector).sum(dim=1, keepdim=True)
        logits = self.head(pooled) + projection
        if return_features:
            return logits, (h1, h2, h3, h4)
        return logits


class MapDiscriminator(nn.Module):
    """Low-weight full-map critic that learns dependencies between cells."""

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.c1 = spectral_norm(nn.Conv2d(1, 32, 3, stride=2, padding=1))  # 30 x 60
        self.c2 = spectral_norm(nn.Conv2d(32, 64, 3, stride=2, padding=1))  # 15 x 30
        self.c3 = spectral_norm(nn.Conv2d(64, 128, 3, stride=2, padding=1))  # 8 x 15
        self.c4 = spectral_norm(
            nn.Conv2d(128, feature_dim, 3, stride=2, padding=1)
        )  # 4 x 8
        self.global_pool = nn.AdaptiveAvgPool2d((2, 4))
        self.global_fc = spectral_norm(nn.Linear(feature_dim * 2 * 4, feature_dim))
        self.head = spectral_norm(nn.Linear(feature_dim, 1))
        self.apply(initialize_weights)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        h1 = F.leaky_relu(self.c1(x), negative_slope=0.2, inplace=False)
        h2 = F.leaky_relu(self.c2(h1), negative_slope=0.2, inplace=False)
        h3 = F.leaky_relu(self.c3(h2), negative_slope=0.2, inplace=False)
        h4 = F.leaky_relu(self.c4(h3), negative_slope=0.2, inplace=False)
        global_feature = F.leaky_relu(
            self.global_fc(self.global_pool(h4).flatten(1)),
            negative_slope=0.2,
            inplace=False,
        )
        logits = self.head(global_feature)
        if return_features:
            return logits, (h1, h2, h3, h4)
        return logits


def initialize_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear, nn.Embedding)):
        weight = getattr(module, "weight_orig", module.weight)
        nn.init.normal_(weight, mean=0.0, std=0.02)
        bias = getattr(module, "bias", None)
        if bias is not None:
            nn.init.zeros_(bias)
    elif isinstance(module, nn.GroupNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


@torch.no_grad()
def update_ema(ema: nn.Module, source: nn.Module, decay: float) -> None:
    for ema_parameter, source_parameter in zip(ema.parameters(), source.parameters()):
        ema_parameter.lerp_(source_parameter, 1.0 - decay)
    for ema_buffer, source_buffer in zip(ema.buffers(), source.buffers()):
        ema_buffer.copy_(source_buffer)


def cell_quantile_loss(
    fake: torch.Tensor, real: torch.Tensor, quantiles: torch.Tensor
) -> torch.Tensor:
    """Compare pooled B x pixels distributions separately for every cell."""
    # [B,T,1,h,w] -> [T,B*h*w]
    fake_values = fake.squeeze(2).permute(1, 0, 2, 3).reshape(fake.shape[1], -1)
    real_values = real.squeeze(2).permute(1, 0, 2, 3).reshape(real.shape[1], -1)
    fake_q = torch.quantile(fake_values, quantiles, dim=1)
    real_q = torch.quantile(real_values, quantiles, dim=1)
    return F.l1_loss(fake_q, real_q)


def soft_outage_loss(
    fake: torch.Tensor,
    real: torch.Tensor,
    normalized_thresholds: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Differentiable per-cell CDF/outage matching at engineering thresholds."""
    fake_values = fake.squeeze(2).flatten(2)  # [B,T,P]
    real_values = real.squeeze(2).flatten(2)
    thresholds = normalized_thresholds.reshape(1, 1, -1, 1)
    fake_cdf = torch.sigmoid((thresholds - fake_values[:, :, None, :]) / temperature)
    real_cdf = torch.sigmoid((thresholds - real_values[:, :, None, :]) / temperature)
    return F.l1_loss(fake_cdf.mean(dim=(0, 3)), real_cdf.mean(dim=(0, 3)))


def correlation_per_image(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.flatten(1)
    b = b.flatten(1)
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    numerator = (a * b).mean(dim=1)
    denominator = torch.sqrt(a.square().mean(dim=1) * b.square().mean(dim=1) + 1e-8)
    return numerator / denominator


def patch_statistics(patches: torch.Tensor) -> torch.Tensor:
    """[K,1,h,w] -> mean, std, gradients, and within-cell lag-1 correlations."""
    flat = patches.flatten(1)
    dx_a, dx_b = patches[:, :, :, :-1], patches[:, :, :, 1:]
    dy_a, dy_b = patches[:, :, :-1, :], patches[:, :, 1:, :]
    return torch.stack(
        (
            flat.mean(dim=1),
            flat.std(dim=1, unbiased=False),
            (dx_b - dx_a).abs().flatten(1).mean(dim=1),
            (dy_b - dy_a).abs().flatten(1).mean(dim=1),
            correlation_per_image(dx_a, dx_b),
            correlation_per_image(dy_a, dy_b),
        ),
        dim=1,
    )


def spatial_distribution_loss(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Match distributions of within-cell statistics without fake/real pairing."""
    b, cells = fake.shape[:2]
    fake_stats = patch_statistics(fake.reshape(-1, 1, CELL_HEIGHT, CELL_WIDTH)).reshape(
        b, cells, -1
    )
    real_stats = patch_statistics(real.reshape(-1, 1, CELL_HEIGHT, CELL_WIDTH)).reshape(
        b, cells, -1
    )
    fake_sorted = torch.sort(fake_stats, dim=0).values
    real_sorted = torch.sort(real_stats, dim=0).values
    # Correlations are dimensionless and already O(1); the other statistics are
    # in normalized-SINR units, so a direct mean is well scaled.
    return F.l1_loss(fake_sorted, real_sorted)


def seam_pairs_torch(
    maps: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return paired values on every horizontal and vertical cell seam.

    Shapes are [B, number_of_seams, positions_along_seam].  Keeping seam
    identity, sign, and both edge values avoids rewarding incoherent borders
    that merely have the correct pooled absolute-jump histogram.
    """
    horizontal_before = torch.stack(
        [maps[:, 0, row - 1, :] for row in range(CELL_HEIGHT, maps.shape[-2], CELL_HEIGHT)],
        dim=1,
    ).reshape(maps.shape[0], -1, CELL_WIDTH)
    horizontal_after = torch.stack(
        [maps[:, 0, row, :] for row in range(CELL_HEIGHT, maps.shape[-2], CELL_HEIGHT)],
        dim=1,
    ).reshape(maps.shape[0], -1, CELL_WIDTH)
    vertical_before = torch.stack(
        [maps[:, 0, :, col - 1] for col in range(CELL_WIDTH, maps.shape[-1], CELL_WIDTH)],
        dim=1,
    ).reshape(maps.shape[0], -1, CELL_HEIGHT)
    vertical_after = torch.stack(
        [maps[:, 0, :, col] for col in range(CELL_WIDTH, maps.shape[-1], CELL_WIDTH)],
        dim=1,
    ).reshape(maps.shape[0], -1, CELL_HEIGHT)
    return horizontal_before, horizontal_after, vertical_before, vertical_after


def seam_family_loss(
    fake_before: torch.Tensor,
    fake_after: torch.Tensor,
    real_before: torch.Tensor,
    real_after: torch.Tensor,
    quantiles: torch.Tensor,
) -> torch.Tensor:
    seams = fake_before.shape[1]

    def by_seam(x: torch.Tensor) -> torch.Tensor:
        return x.permute(1, 0, 2).reshape(seams, -1)

    fake_before_flat = by_seam(fake_before)
    fake_after_flat = by_seam(fake_after)
    real_before_flat = by_seam(real_before)
    real_after_flat = by_seam(real_after)
    fake_difference = fake_after_flat - fake_before_flat
    real_difference = real_after_flat - real_before_flat
    quantile_loss = F.l1_loss(
        torch.quantile(fake_difference, quantiles, dim=1),
        torch.quantile(real_difference, quantiles, dim=1),
    )

    def cross_map_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Correlate the two opposing edge pixels across maps at each physical
        # seam coordinate.  This is the dependency destroyed by independently
        # shuffling otherwise realistic cells.
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
        return (a * b).mean(dim=0) / torch.sqrt(
            a.square().mean(dim=0) * b.square().mean(dim=0) + 1e-8
        )

    correlation_loss = F.l1_loss(
        cross_map_correlation(fake_before, fake_after),
        cross_map_correlation(real_before, real_after),
    )
    return quantile_loss + 0.25 * correlation_loss


def seam_quantile_loss(
    fake_maps: torch.Tensor, real_maps: torch.Tensor, quantiles: torch.Tensor
) -> torch.Tensor:
    fake_h0, fake_h1, fake_v0, fake_v1 = seam_pairs_torch(fake_maps)
    real_h0, real_h1, real_v0, real_v1 = seam_pairs_torch(real_maps)
    return 0.5 * (
        seam_family_loss(fake_h0, fake_h1, real_h0, real_h1, quantiles)
        + seam_family_loss(fake_v0, fake_v1, real_v0, real_v1, quantiles)
    )


def map_distribution_loss(fake_maps: torch.Tensor, real_maps: torch.Tensor) -> torch.Tensor:
    def features(x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(1)
        q = torch.quantile(
            flat,
            torch.tensor((0.05, 0.50, 0.95), device=x.device, dtype=x.dtype),
            dim=1,
        ).transpose(0, 1)
        return torch.cat(
            (flat.mean(dim=1, keepdim=True), flat.std(dim=1, keepdim=True, unbiased=False), q),
            dim=1,
        )

    return F.l1_loss(torch.sort(features(fake_maps), dim=0).values, torch.sort(features(real_maps), dim=0).values)


def feature_matching_loss(
    fake_features: Sequence[torch.Tensor], real_features: Sequence[torch.Tensor]
) -> torch.Tensor:
    losses = []
    for fake, real in zip(fake_features, real_features):
        fake_summary = fake.mean(dim=(0, 2, 3))
        real_summary = real.mean(dim=(0, 2, 3))
        losses.append(F.l1_loss(fake_summary, real_summary))
    return torch.stack(losses).mean()


def numpy_row_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.reshape(a.shape[0], -1).astype(np.float64, copy=False)
    b = b.reshape(b.shape[0], -1).astype(np.float64, copy=False)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    return np.sum(a * b, axis=1) / np.maximum(denominator, 1e-12)


def seam_values_numpy(maps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    horizontal = np.concatenate(
        [
            np.abs(maps[:, row, :] - maps[:, row - 1, :]).ravel()
            for row in range(CELL_HEIGHT, maps.shape[1], CELL_HEIGHT)
        ]
    )
    vertical = np.concatenate(
        [
            np.abs(maps[:, :, col] - maps[:, :, col - 1]).ravel()
            for col in range(CELL_WIDTH, maps.shape[2], CELL_WIDTH)
        ]
    )
    return horizontal, vertical


def seam_pairs_numpy(
    maps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    horizontal_before = np.stack(
        [maps[:, row - 1, :] for row in range(CELL_HEIGHT, maps.shape[1], CELL_HEIGHT)],
        axis=1,
    ).reshape(maps.shape[0], -1, CELL_WIDTH)
    horizontal_after = np.stack(
        [maps[:, row, :] for row in range(CELL_HEIGHT, maps.shape[1], CELL_HEIGHT)],
        axis=1,
    ).reshape(maps.shape[0], -1, CELL_WIDTH)
    vertical_before = np.stack(
        [maps[:, :, col - 1] for col in range(CELL_WIDTH, maps.shape[2], CELL_WIDTH)],
        axis=1,
    ).reshape(maps.shape[0], -1, CELL_HEIGHT)
    vertical_after = np.stack(
        [maps[:, :, col] for col in range(CELL_WIDTH, maps.shape[2], CELL_WIDTH)],
        axis=1,
    ).reshape(maps.shape[0], -1, CELL_HEIGHT)
    return horizontal_before, horizontal_after, vertical_before, vertical_after


def seam_family_metrics(
    real_before: np.ndarray,
    real_after: np.ndarray,
    fake_before: np.ndarray,
    fake_after: np.ndarray,
) -> Tuple[float, float]:
    def cross_map_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = a.astype(np.float64, copy=False)
        b = b.astype(np.float64, copy=False)
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
        denominator = np.sqrt(np.mean(a * a, axis=0) * np.mean(b * b, axis=0))
        return np.mean(a * b, axis=0) / np.maximum(denominator, 1e-12)

    signed_w1 = []
    correlation_errors = []
    for seam in range(real_before.shape[1]):
        real_left = real_before[:, seam].reshape(-1)
        real_right = real_after[:, seam].reshape(-1)
        fake_left = fake_before[:, seam].reshape(-1)
        fake_right = fake_after[:, seam].reshape(-1)
        signed_w1.append(
            wasserstein_distance(real_right - real_left, fake_right - fake_left)
        )
        real_corr = cross_map_correlation(
            real_before[:, seam], real_after[:, seam]
        )
        fake_corr = cross_map_correlation(
            fake_before[:, seam], fake_after[:, seam]
        )
        correlation_errors.append(float(np.mean(np.abs(real_corr - fake_corr))))
    return float(np.mean(signed_w1)), float(np.mean(correlation_errors))


def block_average(maps: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return maps
    n, height, width = maps.shape
    if height % factor or width % factor:
        raise ValueError(f"Shape {maps.shape} is not divisible by scale {factor}")
    return maps.reshape(n, height // factor, factor, width // factor, factor).mean(axis=(2, 4))


def sample_flat_patches(
    maps: np.ndarray, patch_size: int, patches_per_map: int, rng: np.random.Generator
) -> np.ndarray:
    n, height, width = maps.shape
    if height < patch_size or width < patch_size:
        raise ValueError(f"Patch {patch_size} is larger than map {(height, width)}")
    patches = np.empty((n * patches_per_map, patch_size * patch_size), dtype=np.float32)
    out = 0
    for image in maps:
        for _ in range(patches_per_map):
            row = int(rng.integers(0, height - patch_size + 1))
            col = int(rng.integers(0, width - patch_size + 1))
            patches[out] = image[row : row + patch_size, col : col + patch_size].ravel()
            out += 1
    return patches


def multiscale_patch_swd(
    real: np.ndarray,
    fake: np.ndarray,
    seed: int,
    scales: Sequence[int] = (1, 2, 4),
    patch_size: int = 7,
    patches_per_map: int = 16,
    projections: int = 64,
) -> float:
    """Multiscale sliced-Wasserstein distance between random local patches."""
    rng = np.random.default_rng(seed)
    scale_scores = []
    dimensions = patch_size * patch_size
    for scale in scales:
        real_scaled = block_average(real, scale)
        fake_scaled = block_average(fake, scale)
        real_patches = sample_flat_patches(real_scaled, patch_size, patches_per_map, rng)
        fake_patches = sample_flat_patches(fake_scaled, patch_size, patches_per_map, rng)
        directions = rng.normal(size=(dimensions, projections))
        directions /= np.maximum(np.linalg.norm(directions, axis=0, keepdims=True), 1e-12)
        real_projected = real_patches @ directions
        fake_projected = fake_patches @ directions
        score = np.mean(
            [
                wasserstein_distance(real_projected[:, i], fake_projected[:, i])
                for i in range(projections)
            ]
        )
        scale_scores.append(float(score))
    return float(np.mean(scale_scores))


def compute_match_metrics(
    real: np.ndarray,
    fake: np.ndarray,
    thresholds_db: Sequence[float],
    seed: int,
) -> Dict[str, float]:
    """Unpaired distribution and field metrics in physical dB units."""
    real = np.asarray(real, dtype=np.float32)
    fake = np.asarray(fake, dtype=np.float32)
    real_tiles = split_tiles_numpy(real)
    fake_tiles = split_tiles_numpy(fake)
    real_flat = real.ravel()
    fake_flat = fake.ravel()

    tile_w1 = np.mean(
        [
            wasserstein_distance(real_tiles[:, cell].ravel(), fake_tiles[:, cell].ravel())
            for cell in range(NUM_CELLS)
        ]
    )
    tail_quantiles = (0.01, 0.05, 0.50, 0.95, 0.99)
    tail_error = np.mean(
        np.abs(np.quantile(real_flat, tail_quantiles) - np.quantile(fake_flat, tail_quantiles))
    )

    real_patch_flat = real_tiles.reshape(-1, CELL_HEIGHT, CELL_WIDTH)
    fake_patch_flat = fake_tiles.reshape(-1, CELL_HEIGHT, CELL_WIDTH)
    real_grad_x = np.abs(np.diff(real_patch_flat, axis=2)).mean(axis=(1, 2))
    fake_grad_x = np.abs(np.diff(fake_patch_flat, axis=2)).mean(axis=(1, 2))
    real_grad_y = np.abs(np.diff(real_patch_flat, axis=1)).mean(axis=(1, 2))
    fake_grad_y = np.abs(np.diff(fake_patch_flat, axis=1)).mean(axis=(1, 2))
    real_corr_x = numpy_row_correlation(real_patch_flat[:, :, :-1], real_patch_flat[:, :, 1:])
    fake_corr_x = numpy_row_correlation(fake_patch_flat[:, :, :-1], fake_patch_flat[:, :, 1:])
    real_corr_y = numpy_row_correlation(real_patch_flat[:, :-1, :], real_patch_flat[:, 1:, :])
    fake_corr_y = numpy_row_correlation(fake_patch_flat[:, :-1, :], fake_patch_flat[:, 1:, :])

    real_seam_h, real_seam_v = seam_values_numpy(real)
    fake_seam_h, fake_seam_v = seam_values_numpy(fake)
    real_h0, real_h1, real_v0, real_v1 = seam_pairs_numpy(real)
    fake_h0, fake_h1, fake_v0, fake_v1 = seam_pairs_numpy(fake)
    seam_h_w1, seam_h_corr_error = seam_family_metrics(
        real_h0, real_h1, fake_h0, fake_h1
    )
    seam_v_w1, seam_v_corr_error = seam_family_metrics(
        real_v0, real_v1, fake_v0, fake_v1
    )

    outage_errors = []
    for threshold in thresholds_db:
        real_probability = (real < threshold).mean(axis=0)
        fake_probability = (fake < threshold).mean(axis=0)
        outage_errors.append(float(np.sqrt(np.mean((real_probability - fake_probability) ** 2))))

    real_pixel_std = real.std(axis=0, ddof=0)
    fake_pixel_std = fake.std(axis=0, ddof=0)
    diversity_ratio = float(fake_pixel_std.mean() / max(real_pixel_std.mean(), 1e-12))

    metrics = {
        "global_w1_db": float(wasserstein_distance(real_flat, fake_flat)),
        "tile_w1_db": float(tile_w1),
        "tail_quantile_mae_db": float(tail_error),
        "patch_swd_db": multiscale_patch_swd(real, fake, seed=seed),
        "mean_map_rmse_db": float(np.sqrt(np.mean((real.mean(axis=0) - fake.mean(axis=0)) ** 2))),
        "std_map_rmse_db": float(np.sqrt(np.mean((real_pixel_std - fake_pixel_std) ** 2))),
        "map_mean_w1_db": float(
            wasserstein_distance(real.mean(axis=(1, 2)), fake.mean(axis=(1, 2)))
        ),
        "map_std_w1_db": float(
            wasserstein_distance(real.std(axis=(1, 2)), fake.std(axis=(1, 2)))
        ),
        "within_corr_w1": float(
            0.5
            * (
                wasserstein_distance(real_corr_x, fake_corr_x)
                + wasserstein_distance(real_corr_y, fake_corr_y)
            )
        ),
        "within_gradient_w1_db": float(
            0.5
            * (
                wasserstein_distance(real_grad_x, fake_grad_x)
                + wasserstein_distance(real_grad_y, fake_grad_y)
            )
        ),
        "seam_w1_db": float(0.5 * (seam_h_w1 + seam_v_w1)),
        "seam_pair_corr_mae": float(
            0.5 * (seam_h_corr_error + seam_v_corr_error)
        ),
        "outage_map_rmse": float(np.mean(outage_errors)),
        "diversity_ratio": diversity_ratio,
        "diversity_log_error": float(abs(math.log(max(diversity_ratio, 1e-12)))),
        "real_mean_db": float(real.mean()),
        "fake_mean_db": float(fake.mean()),
        "real_std_db": float(real.std()),
        "fake_std_db": float(fake.std()),
        "real_within_corr_x": float(real_corr_x.mean()),
        "fake_within_corr_x": float(fake_corr_x.mean()),
        "real_within_corr_y": float(real_corr_y.mean()),
        "fake_within_corr_y": float(fake_corr_y.mean()),
        "real_seam_mean_db": float(0.5 * (real_seam_h.mean() + real_seam_v.mean())),
        "fake_seam_mean_db": float(0.5 * (fake_seam_h.mean() + fake_seam_v.mean())),
    }
    return metrics


SCORE_WEIGHTS: Mapping[str, float] = {
    "patch_swd_db": 0.16,
    "global_w1_db": 0.04,
    "tile_w1_db": 0.13,
    "tail_quantile_mae_db": 0.10,
    "within_corr_w1": 0.10,
    "within_gradient_w1_db": 0.07,
    "seam_w1_db": 0.08,
    "seam_pair_corr_mae": 0.05,
    "mean_map_rmse_db": 0.05,
    "std_map_rmse_db": 0.04,
    "map_mean_w1_db": 0.04,
    "map_std_w1_db": 0.04,
    "outage_map_rmse": 0.05,
    "diversity_log_error": 0.05,
}

SCORE_FLOORS: Mapping[str, float] = {
    "patch_swd_db": 0.02,
    "global_w1_db": 0.02,
    "tile_w1_db": 0.05,
    "tail_quantile_mae_db": 0.02,
    "within_corr_w1": 5e-4,
    "within_gradient_w1_db": 0.002,
    "seam_w1_db": 0.02,
    "seam_pair_corr_mae": 0.01,
    "mean_map_rmse_db": 0.05,
    "std_map_rmse_db": 0.05,
    "map_mean_w1_db": 0.02,
    "map_std_w1_db": 0.02,
    "outage_map_rmse": 0.002,
    "diversity_log_error": 0.01,
}


def calibrate_real_baseline(
    train_maps: np.ndarray,
    comparison_size: int,
    thresholds_db: Sequence[float],
    repeats: int,
    seed: int,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Estimate sampling-noise scales from real-vs-real train subsets."""
    if repeats < 2:
        raise ValueError("--baseline-repeats must be at least 2")
    subset_size = min(comparison_size, len(train_maps) // 2)
    if subset_size < 2:
        raise ValueError("Not enough training maps for real-vs-real calibration")
    rng = np.random.default_rng(seed)
    values = {key: [] for key in SCORE_WEIGHTS}
    for repeat in range(repeats):
        selected = rng.choice(len(train_maps), size=2 * subset_size, replace=False)
        metrics = compute_match_metrics(
            train_maps[selected[:subset_size]],
            train_maps[selected[subset_size:]],
            thresholds_db,
            seed=seed + 1000 + repeat,
        )
        for key in values:
            values[key].append(metrics[key])

    scales = {
        key: max(float(np.percentile(metric_values, 95)), SCORE_FLOORS[key])
        for key, metric_values in values.items()
    }
    summary = {
        key: {
            "median": float(np.median(metric_values)),
            "p95": float(np.percentile(metric_values, 95)),
            "score_scale": scales[key],
        }
        for key, metric_values in values.items()
    }
    return scales, summary


def composite_score(metrics: Mapping[str, float], scales: Mapping[str, float]) -> float:
    return float(
        sum(SCORE_WEIGHTS[key] * metrics[key] / scales[key] for key in SCORE_WEIGHTS)
    )


def sample_hierarchical_latents(
    batch_maps: int,
    local_z_dim: int,
    global_z_dim: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """One shared map latent plus one independent local latent per cell."""
    local = torch.randn(
        batch_maps * NUM_CELLS,
        local_z_dim,
        device=device,
        generator=generator,
    )
    if global_z_dim == 0:
        return local
    shared = torch.randn(
        batch_maps,
        global_z_dim,
        device=device,
        generator=generator,
    ).repeat_interleave(NUM_CELLS, dim=0)
    return torch.cat((shared, local), dim=1)


@torch.no_grad()
def generate_normalized_maps(
    generator: CellConditionedGenerator,
    num_maps: int,
    local_z_dim: int,
    global_z_dim: int,
    device: torch.device,
    seed: int,
    batch_maps: int = 32,
) -> np.ndarray:
    was_training = generator.training
    generator.eval()
    random_generator = torch.Generator(device=device)
    random_generator.manual_seed(seed)
    cell_ids_one_map = torch.arange(NUM_CELLS, device=device, dtype=torch.long)
    generated: List[np.ndarray] = []
    for start in range(0, num_maps, batch_maps):
        current = min(batch_maps, num_maps - start)
        cell_ids = cell_ids_one_map.repeat(current)
        z = sample_hierarchical_latents(
            current,
            local_z_dim,
            global_z_dim,
            device,
            generator=random_generator,
        )
        patches = generator(z, cell_ids).reshape(
            current, NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH
        )
        maps = stitch_tiles_torch(patches).squeeze(1)
        generated.append(maps.cpu().numpy())
    generator.train(was_training)
    return np.concatenate(generated, axis=0)


def serializable_config(args: argparse.Namespace) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            result[key] = str(value)
        elif isinstance(value, tuple):
            result[key] = list(value)
        else:
            result[key] = value
    return result


def save_checkpoint(
    path: Path,
    generator: CellConditionedGenerator,
    ema_generator: CellConditionedGenerator,
    discriminator: CellProjectionDiscriminator,
    map_discriminator: MapDiscriminator,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    epoch: int,
    normalizer: ZScoreNormalizer,
    args: argparse.Namespace,
    validation_metrics: Mapping[str, float],
    score_scales: Mapping[str, float],
    split: Mapping[str, Sequence[int]],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "generator": generator.state_dict(),
            "ema_generator": ema_generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "map_discriminator": map_discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "normalization": {"mean": normalizer.mean, "std": normalizer.std},
            "config": serializable_config(args),
            "validation_metrics": dict(validation_metrics),
            "score_scales": dict(score_scales),
            "split_indices": {key: list(map(int, value)) for key, value in split.items()},
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch < 2.6
        return torch.load(path, map_location=device)


def write_history(path: Path, history: Sequence[Mapping[str, float]]) -> None:
    if not history:
        return
    fieldnames = sorted({key for row in history for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def plot_history(history: Sequence[Mapping[str, float]], path: Path) -> None:
    if not history:
        return
    epochs = np.asarray([row["epoch"] for row in history])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, label in (("d_loss", "D"), ("g_total", "G total"), ("g_adv", "G adversarial")):
        axes[0].plot(epochs, [row.get(key, np.nan) for row in history], label=label)
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training losses")
    axes[0].legend()
    score = np.asarray([row.get("validation_score", np.nan) for row in history], dtype=float)
    valid = np.isfinite(score)
    if valid.any():
        axes[1].plot(epochs[valid], score[valid], marker="o")
    axes[1].set(
        xlabel="Epoch",
        ylabel="Lower is better",
        title="Calibrated validation match score",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_diagnostics(
    real: np.ndarray,
    fake: np.ndarray,
    metrics: Mapping[str, float],
    path: Path,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    lo, hi = np.percentile(real, (1, 99))

    image_panels = (
        (real[0], "Held-out real map", lo, hi, "viridis"),
        (fake[0], "Generated map", lo, hi, "viridis"),
        (real.mean(axis=0), "Real ensemble mean", lo, hi, "viridis"),
        (fake.mean(axis=0), "Generated ensemble mean", lo, hi, "viridis"),
        (
            fake.mean(axis=0) - real.mean(axis=0),
            "Mean-map error (fake - real)",
            -2.5,
            2.5,
            "coolwarm",
        ),
        (real.std(axis=0), "Real ensemble SD", 0.0, np.percentile(real.std(axis=0), 99), "magma"),
        (fake.std(axis=0), "Generated ensemble SD", 0.0, np.percentile(real.std(axis=0), 99), "magma"),
        (
            fake.std(axis=0) - real.std(axis=0),
            "SD-map error (fake - real)",
            -2.5,
            2.5,
            "coolwarm",
        ),
    )
    for axis, (array, title, vmin, vmax, cmap) in zip(axes.flat[:8], image_panels):
        image = axis.imshow(array, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="dB")

    bins = np.linspace(min(real.min(), fake.min()), max(real.max(), fake.max()), 80)
    axes[2, 0].hist(real.ravel(), bins=bins, density=True, histtype="step", linewidth=2, label="Real")
    axes[2, 0].hist(fake.ravel(), bins=bins, density=True, histtype="step", linewidth=2, label="Generated")
    axes[2, 0].set(xlabel="SINR [dB]", ylabel="Density", title="Global marginal")
    axes[2, 0].legend()

    axes[2, 1].hist(real.mean(axis=(1, 2)), bins=20, alpha=0.55, label="Real")
    axes[2, 1].hist(fake.mean(axis=(1, 2)), bins=20, alpha=0.55, label="Generated")
    axes[2, 1].set(xlabel="Per-map mean [dB]", ylabel="Count", title="Map-level diversity")
    axes[2, 1].legend()

    real_h, real_v = seam_values_numpy(real)
    fake_h, fake_v = seam_values_numpy(fake)
    seam_bins = np.linspace(0.0, np.percentile(np.concatenate((real_h, real_v)), 99.5), 60)
    axes[2, 2].hist(
        np.concatenate((real_h, real_v)), seam_bins, density=True, histtype="step", linewidth=2, label="Real"
    )
    axes[2, 2].hist(
        np.concatenate((fake_h, fake_v)), seam_bins, density=True, histtype="step", linewidth=2, label="Generated"
    )
    axes[2, 2].set(xlabel="Absolute seam jump [dB]", ylabel="Density", title="Cell-boundary jumps")
    axes[2, 2].legend()

    axes[2, 3].axis("off")
    shown = (
        "global_w1_db",
        "tile_w1_db",
        "patch_swd_db",
        "within_corr_w1",
        "seam_w1_db",
        "seam_pair_corr_mae",
        "diversity_ratio",
        "composite_score",
    )
    text = "\n".join(f"{key}: {metrics[key]:.4g}" for key in shown if key in metrics)
    axes[2, 3].text(0.02, 0.98, text, va="top", family="monospace", fontsize=11)
    axes[2, 3].set_title("Held-out metrics")

    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def export_matlab(path: Path, maps: np.ndarray, normalizer: ZScoreNormalizer) -> None:
    cells = np.empty((1, len(maps)), dtype=object)
    for index, map_2d in enumerate(maps):
        cells[0, index] = np.asarray(map_2d, dtype=np.float32)
    scipy.io.savemat(
        path,
        {
            "sinr_map": cells,
            "sinr_maps": np.asarray(maps, dtype=np.float32),
            "normalization_mean_db": normalizer.mean,
            "normalization_std_db": normalizer.std,
        },
        do_compression=True,
    )


def run_smoke_test(
    device: torch.device, local_z_dim: int, global_z_dim: int, seed: int
) -> None:
    set_seed(seed)
    templates = torch.zeros(NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH, device=device)
    total_z_dim = local_z_dim + global_z_dim
    generator = CellConditionedGenerator(templates, z_dim=total_z_dim).to(device)
    discriminator = CellProjectionDiscriminator().to(device)
    map_discriminator = MapDiscriminator().to(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.0, 0.9))
    optimizer_d = torch.optim.Adam(
        list(discriminator.parameters()) + list(map_discriminator.parameters()),
        lr=2e-4,
        betas=(0.0, 0.9),
    )

    maps_per_batch = 2
    ids = torch.arange(NUM_CELLS, device=device).repeat(maps_per_batch)
    real = torch.randn(maps_per_batch * NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH, device=device)
    z = sample_hierarchical_latents(
        maps_per_batch, local_z_dim, global_z_dim, device
    )
    with torch.no_grad():
        fake = generator(z, ids)
        fake_maps = stitch_tiles_torch(
            fake.reshape(maps_per_batch, NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH)
        )
    real_maps = stitch_tiles_torch(
        real.reshape(maps_per_batch, NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH)
    )
    d_loss = F.relu(1.0 - discriminator(real, ids)).mean() + F.relu(
        1.0 + discriminator(fake, ids)
    ).mean() + 0.25 * (
        F.relu(1.0 - map_discriminator(real_maps)).mean()
        + F.relu(1.0 + map_discriminator(fake_maps)).mean()
    )
    optimizer_d.zero_grad(set_to_none=True)
    d_loss.backward()
    optimizer_d.step()

    set_requires_grad(discriminator, False)
    set_requires_grad(map_discriminator, False)
    z = sample_hierarchical_latents(
        maps_per_batch, local_z_dim, global_z_dim, device
    )
    fake = generator(z, ids)
    fake_maps = stitch_tiles_torch(
        fake.reshape(maps_per_batch, NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH)
    )
    g_loss = -discriminator(fake, ids).mean() - 0.25 * map_discriminator(fake_maps).mean()
    optimizer_g.zero_grad(set_to_none=True)
    g_loss.backward()
    optimizer_g.step()

    maps = fake_maps.detach()
    assert fake.shape == (maps_per_batch * NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH)
    assert maps.shape == (maps_per_batch, 1, MAP_HEIGHT, MAP_WIDTH)
    assert torch.isfinite(fake).all() and torch.isfinite(d_loss) and torch.isfinite(g_loss)
    print(
        f"Smoke test passed on {device}: patches={tuple(fake.shape)}, "
        f"maps={tuple(maps.shape)}, D={d_loss.item():.4f}, G={g_loss.item():.4f}"
    )


def train(args: argparse.Namespace, device: torch.device) -> None:
    data_path = resolve_data_path(args.data)
    maps_db, _ = load_sinr_maps(data_path, key=args.mat_key)
    train_idx, val_idx, test_idx = split_indices(
        len(maps_db), args.val_fraction, args.test_fraction, args.seed
    )
    train_db = maps_db[train_idx]
    val_db = maps_db[val_idx]
    test_db = maps_db[test_idx]
    normalizer = ZScoreNormalizer.fit(train_db)
    train_normalized = normalizer.transform(train_db)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {data_path}")
    print(
        f"Maps: train={len(train_db)}, validation={len(val_db)}, test={len(test_db)}; "
        f"shape={maps_db.shape[1:]}; range=[{maps_db.min():.3f}, {maps_db.max():.3f}] dB"
    )
    print(f"Train normalization: mean={normalizer.mean:.6f} dB, std={normalizer.std:.6f} dB")
    print(f"Device: {device}")

    train_tensor = torch.from_numpy(train_normalized).unsqueeze(1)
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_tensor) >= args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_tiles = split_tiles_torch(train_tensor)
    mean_templates = train_tiles.mean(dim=0).to(device)

    total_z_dim = args.z_dim + args.global_z_dim
    generator = CellConditionedGenerator(mean_templates, z_dim=total_z_dim).to(device)
    discriminator = CellProjectionDiscriminator().to(device)
    map_discriminator = MapDiscriminator().to(device)
    ema_generator = copy.deepcopy(generator).eval()
    set_requires_grad(ema_generator, False)

    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=args.g_lr, betas=(args.beta1, args.beta2)
    )
    optimizer_d = torch.optim.Adam(
        list(discriminator.parameters()) + list(map_discriminator.parameters()),
        lr=args.d_lr,
        betas=(args.beta1, args.beta2),
    )

    thresholds_db = tuple(float(v) for v in args.outage_thresholds)
    thresholds_normalized = torch.tensor(
        [(value - normalizer.mean) / normalizer.std for value in thresholds_db],
        dtype=torch.float32,
        device=device,
    )
    cdf_temperature = args.cdf_temperature_db / normalizer.std
    quantiles = torch.tensor(
        (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99),
        dtype=torch.float32,
        device=device,
    )

    print("Calibrating validation score from real-vs-real training subsets ...")
    score_scales, baseline_summary = calibrate_real_baseline(
        train_db,
        comparison_size=len(val_db),
        thresholds_db=thresholds_db,
        repeats=args.baseline_repeats,
        seed=args.seed + 50_000,
    )

    best_path = output_dir / "best_cell_cgan.pt"
    last_path = output_dir / "last_cell_cgan.pt"
    split_record = {"train": train_idx, "validation": val_idx, "test": test_idx}
    history: List[Dict[str, float]] = []
    best_score = float("inf")
    best_validation_metrics: Dict[str, float] = {}
    best_epoch = 0
    best_saved_this_run = False
    evaluations_without_improvement = 0
    global_step = 0
    stop_training = False

    base_cell_ids = torch.arange(NUM_CELLS, device=device, dtype=torch.long)
    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        map_discriminator.train()
        epoch_sums = {
            "d_loss": 0.0,
            "d_map": 0.0,
            "r1": 0.0,
            "map_r1": 0.0,
            "g_total": 0.0,
            "g_adv": 0.0,
            "g_map_adv": 0.0,
            "g_feature": 0.0,
            "g_quantile": 0.0,
            "g_cdf": 0.0,
            "g_spatial": 0.0,
            "g_seam": 0.0,
            "g_map": 0.0,
        }
        batches = 0

        for (real_maps,) in train_loader:
            real_maps = real_maps.to(device, non_blocking=True)
            batch = real_maps.shape[0]
            real_tiles_batch = split_tiles_torch(real_maps)
            real_patches = real_tiles_batch.reshape(
                batch * NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH
            )
            cell_ids = base_cell_ids.repeat(batch)

            # ---------------- Discriminator ----------------
            set_requires_grad(discriminator, True)
            set_requires_grad(map_discriminator, True)
            discriminator.train()
            map_discriminator.train()
            z = sample_hierarchical_latents(
                batch, args.z_dim, args.global_z_dim, device
            )
            with torch.no_grad():
                fake_patches = generator(z, cell_ids)
                fake_maps_for_d = stitch_tiles_torch(
                    fake_patches.reshape(
                        batch, NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH
                    )
                )

            apply_r1 = args.r1_gamma > 0.0 and global_step % args.r1_interval == 0
            real_for_d = real_patches.detach().requires_grad_(apply_r1)
            real_maps_for_d = real_maps.detach().requires_grad_(apply_r1)
            real_logits = discriminator(real_for_d, cell_ids)
            fake_logits = discriminator(fake_patches.detach(), cell_ids)
            d_hinge = F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
            real_map_logits = map_discriminator(real_maps_for_d)
            fake_map_logits = map_discriminator(fake_maps_for_d.detach())
            d_map = F.relu(1.0 - real_map_logits).mean() + F.relu(
                1.0 + fake_map_logits
            ).mean()
            r1_penalty = torch.zeros((), device=device)
            map_r1_penalty = torch.zeros((), device=device)
            d_loss = d_hinge + args.lambda_global_adv * d_map
            if apply_r1:
                real_gradient = torch.autograd.grad(
                    outputs=real_logits.sum(),
                    inputs=real_for_d,
                    create_graph=True,
                    only_inputs=True,
                )[0]
                r1_penalty = real_gradient.square().flatten(1).sum(dim=1).mean()
                map_gradient = torch.autograd.grad(
                    outputs=real_map_logits.sum(),
                    inputs=real_maps_for_d,
                    create_graph=True,
                    only_inputs=True,
                )[0]
                map_r1_penalty = map_gradient.square().flatten(1).sum(dim=1).mean()
                lazy_scale = 0.5 * args.r1_gamma * args.r1_interval
                d_loss = d_loss + lazy_scale * (
                    r1_penalty + args.lambda_global_adv * map_r1_penalty
                )

            optimizer_d.zero_grad(set_to_none=True)
            if not torch.isfinite(d_loss):
                raise FloatingPointError(
                    f"Non-finite discriminator loss at epoch {epoch}, step {global_step}"
                )
            d_loss.backward()
            optimizer_d.step()

            # ---------------- Generator ----------------
            set_requires_grad(discriminator, False)
            set_requires_grad(map_discriminator, False)
            discriminator.eval()  # prevents extra spectral-norm power iterations
            map_discriminator.eval()
            z = sample_hierarchical_latents(
                batch, args.z_dim, args.global_z_dim, device
            )
            fake_patches = generator(z, cell_ids)
            fake_logits, fake_features = discriminator(
                fake_patches, cell_ids, return_features=True
            )
            with torch.no_grad():
                _, real_features = discriminator(
                    real_patches.detach(), cell_ids, return_features=True
                )

            fake_tiles_batch = fake_patches.reshape(
                batch, NUM_CELLS, 1, CELL_HEIGHT, CELL_WIDTH
            )
            fake_maps = stitch_tiles_torch(fake_tiles_batch)
            fake_map_logits, fake_map_features = map_discriminator(
                fake_maps, return_features=True
            )
            with torch.no_grad():
                _, real_map_features = map_discriminator(
                    real_maps.detach(), return_features=True
                )
            g_adv = -fake_logits.mean()
            g_map_adv = -fake_map_logits.mean()
            g_feature = 0.5 * (
                feature_matching_loss(fake_features, real_features)
                + feature_matching_loss(fake_map_features, real_map_features)
            )
            g_quantile = cell_quantile_loss(fake_tiles_batch, real_tiles_batch, quantiles)
            g_cdf = soft_outage_loss(
                fake_tiles_batch,
                real_tiles_batch,
                thresholds_normalized,
                temperature=cdf_temperature,
            )
            g_spatial = spatial_distribution_loss(fake_tiles_batch, real_tiles_batch)
            g_seam = seam_quantile_loss(fake_maps, real_maps, quantiles)
            g_map = map_distribution_loss(fake_maps, real_maps)
            g_total = (
                g_adv
                + args.lambda_global_adv * g_map_adv
                + args.lambda_feature * g_feature
                + args.lambda_quantile * g_quantile
                + args.lambda_cdf * g_cdf
                + args.lambda_spatial * g_spatial
                + args.lambda_seam * g_seam
                + args.lambda_map * g_map
            )

            optimizer_g.zero_grad(set_to_none=True)
            if not torch.isfinite(g_total):
                raise FloatingPointError(
                    f"Non-finite generator loss at epoch {epoch}, step {global_step}"
                )
            g_total.backward()
            if args.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(generator.parameters(), args.grad_clip)
            optimizer_g.step()
            update_ema(ema_generator, generator, args.ema_decay)

            for key, value in (
                ("d_loss", d_hinge),
                ("d_map", d_map),
                ("r1", r1_penalty),
                ("map_r1", map_r1_penalty),
                ("g_total", g_total),
                ("g_adv", g_adv),
                ("g_map_adv", g_map_adv),
                ("g_feature", g_feature),
                ("g_quantile", g_quantile),
                ("g_cdf", g_cdf),
                ("g_spatial", g_spatial),
                ("g_seam", g_seam),
                ("g_map", g_map),
            ):
                epoch_sums[key] += float(value.detach().item())
            batches += 1
            global_step += 1

        row = {"epoch": float(epoch)}
        row.update({key: value / max(batches, 1) for key, value in epoch_sums.items()})
        row["validation_score"] = float("nan")

        should_evaluate = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        if should_evaluate:
            validation_fake_normalized = generate_normalized_maps(
                ema_generator,
                num_maps=len(val_db),
                local_z_dim=args.z_dim,
                global_z_dim=args.global_z_dim,
                device=device,
                seed=args.eval_seed,
                batch_maps=args.generation_batch_size,
            )
            validation_fake_db = normalizer.inverse(validation_fake_normalized)
            validation_metrics = compute_match_metrics(
                val_db,
                validation_fake_db,
                thresholds_db=thresholds_db,
                seed=args.eval_seed,
            )
            score = composite_score(validation_metrics, score_scales)
            if not np.isfinite(score):
                raise FloatingPointError(
                    f"Non-finite validation score at epoch {epoch}; refusing stale checkpoints"
                )
            validation_metrics["composite_score"] = score
            row["validation_score"] = score
            print(
                f"Epoch {epoch:4d}/{args.epochs}: D={row['d_loss']:.4f}, "
                f"G={row['g_total']:.4f}, val-score={score:.4f}, "
                f"tile-W1={validation_metrics['tile_w1_db']:.3f} dB, "
                f"corr-W1={validation_metrics['within_corr_w1']:.4f}"
            )

            save_checkpoint(
                last_path,
                generator,
                ema_generator,
                discriminator,
                map_discriminator,
                optimizer_g,
                optimizer_d,
                epoch,
                normalizer,
                args,
                validation_metrics,
                score_scales,
                split_record,
            )
            if score < best_score - args.min_delta:
                best_score = score
                best_epoch = epoch
                best_validation_metrics = dict(validation_metrics)
                evaluations_without_improvement = 0
                best_saved_this_run = True
                save_checkpoint(
                    best_path,
                    generator,
                    ema_generator,
                    discriminator,
                    map_discriminator,
                    optimizer_g,
                    optimizer_d,
                    epoch,
                    normalizer,
                    args,
                    validation_metrics,
                    score_scales,
                    split_record,
                )
            else:
                evaluations_without_improvement += 1
                if (
                    epoch >= args.min_epochs
                    and evaluations_without_improvement >= args.patience
                ):
                    print(
                        f"Early stopping: no validation improvement for "
                        f"{evaluations_without_improvement} evaluations."
                    )
                    stop_training = True
        elif epoch % max(1, args.eval_every // 2) == 0:
            print(
                f"Epoch {epoch:4d}/{args.epochs}: D={row['d_loss']:.4f}, "
                f"G={row['g_total']:.4f}"
            )

        history.append(row)
        if stop_training:
            break

    if not best_saved_this_run:
        raise RuntimeError("Training ended without a best checkpoint")
    checkpoint = load_checkpoint(best_path, device)
    ema_generator.load_state_dict(checkpoint["ema_generator"])
    ema_generator.eval()

    test_fake_normalized = generate_normalized_maps(
        ema_generator,
        num_maps=len(test_db),
        local_z_dim=args.z_dim,
        global_z_dim=args.global_z_dim,
        device=device,
        seed=args.eval_seed + 1,
        batch_maps=args.generation_batch_size,
    )
    test_fake_db = normalizer.inverse(test_fake_normalized)
    test_metrics = compute_match_metrics(
        test_db,
        test_fake_db,
        thresholds_db=thresholds_db,
        seed=args.eval_seed + 1,
    )
    test_metrics["composite_score"] = composite_score(test_metrics, score_scales)

    generated_normalized = generate_normalized_maps(
        ema_generator,
        num_maps=args.num_generate,
        local_z_dim=args.z_dim,
        global_z_dim=args.global_z_dim,
        device=device,
        seed=args.generation_seed,
        batch_maps=args.generation_batch_size,
    )
    generated_db = normalizer.inverse(generated_normalized)

    mat_path = output_dir / "synthetic_sinr_maps.mat"
    export_matlab(mat_path, generated_db, normalizer)
    write_history(output_dir / "training_history.csv", history)
    plot_history(history, output_dir / "training_history.png")
    plot_diagnostics(test_db, test_fake_db, test_metrics, output_dir / "test_diagnostics.png")

    results = {
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "normalization": {"mean_db": normalizer.mean, "std_db": normalizer.std},
        "split_sizes": {
            "train": len(train_db),
            "validation": len(val_db),
            "test": len(test_db),
        },
        "outage_thresholds_db": list(thresholds_db),
        "score_weights": dict(SCORE_WEIGHTS),
        "score_scales": score_scales,
        "real_vs_real_baseline": baseline_summary,
        "best_validation_metrics": best_validation_metrics,
        "test_metrics": test_metrics,
        "config": serializable_config(args),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)

    print(f"Best epoch: {best_epoch}; validation score={best_score:.4f}")
    print(
        f"Held-out test: score={test_metrics['composite_score']:.4f}, "
        f"global W1={test_metrics['global_w1_db']:.3f} dB, "
        f"tile W1={test_metrics['tile_w1_db']:.3f} dB, "
        f"seam W1={test_metrics['seam_w1_db']:.3f} dB"
    )
    print(f"Outputs written to: {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a cell-conditioned SNGAN for 60x120 SINR maps."
    )
    parser.add_argument("--data", type=str, default=None, help="Path to the MAT dataset")
    parser.add_argument("--mat-key", type=str, default="sinr_map")
    parser.add_argument("--output-dir", type=str, default="sinr_cell_cgan_outputs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")

    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--min-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8, help="Number of complete maps per batch")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--z-dim", type=int, default=32, help="Independent latent dimensions per cell")
    parser.add_argument(
        "--global-z-dim", type=int, default=8, help="Shared latent dimensions per complete map"
    )
    parser.add_argument("--g-lr", type=float, default=1e-4)
    parser.add_argument("--d-lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.0)
    parser.add_argument("--beta2", type=float, default=0.9)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--r1-gamma", type=float, default=0.5)
    parser.add_argument("--r1-interval", type=int, default=16)

    parser.add_argument("--lambda-feature", type=float, default=0.2)
    parser.add_argument("--lambda-global-adv", type=float, default=0.25)
    parser.add_argument("--lambda-quantile", type=float, default=1.0)
    parser.add_argument("--lambda-cdf", type=float, default=0.5)
    parser.add_argument("--lambda-spatial", type=float, default=0.5)
    parser.add_argument("--lambda-seam", type=float, default=0.5)
    parser.add_argument("--lambda-map", type=float, default=0.25)
    parser.add_argument("--cdf-temperature-db", type=float, default=0.5)
    parser.add_argument(
        "--outage-thresholds",
        type=float,
        nargs="+",
        default=(-15.0, -10.0, -5.0, 0.0, 5.0, 10.0),
    )

    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-seed", type=int, default=20_240)
    parser.add_argument("--baseline-repeats", type=int, default=32)
    parser.add_argument("--patience", type=int, default=12, help="Validation evaluations")
    parser.add_argument("--min-delta", type=float, default=1e-3)
    parser.add_argument("--num-generate", type=int, default=355)
    parser.add_argument("--generation-seed", type=int, default=70_001)
    parser.add_argument("--generation-batch-size", type=int, default=32)
    return parser


def choose_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    return torch.device(value)


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "z_dim": args.z_dim,
        "eval_every": args.eval_every,
        "r1_interval": args.r1_interval,
        "generation_batch_size": args.generation_batch_size,
        "num_generate": args.num_generate,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0,1)")
    if args.cdf_temperature_db <= 0.0:
        raise ValueError("--cdf-temperature-db must be positive")
    if args.global_z_dim < 0:
        raise ValueError("--global-z-dim must be non-negative")
    if args.batch_size < 2:
        raise ValueError("--batch-size must be at least 2 for cross-map seam statistics")
    if args.lambda_global_adv < 0.0:
        raise ValueError("--lambda-global-adv must be non-negative")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)
    device = choose_device(args.device)
    if args.smoke_test:
        run_smoke_test(
            device,
            local_z_dim=args.z_dim,
            global_z_dim=args.global_z_dim,
            seed=args.seed,
        )
        return
    train(args, device)


if __name__ == "__main__":
    main()
