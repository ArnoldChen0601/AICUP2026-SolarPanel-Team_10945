"""Module-crop state classifiers shared by EO and IR: crops, balanced batches, encoders, training and inference.

Records are dicts with ``image_path``, ``points`` (polygon, px) and ``state_target`` (1 = ``crack`` or ``hotspot``).
Logits are learned at the balanced batches' class prior; ``sampled_prior_offset`` shifts them to the true prior.
"""
from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Sampler

from solarpanel.common import palette
from solarpanel.common.data import luma, rasterize_polygon
from solarpanel.common.paths import DINOV2_DIR, configure_torch_pretrained


def seed_everything(seed: int) -> None:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


@lru_cache(maxsize=1024)
def cached_image(path: str) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
    array.setflags(write=False)
    return array


def expanded_bounds(points, width: int, height: int, padding_fraction: float) -> tuple[int, int, int, int]:
    """End-exclusive pixel bounds ``(x0, y0, x1, y1)`` of the polygon's box, padded and clipped to the image."""
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] != 2:
        raise ValueError(f'Invalid polygon shape: {array.shape}')
    minimum, maximum = array.min(axis=0), array.max(axis=0)
    pad_x = max(1.0, float(maximum[0] - minimum[0]) * padding_fraction)
    pad_y = max(1.0, float(maximum[1] - minimum[1]) * padding_fraction)
    x0, y0 = max(0, int(math.floor(minimum[0] - pad_x))), max(0, int(math.floor(minimum[1] - pad_y)))
    x1 = min(width, int(math.ceil(maximum[0] + pad_x)) + 1)
    y1 = min(height, int(math.ceil(maximum[1] + pad_y)) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Polygon produced an empty crop')
    return x0, y0, x1, y1


def resize_pad(tensor: torch.Tensor, size: int) -> torch.Tensor:
    h, w = tensor.shape[-2:]
    scale = min(size / h, size / w)
    nh, nw = max(1, min(size, int(round(h * scale)))), max(1, min(size, int(round(w * scale))))
    resized = F.interpolate(tensor[None], size=(nh, nw), mode='bilinear', align_corners=False)[0]
    out = tensor.new_zeros((tensor.shape[0], size, size))
    oy, ox = (size - nh) // 2, (size - nw) // 2
    out[:, oy:oy + nh, ox:ox + nw] = resized
    return out


def masked_crop(image: np.ndarray, points, size: int, padding_fraction: float = 0.10) -> torch.Tensor:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = expanded_bounds(points, width, height, padding_fraction)
    pixels = image[y0:y1, x0:x1].copy()
    mask = rasterize_polygon([[float(x) - x0, float(y) - y0] for x, y in points], x1 - x0, y1 - y0).astype(bool)
    pixels[~mask] = 0
    return resize_pad(torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0), size)


def short_side(points) -> float:
    p = np.asarray(points, float)
    return float(min(np.ptp(p[:, 0]), np.ptp(p[:, 1])))


def context_crop(image: np.ndarray, points, size: int, *, padding_fraction: float = 0.25,
                 downsample: bool = False, scalar=None) -> torch.Tensor:
    """IR state input: gray, gray zeroed outside the polygon, the polygon mask; ``scalar`` maps RGB to 8-bit values."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = expanded_bounds(points, w, h, padding_fraction)
    region = image[y0:y1, x0:x1]
    gray = torch.from_numpy((luma(region) if scalar is None else scalar(region)).astype(np.float32) / 255.0)
    mask = torch.from_numpy(
        rasterize_polygon([[x - x0, y - y0] for x, y in points], x1 - x0, y1 - y0).astype(np.float32))
    tensor = torch.stack([gray, gray * mask, mask])
    if downsample:
        factor = min(1.0, max(float(torch.empty(()).uniform_(0.1, 1.0)), 6.0 / max(1.0, short_side(points))))
        if factor < 0.999:
            size_hw = (max(1, round(tensor.shape[1] * factor)), max(1, round(tensor.shape[2] * factor)))
            tensor = F.interpolate(tensor[None], size=size_hw, mode='area')[0]
    return resize_pad(tensor, size)


def _flip_rotate(crop: torch.Tensor) -> torch.Tensor:
    if torch.rand(()) < 0.5:
        crop = torch.flip(crop, dims=(2,))
    if torch.rand(()) < 0.5:
        crop = torch.flip(crop, dims=(1,))
    turns = int(torch.randint(0, 4, ()).item())
    if turns:
        crop = torch.rot90(crop, turns, dims=(1, 2))
    return crop


class MaskedCropDataset(Dataset):
    def __init__(self, records: Sequence[dict[str, Any]], *, size: int, padding_fraction: float, train: bool):
        self.records, self.size, self.padding_fraction, self.train = list(records), size, padding_fraction, train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        crop = masked_crop(cached_image(str(record['image_path'])), record['points'], self.size,
                           self.padding_fraction)
        if self.train:
            crop = _flip_rotate(crop)
            brightness = 0.9 + 0.2 * float(torch.rand(()))
            contrast = 0.9 + 0.2 * float(torch.rand(()))
            mean = crop.mean(dim=(1, 2), keepdim=True)
            crop = ((crop - mean) * contrast + mean) * brightness
            crop.clamp_(0.0, 1.0)
        return crop, torch.tensor(float(record.get('state_target', 0)), dtype=torch.float32), index


class ContextCropDataset(Dataset):
    """Pseudo-colour frames are read through the palette active when the dataset is built."""

    def __init__(self, records: Sequence[dict[str, Any]], *, size: int, train: bool, padding_fraction: float = 0.25):
        self.records, self.size, self.train = list(records), size, train
        self.padding_fraction = padding_fraction
        self.palette = palette.active()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        target = float(record['state_target'])
        down = self.train and bool(torch.rand(()) < 0.5)
        scalar = None if self.palette is None else palette.reader(record['image_path'], self.palette)
        crop = context_crop(cached_image(record['image_path']), record['points'], self.size,
                            padding_fraction=self.padding_fraction, downsample=down, scalar=scalar)
        if self.train:
            crop = _flip_rotate(crop)
        return crop, torch.tensor(target), index


def relative_scores(image_ids: Sequence[str], probabilities: Sequence[Sequence[float]],
                    min_modules: int = 8) -> list[float]:
    """Each record's mean-probability logit minus its frame's median; 0 in frames under ``min_modules`` records."""
    mean = np.clip(np.array([sum(p) / len(p) for p in probabilities], dtype=np.float64), 1e-7, 1 - 1e-7)
    logits = np.log(mean / (1 - mean))
    scores = np.zeros(len(logits))
    groups: dict[str, list[int]] = {}
    for i, image_id in enumerate(image_ids):
        groups.setdefault(image_id, []).append(i)
    for members in groups.values():
        if len(members) >= min_modules:
            scores[members] = logits[members] - np.median(logits[members])
    return scores.tolist()


class BalancedStateBatchSampler(Sampler[list[int]]):
    """Batches with a ``positive_fraction`` of target 1, drawn with replacement; identical on every iteration."""

    def __init__(self, targets: torch.Tensor, *, batch_size: int, num_batches: int, seed: int,
                 positive_fraction: float = 0.25):
        self.positive_indices = torch.where(targets == 1)[0]
        self.negative_indices = torch.where(targets == 0)[0]
        if not len(self.positive_indices) or not len(self.negative_indices):
            raise ValueError('Both states are required for balanced batches')
        self.num_batches, self.seed = num_batches, seed
        self.positive_count = max(1, int(round(batch_size * positive_fraction)))
        self.negative_count = batch_size - self.positive_count

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.num_batches):
            positives = self.positive_indices[
                torch.randint(len(self.positive_indices), (self.positive_count,), generator=generator)]
            negatives = self.negative_indices[
                torch.randint(len(self.negative_indices), (self.negative_count,), generator=generator)]
            batch = torch.cat((positives, negatives))
            yield batch[torch.randperm(len(batch), generator=generator)].tolist()

    def __len__(self):
        return self.num_batches


def sampled_prior_offset(true_prior: float, sampled_prior: float) -> float:
    """Offset that turns a logit learned at class prior ``sampled_prior`` into the posterior logit at ``true_prior``."""
    return math.log(true_prior / (1 - true_prior)) - math.log(sampled_prior / (1 - sampled_prior))


class CropStateModel(torch.nn.Module):
    """``body`` with a linear head: ``N x 3 x H x W`` images in [0, 1] to ``N`` logits."""

    def __init__(self, body, *, image_mean, image_std, feature_dim: int, freeze_batch_norm_stats: bool,
                 projection_dim: int | None = None):
        super().__init__()
        self.body, self.feature_dim = body, feature_dim
        self.classifier = torch.nn.Linear(feature_dim, 1)
        # Unused in forward, but kept: strictly loaded checkpoints hold its weights, and building it advances the
        # global torch RNG that workers=0 loaders draw augmentations from.
        self.projection = (
            torch.nn.Sequential(torch.nn.Linear(feature_dim, 512), torch.nn.ReLU(inplace=True),
                                torch.nn.Linear(512, projection_dim))
            if projection_dim is not None else None)
        self.freeze_batch_norm_stats = freeze_batch_norm_stats
        self.register_buffer('image_mean', torch.tensor(image_mean).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor(image_std).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_batch_norm_stats:
            for module in self.body.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def encode(self, images):
        outputs = self.body((images - self.image_mean) / self.image_std)
        # DINOv2's ModelOutput is a mapping too: its last value is pooler_output (the layer-normed CLS token).
        if isinstance(outputs, Mapping):
            features = list(outputs.values())[-1]
        elif isinstance(outputs, torch.Tensor):
            features = outputs
        else:
            features = outputs.pooler_output
        if features.ndim == 4:
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        return features

    def forward(self, images):
        return self.classifier(self.encode(images))[:, 0]


class ResNetFeatureBody(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.stem = torch.nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = model.layer1, model.layer2, model.layer3, model.layer4

    def forward(self, images):
        features = self.layer3(self.layer2(self.layer1(self.stem(images))))
        return {'3': self.layer4(features)}


def build_encoder(kind: str, projection_dim: int | None = None) -> CropStateModel:
    """``'imagenet'``: torchvision ResNet-50 (IR); ``'dinov2'``: DINOv2-small (EO)."""
    if kind == 'imagenet':
        from torchvision.models import ResNet50_Weights, resnet50
        configure_torch_pretrained()
        weights = ResNet50_Weights.IMAGENET1K_V2
        encoder = resnet50(weights=weights)
        return CropStateModel(ResNetFeatureBody(encoder), image_mean=weights.transforms().mean,
                              image_std=weights.transforms().std, feature_dim=encoder.fc.in_features,
                              freeze_batch_norm_stats=True, projection_dim=projection_dim)
    if kind == 'dinov2':
        from transformers import AutoImageProcessor, AutoModel
        processor = AutoImageProcessor.from_pretrained(DINOV2_DIR, local_files_only=True)
        encoder = AutoModel.from_pretrained(DINOV2_DIR, local_files_only=True)
        # Frozen: at 224 px they are bicubically interpolated, an op whose CUDA backward is nondeterministic.
        encoder.embeddings.position_embeddings.requires_grad_(False)
        return CropStateModel(encoder, image_mean=processor.image_mean, image_std=processor.image_std,
                              feature_dim=int(encoder.config.hidden_size), freeze_batch_norm_stats=False,
                              projection_dim=projection_dim)
    raise ValueError(f'Unknown encoder {kind!r}')


def train_state_model(model: CropStateModel, loader: Iterable, *, steps: int, accumulation: int,
                      encoder_learning_rate: float, head_learning_rate: float, weight_decay: float,
                      warmup_steps: int, amp_dtype=torch.float16, log_every: int = 250) -> list[dict[str, Any]]:
    """Train ``model`` in place on CUDA for ``steps`` completed optimizer updates; returns the loss history."""
    device = torch.device('cuda')
    model.to(device).train()
    head_parameters = (list(model.classifier.parameters())
                       + (list(model.projection.parameters()) if model.projection is not None else []))
    optimizer = torch.optim.AdamW([{'params': model.body.parameters(), 'lr': encoder_learning_rate},
                                   {'params': head_parameters, 'lr': head_learning_rate}], weight_decay=weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_dtype == torch.float16)
    optimizer.zero_grad(set_to_none=True)
    history, losses, step, micro = [], [], 0, 0
    iterator, started = iter(loader), time.time()
    while step < steps:
        try:
            images, targets, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, targets, _ = next(iterator)
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=amp_dtype):
            loss = F.binary_cross_entropy_with_logits(model.classifier(model.encode(images))[:, 0], targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss: {loss}')
        scaler.scale(loss / accumulation).backward()
        losses.append(float(loss.detach()))
        micro += 1
        if micro % accumulation:
            continue
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        nxt = step + 1
        factor = nxt / max(1, warmup_steps) if nxt <= warmup_steps else \
            0.5 * (1 + math.cos(math.pi * min(1.0, (nxt - warmup_steps) / max(1, steps - warmup_steps))))
        optimizer.param_groups[0]['lr'] = encoder_learning_rate * factor
        optimizer.param_groups[1]['lr'] = head_learning_rate * factor
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() < previous_scale:
            continue  # a lower scale means the scaler skipped the update (inf or NaN gradients)
        step += 1
        if step == 1 or step % log_every == 0 or step == steps:
            history.append({'step': step, 'loss': float(np.mean(losses)), 'elapsed_seconds': time.time() - started})
            losses.clear()
    return history


def predict_logits(model: CropStateModel, loader: Iterable, record_count: int, amp_dtype=torch.float16) -> torch.Tensor:
    """``record_count`` float32 logits on the CPU, each at its item's index; the loader must yield every index."""
    device = torch.device('cuda')
    model.to(device).eval()
    logits = torch.empty(record_count, dtype=torch.float32)
    with torch.inference_mode():
        for images, _, indices in loader:
            with torch.amp.autocast('cuda', dtype=amp_dtype):
                logits[indices.long()] = model(images.to(device, non_blocking=True)).float().cpu()
    return logits
