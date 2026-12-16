"""Palette index of pseudo-colour IR frames: an 8-bit palette position per pixel, read instead of luma.

The palette is an RGB curve: black, then the smoothed per-channel median colours of equal-count luminance bins. A
pixel's index is the arc length along it, scaled to 0-255, at the curve point nearest its colour cell's centre.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
from PIL import Image


METHOD = 'rgb_arc'
BINS, PER_IMAGE, SEED = 512, 4000, 0  # luminance bins, max sampled pixels per frame, sampling seed
ESTIMATION_FLOOR = 40  # pixels with R+G+B <= this do not enter the curve estimate
BACKGROUND_SUM = 30  # pixels with R+G+B <= this are masked background: index 0
CELLS = 64  # lookup-table cells per RGB channel (4 levels each)


def is_gray(rgb: np.ndarray) -> bool:
    return bool((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())


_FLAGS: dict[str, bool] = {}


def is_pseudo_colour(path) -> bool:
    key = str(path)
    if key not in _FLAGS:
        with Image.open(key) as image:
            _FLAGS[key] = not is_gray(np.asarray(image.convert('RGB')))
    return _FLAGS[key]


def estimate_curve(paths: Iterable, *, bins: int = BINS, per_image: int = PER_IMAGE, seed: int = SEED):
    """``(curve, arc, frames)`` fitted on the pseudo-colour frames among ``paths``; ``None`` when there are none."""
    rng = np.random.default_rng(seed)
    samples, frames = [], 0
    for path in sorted(str(p) for p in paths):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('RGB')).reshape(-1, 3).astype(np.float32)
        _FLAGS[path] = not is_gray(pixels.reshape(1, -1, 3))
        if _FLAGS[path]:
            pixels = pixels[pixels.sum(1) > ESTIMATION_FLOOR]
            samples.append(pixels[rng.choice(len(pixels), min(len(pixels), per_image), replace=False)])
            frames += 1
    if not samples:
        return None
    colours = np.concatenate(samples)
    if len(colours) < bins:
        raise ValueError(f'Only {len(colours)} pseudo-colour pixels: too few to estimate a {bins}-point palette curve')
    luminance = 0.299 * colours[:, 0] + 0.587 * colours[:, 1] + 0.114 * colours[:, 2]
    colours = colours[np.argsort(luminance)]
    edges = np.linspace(0, len(colours), bins + 1).astype(int)
    curve = np.stack([np.median(colours[a:b], axis=0) for a, b in zip(edges[:-1], edges[1:])])
    padded = np.pad(curve, ((4, 4), (0, 0)), mode='edge')
    curve = np.stack([np.convolve(padded[:, k], np.ones(9) / 9, mode='valid') for k in range(3)], axis=1)
    curve = np.vstack([[0.0, 0.0, 0.0], curve])  # index 0: black, the coldest end
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    return curve, arc / arc[-1] * 255.0, frames


def _lookup(curve: np.ndarray, values: np.ndarray, cells: int = CELLS) -> np.ndarray:
    step = 256 // cells
    centres = (np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing='ij'), -1).reshape(-1, 3) * step
               + step / 2).astype(np.float32)
    table = np.empty(len(centres), np.float32)
    points = curve.astype(np.float32)
    for start in range(0, len(centres), 16384):
        distance = ((centres[start:start + 16384, None, :] - points[None]) ** 2).sum(-1)
        table[start:start + 16384] = values[distance.argmin(1)]
    return table.reshape(cells, cells, cells)


class Palette:
    def __init__(self, curve: np.ndarray, values: np.ndarray, frames: int = 0):
        self.curve, self.values = np.asarray(curve, np.float64), np.asarray(values, np.float64)
        self.method, self.frames = METHOD, int(frames)
        self.lut = _lookup(self.curve, self.values)

    @classmethod
    def fit(cls, paths: Iterable) -> 'Palette | None':
        estimate = estimate_curve(paths)
        if estimate is None:
            return None
        curve, arc, frames = estimate
        return cls(curve, arc, frames)

    def index(self, rgb: np.ndarray) -> np.ndarray:
        rgb = rgb.astype(np.int32)
        cell = (rgb * self.lut.shape[0]) // 256
        out = self.lut[cell[..., 0], cell[..., 1], cell[..., 2]].astype(np.float32)
        out[rgb.sum(-1) <= BACKGROUND_SUM] = 0.0
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def digest(self) -> str:
        h = hashlib.sha256(self.method.encode())
        for array in (self.curve, self.values, self.lut):
            h.update(np.ascontiguousarray(array).tobytes())
        return h.hexdigest()

    def describe(self) -> dict:
        return dict(method=self.method, frames=self.frames, curve_points=int(len(self.curve)), sha256=self.digest())


_ACTIVE: Palette | None = None


def active() -> Palette | None:
    """The active palette, or ``None``: pseudo-colour frames are then read as luma."""
    return _ACTIVE


@contextmanager
def activate(palette: Palette | None) -> Iterator[Palette | None]:
    global _ACTIVE
    previous, _ACTIVE = _ACTIVE, palette
    try:
        yield palette
    finally:
        _ACTIVE = previous


def reader(path, palette: Palette | None) -> Callable[[np.ndarray], np.ndarray] | None:
    """``palette.index`` for pseudo-colour frame ``path``, or ``None`` (read as luma) for a gray frame or no palette."""
    if palette is None or not is_pseudo_colour(path):
        return None
    return palette.index


def frame_scalar(rgb: np.ndarray, palette: Palette | None) -> np.ndarray | None:
    """Palette index of a decoded frame, or ``None`` (read as luma) for a gray frame or no palette."""
    if palette is None or is_gray(rgb):
        return None
    return palette.index(rgb)


def frame_paths(image_dir: Path | str) -> list[Path]:
    return sorted(Path(image_dir).glob('*.jpg'), key=str)
