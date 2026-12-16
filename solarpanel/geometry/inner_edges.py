"""Inner-edge refinement: moves quadrilateral edges that face another module, where the mask shows no boundary.
A ridge model on edge features gives one outward offset per edge, ``StripNet`` (a CNN on a 6-channel strip) the
offsets of its two end points; ``train_all`` trains one network per modality and the EO ensemble."""
from __future__ import annotations

import functools
import gzip
import hashlib
import json
import multiprocessing
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from solarpanel.common import palette
from solarpanel.common.data import luma
from solarpanel.geometry import polygons as geometry_polygons


MODEL_FILE = Path(__file__).resolve().parents[1] / 'assets/edge_refinement.json'  # ridge model of each modality

# An edge faces another polygon when at least FACING_FRACTION of 9 outward rays reach one within min(FACING_DEPTH px,
# FACING_SHORT_SIDE x the short side of the edge's polygon); edges shorter than FACING_MIN_LENGTH px never do.
FACING_FRACTION, FACING_DEPTH, FACING_SHORT_SIDE, FACING_MIN_LENGTH = 0.6, 8.0, 0.25, 3.0
# Luma profiles across an edge: half width (px), step (px) and number of lines over the middle 84 % of the edge.
PROFILE_HALF_WIDTH, PROFILE_STEP, PROFILE_LINES = 6.0, 0.5, 17
FEATURE_OFFSET_CLIP = 6.0  # px; clip of the contour and mask-refinement offsets in the features
MAX_VERTEX_MOVE = 10.0  # px
AREA_RATIO = (0.8, 1.25)
END_FRACTIONS = (0.08, 0.92)  # the two points of an edge whose offsets the CNN predicts, as fractions from its start

# Order of the ``edge_features`` vector; must equal ``feature_names`` in MODEL_FILE.
GEOMETRY_FEATURES = ['log_length', 'log_short_side', 'normal_x', 'normal_y', 'contour_offset', 'mask_refinement_shift',
                     'pixel_edge_offset']
PROFILE_FEATURES = ([f'{kind}_{j}' for kind in ('median', 'mean', 'std', 'gradient', 'curvature') for j in range(25)]
                    + ['mean_luma', 'profile_scale', 'darkest_offset', 'brightest_offset', 'steepest_offset',
                       'sharpest_offset', 'gradient_centroid', 'curvature_centroid'])
FEATURE_NAMES = GEOMETRY_FEATURES + PROFILE_FEATURES

FC_OUTPUT_LABELS: tuple[str, ...] = ('solar_panel', 'hotspot')

SEED = 20261106
EPOCHS, BATCH, LEARNING_RATE, WEIGHT_DECAY, PCT_START = 30, 256, 2e-3, 1e-4, 0.15
TARGET_CLIP, BETA = 8.0, 1.0  # px: samples with an end-point offset beyond +-TARGET_CLIP are dropped; Smooth-L1 beta
WIDTH, DROPOUT = (32, 48, 64, 96), 0.2
# EO ensemble, one member per seed, read for EO frames paired with a gray or a pseudo-colour IR frame.
GRAY_EO_SEEDS = (20261106, 20261107, 20261108, 20261109, 20261110)
GRAY_EO_EPOCHS = 20
GRAY_EO_WIDTH = (64, 96, 128, 192)
# Strip grid: ALONG samples between the END_FRACTIONS points, ACROSS = len(US) samples over +-HALF_WIDTH px at STEP px.
ALONG, ACROSS, HALF_WIDTH, STEP = 16, 33, 8.0, 0.5
OFFSET_CLIP = 4.0  # px; CNN end-point offsets are clipped to +-OFFSET_CLIP
# Rows of every forward pass (last chunk padded), so a strip's output does not depend on how many strips its image has.
EVAL_BATCH = 256

STARTS_FILE = Path(__file__).resolve().parents[1] / 'assets/edge_cnn_starts.json.gz'
STARTS_FORMAT = 1
US = np.arange(-HALF_WIDTH, HALF_WIDTH + 1e-9, STEP)  # strip offsets across the edge, px along the outward normal

_ACTIVE: dict[str, nn.Module] = {}
_ACTIVE_GRAY: list[nn.Module] = []  # EO ensemble members in GRAY_EO_SEEDS order, set by ``activate``


@lru_cache(maxsize=None)
def load_model(modality: str) -> dict:
    payload = json.loads(MODEL_FILE.read_text(encoding='utf-8'))
    if payload['feature_names'] != FEATURE_NAMES:
        raise ValueError(f'{MODEL_FILE.name} was fitted for other features than this module computes')
    model = payload['models'][modality]
    return {'mean': np.asarray(model['mean'], float), 'std': np.asarray(model['std'], float),
            'coef': np.asarray(model['coef'], float), 'intercept': float(model['intercept']),
            'clip': float(payload['clip'])}


def ridge_predict(model: dict, features: np.ndarray) -> np.ndarray:
    """Outward offset (px) of each edge from its feature row."""
    z = (features.astype(float) - model['mean']) / model['std']
    return np.clip(z @ model['coef'] + model['intercept'], -model['clip'], model['clip'])


def facing_fraction(p: np.ndarray, i: int, polygons: list[np.ndarray], own: int, lows: np.ndarray,
                    highs: np.ndarray) -> float:
    """Fraction of the 9 outward rays from edge ``i`` of ``p`` that reach a polygon other than ``polygons[own]``."""
    a, b, _, n, length = geometry_polygons.edge_frame(p, i)
    depth = min(FACING_DEPTH, FACING_SHORT_SIDE * geometry_polygons.rect_short_side(p))
    if length < FACING_MIN_LENGTH or depth < 0.5:
        return 0.
    u = np.arange(0.5, depth + 1e-9, 0.5)
    s = a + np.linspace(0.15, 0.85, 9)[:, None] * (b - a)
    points = (s[:, None] + u[None, :, None] * n).reshape(-1, 2)
    near = np.flatnonzero(np.all(highs >= points.min(0), 1) & np.all(lows <= points.max(0), 1))
    hit = np.zeros(len(points), bool)
    for j in near:
        if j != own:
            hit |= geometry_polygons.points_in_polygon(points, polygons[j])
    return float(hit.reshape(9, -1).any(1).mean())


def load_gray(path) -> np.ndarray:
    with Image.open(path) as image:
        return luma(np.asarray(image.convert('RGB'))).astype(np.float32)


def align(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    variants = [np.roll(v, j, axis=0) for v in (q, q[::-1]) for j in range(4)]
    return min(variants, key=lambda v: float(((p - v) ** 2).sum()))


def _profiles(gray: np.ndarray, p: np.ndarray, i: int):
    a, b, _, n, _ = geometry_polygons.edge_frame(p, i)
    u = np.arange(-PROFILE_HALF_WIDTH, PROFILE_HALF_WIDTH + 1e-9, PROFILE_STEP)
    s = a + np.linspace(0.08, 0.92, PROFILE_LINES)[:, None] * (b - a)
    points = s[:, None] + u[None, :, None] * n
    height, width = gray.shape
    inside = bool((points[..., 0] >= 0).all() and (points[..., 0] <= width - 1).all()
                  and (points[..., 1] >= 0).all() and (points[..., 1] <= height - 1).all())
    values = cv2.remap(gray, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    return values.astype(float), u, inside


def edge_features(gray: np.ndarray, p: np.ndarray, i: int, contour: np.ndarray, pre: np.ndarray):
    """(``FEATURE_NAMES`` vector of edge ``i`` of ``p``, whether its luma profile lies inside the image)."""
    a, b, _, n, length = geometry_polygons.edge_frame(p, i)
    middles = (p + np.roll(p, -1, 0)) / 2
    normals = np.array([geometry_polygons.edge_frame(p, j)[3] for j in range(4)])
    signed = np.einsum('nkj,kj->nk', contour[:, None] - middles, normals)
    own = signed[abs(signed).argmin(1) == i, i]
    contour_offset = -float(np.median(own)) if len(own) else 0.
    before = align(p, pre) if len(pre) == 4 else p
    shift = float(n @ ((a + b - before[i] - before[(i + 1) % 4]) / 2))
    scalars = np.array([np.log1p(length), np.log1p(geometry_polygons.rect_short_side(p)), *n,
                        np.clip(contour_offset, -FEATURE_OFFSET_CLIP, FEATURE_OFFSET_CLIP),
                        np.clip(shift, -FEATURE_OFFSET_CLIP, FEATURE_OFFSET_CLIP), geometry_polygons.PIXEL_EDGE_OFFSET])
    values, u, inside = _profiles(gray, p, i)
    median, mean, std = np.median(values, 0), np.mean(values, 0), np.std(values, 0)
    centre, scale = float(np.mean(values)), max(4., float(np.std(values)))
    profile = (median - centre) / scale
    gradient = np.gradient(profile, PROFILE_STEP)
    curvature = np.gradient(gradient, PROFILE_STEP)
    g, c = abs(gradient), abs(curvature)
    extra = [centre / 255., np.log1p(scale), u[median.argmin()], u[median.argmax()], u[g.argmax()], u[c.argmax()],
             float(g @ u / max(g.sum(), 1e-9)), float(c @ u / max(c.sum(), 1e-9))]
    x = np.r_[scalars, profile, (mean - centre) / scale, std / scale, gradient, curvature, extra]
    assert len(x) == len(FEATURE_NAMES) and np.isfinite(x).all()
    return x.astype(np.float32), inside


def move_edges(p: np.ndarray, offsets: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Quadrilateral with its edges moved along their outward normals by ``offsets`` (px; (4,) per edge or (4, 2) per
    ``END_FRACTIONS`` point), or None when nothing moves or a guard fails; ``size`` is (width, height)."""
    offsets = np.asarray(offsets, float)
    if not np.any(offsets):
        return None
    lines = []
    for j in range(4):
        a, b, t, n, _ = geometry_polygons.edge_frame(p, j)
        if offsets.ndim == 1:
            lines.append((a + float(offsets[j]) * n, t))
        elif not np.any(offsets[j]):
            lines.append((a, t))
        else:
            start, end = (a + f * (b - a) + d * n for f, d in zip(END_FRACTIONS, offsets[j]))
            lines.append((start, (end - start) / max(float(np.linalg.norm(end - start)), 1e-12)))
    corners = [geometry_polygons.line_intersection(lines[j - 1], lines[j]) for j in range(4)]
    if any(v is None for v in corners):
        return None
    q = np.asarray(corners)
    ratio = geometry_polygons.shoelace_area(q) / max(geometry_polygons.shoelace_area(p), 1e-9)
    if (not geometry_polygons.is_convex(q) or not AREA_RATIO[0] <= ratio <= AREA_RATIO[1]
            or np.linalg.norm(q - p, axis=1).max() > MAX_VERTEX_MOVE or (q < 0).any() or (q > np.asarray(size)).any()):
        return None
    return q


def refine_image(path, modality: str, polygons, pre, contours, mask: np.ndarray, ends=None) -> list[np.ndarray | None]:
    """Rebuilt vertices (4 x 2) of each polygon of one image or None; ``pre``: the polygons before mask refinement."""
    polygons = [np.asarray(p, float) for p in polygons]
    params = {k: geometry_polygons.MASK_REFINEMENT_PARAMS[modality][k] for k in ('d', 'w', 'theta')}
    lows, highs = np.array([p.min(0) for p in polygons]), np.array([p.max(0) for p in polygons])
    gray, edges, features = None, [], []
    for k, p in enumerate(polygons):
        if not geometry_polygons.is_convex_quad(p):
            continue
        for i in range(4):
            if (facing_fraction(p, i, polygons, k, lows, highs) < FACING_FRACTION
                    or geometry_polygons.is_outer_edge(p, i, mask, **params)):
                continue
            if gray is None:
                gray = load_gray(path)
            if contours[k] is None:
                raise ValueError('Edge refinement needs the YOLO contour of each convex quadrilateral '
                                 '(solarpanel.submission.assemble)')
            # The CNN path computes the profile only to select the same edges as the ridge path.
            x, inside = (edge_features(gray, p, i, np.asarray(contours[k], float), np.asarray(pre[k], float))
                         if ends is None else (None, _profiles(gray, p, i)[2]))
            if inside:
                edges.append((k, i))
                features.append(x)
    refined: list[np.ndarray | None] = [None] * len(polygons)
    if not edges:
        return refined
    offsets = ridge_predict(load_model(modality), np.stack(features)) if ends is None else ends(edges, polygons, mask)
    size = (mask.shape[1], mask.shape[0])
    moves: dict[int, np.ndarray] = {}
    for (k, i), offset in zip(edges, offsets):
        moves.setdefault(k, np.zeros(4) if ends is None else np.zeros((4, 2)))[i] = offset
    for k, move in moves.items():
        refined[k] = move_edges(polygons[k], move, size)
    return refined


@contextmanager
def deterministic(seed: int | None = None):
    # Effective only if set before the process's first CUDA work, as ``pipeline.main`` does; it stays set after exit.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
                torch.backends.cuda.matmul.allow_tf32)
    states = None
    if seed is not None:
        states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                  torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
         torch.backends.cuda.matmul.allow_tf32) = previous[2:]
        if states is not None:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            if states[3] is not None:
                torch.cuda.set_rng_state_all(states[3])


def log_line(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


@contextmanager
def single_threaded_opencv():
    """One OpenCV thread inside the block, inherited by forked workers: OpenCV's thread pool does not survive fork()."""
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)


def modalities() -> tuple[str, ...]:
    return ('EO', 'IR')


def settings(work: Path | None = None) -> dict[str, Any]:
    """Edge CNN settings for the run report; with ``work``, also the provenance (``.json``) of each stored network."""
    options = {'strata': ['EO', 'EO_gray', 'EO_fc', 'gray', 'FC'], 'offset_clip_px': OFFSET_CLIP, 'seed': SEED,
               'epochs': EPOCHS, 'batch': BATCH, 'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY,
               'asset': STARTS_FILE.name,
               'gray_eo_reader': {'seeds': list(GRAY_EO_SEEDS), 'epochs': GRAY_EO_EPOCHS, 'width': list(GRAY_EO_WIDTH)}}
    if work is not None:
        options['weights'] = {m: json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))
                              for m, p in weight_files(work).items()}
    return options


def weight_files(work: Path) -> dict[str, Path]:
    files = {m: Path(work) / 'edge_cnn' / f'{m}.pt' for m in modalities()}
    files.update({gray_key(seed): Path(work) / 'edge_cnn' / f'{gray_key(seed)}.pt' for seed in GRAY_EO_SEEDS})
    return files


EO_ENSEMBLE_STRATA = ('EO_gray', 'EO_fc')


def gray_key(seed: int) -> str:
    return f'EO_gray_{seed}'


def normalized_ring(points) -> np.ndarray:
    """Annotation ring as the evaluation reads it: rectangle for 2 points, no consecutive repeats, shoelace area > 0."""
    p = np.asarray(points, float)
    if len(p) == 2:
        lo, hi = p.min(0), p.max(0)
        p = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    if len(p) > 1 and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if len(p) > 1:
        p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if float((p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum() / 2) < 0:
        p = p[::-1]
    return p


def alignments(q: np.ndarray) -> list[np.ndarray]:
    """``STARTS_FILE`` samples index this list for each ``normalized_ring``, so the output order of both is fixed."""
    return [np.roll(v, j, axis=0) for v in (q, q[::-1]) for j in range(4)]


def end_offsets(p: np.ndarray, i: int, aligned: np.ndarray) -> np.ndarray | None:
    """Moves (px) along edge ``i``'s outward normal that put its ``END_FRACTIONS`` points on its line in ``aligned``."""
    a, b, _, n, _ = geometry_polygons.edge_frame(p, i)
    ga, _, _, ng, _ = geometry_polygons.edge_frame(aligned, i)
    cosine = float(ng @ n)
    if cosine < 0.9:
        return None
    ends = a + np.array(END_FRACTIONS)[:, None] * (b - a)
    return ((ga - ends) @ ng / cosine).astype(np.float32)


def perturbed_quad(aligned: np.ndarray, i: int, shift: float, angle: float) -> np.ndarray | None:
    """``aligned`` with edge ``i`` shifted ``shift`` px outward, then turned ``angle`` rad about its new midpoint."""
    a, b, t, n, length = geometry_polygons.edge_frame(aligned, i)
    c, s = np.cos(angle), np.sin(angle)
    t2 = np.array([c * t[0] - s * t[1], s * t[0] + c * t[1]])
    start = (a + b) / 2 + shift * n - t2 * length / 2
    lines = []
    for q in range(4):
        aq, _, tq, _, _ = geometry_polygons.edge_frame(aligned, q)
        lines.append((start, t2) if q == i else (aq, tq))
    corners = [geometry_polygons.line_intersection(lines[q - 1], lines[q]) for q in range(4)]
    if any(v is None for v in corners):
        return None
    out = np.asarray(corners)
    return out if geometry_polygons.is_convex(out) else None


def strip(image: np.ndarray, mask: np.ndarray, p: np.ndarray, i: int, polygons: Sequence[np.ndarray],
          lows: np.ndarray, highs: np.ndarray, skip: int | None = None) -> np.ndarray:
    """(6, ``ALONG``, ``ACROSS``) uint8 strip of edge ``i`` of ``p``, columns at ``US``: the 3 image channels, then
    0/255 masks of the non-black pixels, of ``p`` and of every polygon except ``polygons[skip]``."""
    a, b, _, n, _ = geometry_polygons.edge_frame(p, i)
    s = a + np.linspace(*END_FRACTIONS, ALONG)[:, None] * (b - a)
    points = s[:, None] + US[None, :, None] * n
    height, width = mask.shape
    channels = cv2.remap(image, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    ix, iy = np.rint(points[..., 0]).astype(int), np.rint(points[..., 1]).astype(int)
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    non_black = np.where(inside, mask[np.clip(iy, 0, height - 1), np.clip(ix, 0, width - 1)], False)
    flat = points.reshape(-1, 2)
    own = geometry_polygons.points_in_polygon(flat, p).reshape(ALONG, ACROSS)
    others = np.zeros(len(flat), bool)
    for q in np.flatnonzero(np.all(highs >= flat.min(0), 1) & np.all(lows <= flat.max(0), 1)):
        if q != skip:
            others |= geometry_polygons.points_in_polygon(flat, polygons[q])
    return np.concatenate([channels.transpose(2, 0, 1), non_black[None] * 255, own[None] * 255,
                           others.reshape(ALONG, ACROSS)[None] * 255]).astype(np.uint8)


def read_image(path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f'cannot read {path}')
    return image


class StripNet(nn.Module):
    """CNN from prepared strips (N x 6 x ``ALONG`` x ``ACROSS``) to the two end-point offsets (N x 2, px, outward)."""

    def __init__(self, width: Sequence[int] | None = None):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        w = WIDTH if width is None else tuple(width)
        self.features = nn.Sequential(block(6, w[0]), block(w[0], w[1]), nn.MaxPool2d((1, 2)), block(w[1], w[2]),
                                      block(w[2], w[2]), nn.MaxPool2d(2), block(w[2], w[3]))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(w[3] * (ALONG // 2) * ((ACROSS - 1) // 4), 128),
                                  nn.ReLU(inplace=True), nn.Dropout(DROPOUT), nn.Linear(128, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def prepare(strips: torch.Tensor) -> torch.Tensor:
    x = strips.float()
    image = x[:, :3]
    mean, std = image.mean((2, 3), keepdim=True), image.std((2, 3), keepdim=True).clamp_min(4.)
    return torch.cat([(image - mean) / std, x[:, 3:] / 255.], 1)


@functools.lru_cache(maxsize=None)
def _read_starts(path: str) -> dict[str, Any]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)
    if payload['format'] != STARTS_FORMAT:
        raise ValueError(f'{Path(path).name} was written for another format than this module reads')
    return payload


def load_starts(path: Path | None = None) -> dict[str, Any]:
    """``STARTS_FILE`` (or ``path``), cached: ``real[modality]`` lists Training images with out-of-fold detector
    ``polygons`` and, for their inner ``edges``, the end-point offsets (px) to the matched annotation's edge line;
    ``synthetic[modality]`` lists Training images with the perturbation ``samples`` of their annotated inner edges."""
    return _read_starts(str(STARTS_FILE if path is None else path))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def _real_strips(view: Path, modality: str, image: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    path = Path(view) / 'train' / modality / 'image' / f'train_{image["scene"]}.jpg'
    picture = read_image(path)
    mask = picture.max(2) > geometry_polygons.MASK_REFINEMENT_PARAMS[modality]['T']
    polygons = [np.asarray(p, float).reshape(-1, 2) for p in image['polygons']]
    lows, highs = np.array([p.min(0) for p in polygons]), np.array([p.max(0) for p in polygons])
    edges = [e for e in image['edges'] if np.all(np.abs(e[2:]) <= TARGET_CLIP)]
    strips = [strip(picture, mask, polygons[k], i, polygons, lows, highs, skip=k) for k, i, *_ in edges]
    return (np.array(strips, np.uint8).reshape(-1, 6, ALONG, ACROSS),
            np.array([e[2:] for e in edges], np.float32).reshape(-1, 2))


def _synthetic_strips(view: Path, modality: str, image: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    stem = f'train_{image["scene"]}'
    picture = read_image(Path(view) / 'train' / modality / 'image' / f'{stem}.jpg')
    mask = picture.max(2) > geometry_polygons.MASK_REFINEMENT_PARAMS[modality]['T']
    shapes = json.loads(
        (Path(view) / 'train' / modality / 'label' / f'{stem}.json').read_text(encoding='utf-8'))['shapes']
    rings = [normalized_ring(s['points']) for s in shapes]
    lows, highs = np.array([r.min(0) for r in rings]), np.array([r.max(0) for r in rings])
    strips, targets = [], []
    for index, alignment, i, shift, angle in image['samples']:
        aligned = alignments(rings[index])[alignment]
        q = perturbed_quad(aligned, i, shift, angle)
        t = None if q is None else end_offsets(q, i, aligned)
        if t is None or not np.all(np.abs(t) <= TARGET_CLIP):
            continue
        strips.append(strip(picture, mask, q, i, rings, lows, highs, skip=index))
        targets.append(t)
    return np.array(strips, np.uint8).reshape(-1, 6, ALONG, ACROSS), np.array(targets, np.float32).reshape(-1, 2)


def training_arrays(view: Path, modality: str, asset: Mapping[str, Any] | None = None,
                    workers: int = 1) -> dict[str, np.ndarray]:
    """Real and synthetic strips of one modality with their end-point offsets; independent of ``workers``."""
    asset = load_starts() if asset is None else asset
    out = {}
    with single_threaded_opencv(), ProcessPoolExecutor(max_workers=workers,
                                                       mp_context=multiprocessing.get_context('fork')) as pool:
        for name, function in (('real', _real_strips), ('synthetic', _synthetic_strips)):
            parts = list(pool.map(functools.partial(function, Path(view), modality), asset[name][modality],
                                  chunksize=8))
            out[name] = np.concatenate([x for x, _ in parts])
            out[name + '_target'] = np.concatenate([y for _, y in parts])
    return out


def signature(modality: str, asset_sha256: str, *, seed: int | None = None, epochs: int | None = None,
              width: Sequence[int] | None = None) -> dict[str, Any]:
    """Settings that determine one network's weights besides the Training images and the software; stored with them."""
    seed, epochs, width = (SEED if seed is None else seed, EPOCHS if epochs is None else epochs,
                           WIDTH if width is None else width)
    return {'modality': modality, 'asset_sha256': asset_sha256, 'seed': seed, 'epochs': epochs, 'batch': BATCH,
            'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY, 'pct_start': PCT_START,
            'target_clip': TARGET_CLIP, 'beta': BETA, 'width': list(width), 'dropout': DROPOUT}


def fit(arrays: Mapping[str, np.ndarray], modality: str, output: Path, *, asset_sha256: str = '',
        device: str | None = None, log=log_line,
        seed: int | None = None, epochs: int | None = None, width: Sequence[int] | None = None) -> Path:
    """Train one network on ``arrays``, written atomically to ``output`` with its provenance beside it (``.json``)."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    real, target, synthetic, synthetic_target = (
        torch.from_numpy(arrays[k]).to(device) for k in ('real', 'real_target', 'synthetic', 'synthetic_target'))
    n_real = len(real)
    log(f'edge CNN {modality}: {n_real} real and {len(synthetic)} synthetic strips')
    started = time.time()
    seed, epochs = SEED if seed is None else seed, EPOCHS if epochs is None else epochs
    with deterministic(seed):
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        net = StripNet(width).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        # An epoch has every real strip and as many synthetic strips, drawn with replacement.
        steps = epochs * ((2 * n_real + BATCH - 1) // BATCH)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LEARNING_RATE, total_steps=steps,
                                                        pct_start=PCT_START)
        history = []
        for epoch in range(epochs):
            net.train()
            draw = torch.randint(0, len(synthetic), (n_real,), device=device, generator=generator)
            x_all, y_all = torch.cat([real, synthetic[draw]]), torch.cat([target, synthetic_target[draw]])
            order = torch.randperm(len(x_all), device=device, generator=generator)
            total = 0.
            for start in range(0, len(x_all), BATCH):
                index = order[start:start + BATCH]
                x, y = prepare(x_all[index]), y_all[index]
                # Reversing a strip along the edge swaps its two end-point offsets.
                flip = torch.rand(len(index), device=device, generator=generator) < 0.5
                x, y = torch.where(flip[:, None, None, None], x.flip(2), x), torch.where(flip[:, None], y.flip(1), y)
                loss = F.smooth_l1_loss(net(x), y, beta=BETA)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += float(loss) * len(index)
            history.append(total / len(x_all))
            log(f'edge CNN {modality}: epoch {epoch + 1}/{epochs} loss {history[-1]:.4f} {time.time() - started:.0f} s')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sig = signature(modality, asset_sha256, seed=seed, epochs=epochs, width=width)
    # ``train`` never retrains over an existing output, so a crash must not leave a partial file there.
    partial = output.with_name(output.name + '.partial')
    torch.save({'model': {k: v.cpu() for k, v in net.state_dict().items()}, 'signature': sig}, partial)
    partial.replace(output)
    provenance = {'modality': modality, 'weights_sha256': sha256(output), 'signature': sig, 'real_samples': n_real,
                  'synthetic_samples': len(synthetic), 'final_loss': history[-1], 'torch': torch.__version__,
                  'device': torch.cuda.get_device_name(0) if device == 'cuda' else device}
    output.with_suffix('.json').write_text(json.dumps(provenance, indent=1), encoding='utf-8')
    log(f'edge CNN {modality}: trained in {time.time() - started:.0f} s -> {output.name} '
        f'(sha256 {provenance["weights_sha256"][:12]})')
    return output


def train(view: Path, output: Path, modality: str, *, workers: int = 1, log=log_line,
          arrays: Mapping[str, np.ndarray] | None = None, seed: int | None = None, epochs: int | None = None,
          width: Sequence[int] | None = None) -> Path:
    output = Path(output)
    asset_sha = sha256(STARTS_FILE)
    if output.exists():
        stored = torch.load(output, map_location='cpu', weights_only=True).get('signature')
        if stored != signature(modality, asset_sha, seed=seed, epochs=epochs, width=width):
            raise ValueError(f'{output} was trained for another asset, seed or settings than the current ones')
        return output
    if arrays is None:
        arrays = training_arrays(view, modality, workers=workers)
    return fit(arrays, modality, output, asset_sha256=asset_sha, log=log, seed=seed, epochs=epochs, width=width)


def train_all(view: Path, work: Path, *, workers: int | None = None) -> dict[str, Path]:
    """Train every network of ``weight_files`` under ``<work>/edge_cnn``, reusing stored ones; their paths by key."""
    workers = min(12, os.cpu_count() or 1) if workers is None else workers
    out: dict[str, Path] = {}
    files = weight_files(work)
    shared: dict[str, np.ndarray] = {}

    def arrays_of(modality: str) -> dict[str, np.ndarray]:
        if modality not in shared:
            shared[modality] = training_arrays(view, modality, workers=workers)
        return shared[modality]

    for modality in modalities():
        path = files[modality]
        out[modality] = train(view, path, modality, workers=workers,
                              arrays=None if path.exists() else arrays_of(modality))
    for seed in GRAY_EO_SEEDS:
        path = files[gray_key(seed)]
        out[gray_key(seed)] = train(view, path, 'EO', workers=workers,
                                    arrays=None if path.exists() else arrays_of('EO'),
                                    seed=seed, epochs=GRAY_EO_EPOCHS, width=GRAY_EO_WIDTH)
    return out


def load(path: Path, device: str | None = None, modality: str | None = None,
         width: Sequence[int] | None = None) -> StripNet:
    """Trained network in evaluation mode; ``width`` must be the stored network's widths."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if modality is not None and payload['signature']['modality'] != modality:
        raise ValueError(f'{Path(path).name} is the edge CNN of {payload["signature"]["modality"]}, not of {modality}')
    net = StripNet(width)
    net.load_state_dict(payload['model'], strict=True)
    return net.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval()


@torch.no_grad()
def predict(net: StripNet, strips: np.ndarray, batch: int = EVAL_BATCH) -> np.ndarray:
    """Unclipped end-point offsets (N x 2, px) of uint8 ``strips``."""
    device = next(net.parameters()).device
    out = []
    with deterministic():
        for start in range(0, len(strips), batch):
            chunk = strips[start:start + batch]
            padded = (np.concatenate([chunk, np.repeat(chunk[-1:], batch - len(chunk), 0)])
                      if len(chunk) < batch else chunk)
            x = prepare(torch.from_numpy(padded).to(device))
            out.append(((net(x) + net(x.flip(2)).flip(1)) / 2).double().cpu().numpy()[:len(chunk)])
    return np.concatenate(out) if out else np.zeros((0, 2))


def activate(files: Mapping[str, Any] | None, device: str | None = None) -> None:
    """Load the networks of ``files`` (keys as in ``weight_files``) into the module state that ``ends_for`` reads."""
    _ACTIVE.clear()
    for modality in modalities():
        if not files or modality not in files:
            raise ValueError(f'No trained edge CNN was given for {modality} (pipeline: <work>/edge_cnn/{modality}.pt)')
        _ACTIVE[modality] = load(files[modality], device, modality=modality)
    _ACTIVE_GRAY.clear()
    for seed in GRAY_EO_SEEDS:
        key = gray_key(seed)
        if not files or key not in files:
            raise ValueError(f'No trained member {key} of the gray-site EO reader was given '
                             f'(pipeline: <work>/edge_cnn/{key}.pt)')
        net = load(files[key], device, modality='EO', width=GRAY_EO_WIDTH)
        stored = torch.load(files[key], map_location='cpu', weights_only=True)['signature']
        if (stored['seed'], stored['epochs'], stored['width']) != (seed, GRAY_EO_EPOCHS, list(GRAY_EO_WIDTH)):
            raise ValueError(f'{Path(files[key]).name} was not trained for the current '
                             'gray-site EO reader settings')
        _ACTIVE_GRAY.append(net)


def gray_paired(path) -> bool:
    text = str(path)
    head, sep, tail = text.rpartition('/EO/')
    if not sep:
        return False
    twin = Path(head + '/IR/' + tail)
    return twin.is_file() and not palette.is_pseudo_colour(twin)


def fc_paired(path) -> bool:
    head, sep, tail = str(path).rpartition('/EO/')
    if not sep:
        return False
    twin = Path(head + '/IR/' + tail)
    return twin.is_file() and palette.is_pseudo_colour(twin)


def stratum(modality: str, path=None) -> str:
    if modality == 'EO':
        if path is not None and gray_paired(path):
            return 'EO_gray'
        return 'EO_fc' if path is not None and fc_paired(path) else 'EO'
    return 'FC' if path is not None and palette.is_pseudo_colour(path) else 'gray'


def output_labels(modality: str, path) -> tuple[str, ...] | None:
    """Labels whose objects take the CNN coordinates in this frame, or None for every label."""
    return FC_OUTPUT_LABELS if stratum(modality, path) == 'FC' else None


def read_stratum_image(path, modality: str) -> np.ndarray:
    """A pseudo-colour IR frame is read as its luma, like the gray frames the IR network is trained on."""
    if stratum(modality, path) != 'FC':
        return read_image(path)
    with Image.open(path) as handle:
        gray = luma(np.asarray(handle.convert('RGB')))
    return np.repeat(gray[..., None], 3, axis=2)


def predict_clipped(net: StripNet, strips: np.ndarray) -> np.ndarray:
    return np.clip(predict(net, strips), -OFFSET_CLIP, OFFSET_CLIP)


@torch.no_grad()
def ensemble_read(nets: Sequence[StripNet], strips: np.ndarray, batch: int = EVAL_BATCH) -> np.ndarray:
    """Unclipped mean of the members' reads (N x 2, px), each as in ``predict``; keep the order of the float32
    operations, as another order can change the last bits and break the bitwise reproduction of the submission."""
    device = next(nets[0].parameters()).device
    out = []
    with deterministic():
        for start in range(0, len(strips), batch):
            chunk = strips[start:start + batch]
            padded = (np.concatenate([chunk, np.repeat(chunk[-1:], batch - len(chunk), 0)])
                      if len(chunk) < batch else chunk)
            x = prepare(torch.from_numpy(padded).to(device))
            reads = []
            for net in nets:
                o = net(x)
                reads.append((o + net(x.flip(2)).flip(1)) / 2)
            out.append((sum(reads[1:], reads[0]) / len(reads)).double().cpu().numpy()[:len(chunk)])
    return np.concatenate(out) if out else np.zeros((0, 2))


def predict_ensemble(nets: Sequence[StripNet], strips: np.ndarray) -> np.ndarray:
    return np.clip(ensemble_read(nets, strips), -OFFSET_CLIP, OFFSET_CLIP)


def new_tally() -> dict[str, int]:
    return {'images': 0, 'strips': 0, 'polygons_moved': 0}


def ends_for(path, modality: str, report: dict[str, Any] | None = None):
    """The ``ends`` argument of ``refine_image`` for one image; counts it and its strips in ``report['edge_cnn']``."""
    if modality not in _ACTIVE:
        raise ValueError(f'No edge CNN is loaded for {modality} (inner_edges.activate)')
    kind = stratum(modality, path)
    if kind in EO_ENSEMBLE_STRATA and not _ACTIVE_GRAY:
        raise ValueError('No member of the EO ensemble is loaded (inner_edges.activate)')
    tally = None if report is None else report.setdefault('edge_cnn', {}).setdefault(kind, new_tally())
    if tally is not None:
        tally['images'] += 1
    net = _ACTIVE[modality]

    def ends(edges: Sequence[tuple[int, int]], polygons: Sequence[np.ndarray], mask: np.ndarray) -> np.ndarray:
        image = read_stratum_image(path, modality)
        if image.shape[:2] != mask.shape:
            raise ValueError(f'{path}: image and mask differ in size')
        lows, highs = np.array([p.min(0) for p in polygons]), np.array([p.max(0) for p in polygons])
        strips = np.stack([strip(image, mask, polygons[k], i, polygons, lows, highs, skip=k) for k, i in edges])
        if tally is not None:
            tally['strips'] += len(edges)
        return predict_ensemble(_ACTIVE_GRAY, strips) if kind in EO_ENSEMBLE_STRATA else predict_clipped(net, strips)

    return ends
