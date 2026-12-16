"""Site-normal kNN anomaly score: how far each module view's thermal pattern lies from other physical modules.

The score is the mean RMS descriptor distance to the ``K`` nearest physical modules, the view's own excluded. Frames
are read as luma, pseudo-colour frames as the palette index while a palette is active.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from solarpanel.common import palette
from solarpanel.common.data import luma


# tile width and height in px (short and long module side), neighbours, bank size limit in modules, subsample seed
W, H, K, MAX_BANK, SEED = 24, 48, 5, 4096, 20261004


def quad(points) -> np.ndarray:
    """Corners in tile order: by angle about their mean, rolled once if edge 0-1 is longer than edge 1-2."""
    p = np.asarray(points, np.float32)
    if len(p) != 4 or not cv2.isContourConvex(p):
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    if np.linalg.norm(p[1] - p[0]) > np.linalg.norm(p[2] - p[1]):
        p = np.roll(p, -1, axis=0)
    return p.astype(np.float32)


def interior_mask(points, shape):
    """Pixels at least 1 px inside the polygon, pixel (x, y) taken at the point (x, y) as in ``cv2.fillPoly``.

    Returns ``((x0, y0), mask)``: ``mask`` covers the polygon's box and starts at frame pixel ``(x0, y0)``.
    """
    p = np.asarray(points, np.float32)
    x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 3, [shape[1], shape[0]])
    if x1 <= x0 or y1 <= y0:
        return (int(x0), int(y0)), np.zeros((0, 0), np.uint8)
    local = p - [x0, y0]
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round(local * 256).astype(np.int32)], 1, shift=8)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    yy, xx = np.where(mask)
    xy = np.stack([xx, yy], axis=1).astype(np.float32)
    dist2 = np.full(len(xy), np.inf)
    for a, b in zip(local, np.roll(local, -1, axis=0)):
        ab = b - a
        t = np.clip(((xy - a) * ab).sum(1) / max(float(ab @ ab), 1e-12), 0, 1)
        dist2 = np.minimum(dist2, ((xy - a - t[:, None] * ab) ** 2).sum(1))
    mask[yy[dist2 < 1.0], xx[dist2 < 1.0]] = 0
    return (int(x0), int(y0)), mask


def tile_from_polygon(field: np.ndarray, points):
    """Warp one polygon's interior to a ``W`` x ``H`` tile; returns (tile, valid, stats), tile None if no interior."""
    (x0, y0), mask = interior_mask(points, field.shape)
    if not mask.size or not mask.any():
        return None, None, dict(valid_fraction=0.0, source_pixels=0)
    source = np.where(mask, field[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]], 0).astype(np.float32)
    q = quad(points) - [x0, y0]
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    mat = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    warp = dict(flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    support = cv2.warpPerspective(mask.astype(np.float32), mat, (W, H), **warp)
    raw = cv2.warpPerspective(source, mat, (W, H), **warp)
    valid = support >= 1.0 - 1e-7
    if not valid.any():
        # no fully supported tile pixel (an interior about one pixel wide): average interior pixels into nearest cells
        yy, xx = np.where(mask)
        mapped = cv2.perspectiveTransform(np.stack([xx, yy], 1).astype(np.float32)[None], mat)[0]
        cx = np.clip(np.rint(mapped[:, 0]).astype(int), 0, W - 1)
        cy = np.clip(np.rint(mapped[:, 1]).astype(int), 0, H - 1)
        flat = cy * W + cx
        count = np.bincount(flat, minlength=H * W).reshape(H, W)
        total = np.bincount(flat, weights=source[yy, xx], minlength=H * W).reshape(H, W)
        valid = count > 0
        raw = (total / np.maximum(count, 1)).astype(np.float32)
    # DIST_LABEL_PIXEL numbers the valid pixels 1, 2, ... in row-major order, the order of raw[valid]
    _, nearest = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    values = raw[valid]
    tile = values[np.maximum(nearest - 1, 0)]
    tile[valid] = raw[valid]
    return tile.astype(np.float32), valid, dict(valid_fraction=float(valid.mean()), source_pixels=int(mask.sum()))


GY, GX = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
DESIGN = np.stack([np.ones_like(GX), GX, GY], -1).reshape(-1, 3)


def detrend(tile: np.ndarray, valid: np.ndarray):
    """Residual of a robust plane fit (Huber IRLS) over the valid pixels; returns (residual tile, coefficients)."""
    x = DESIGN[valid.ravel()]
    y = tile[valid].astype(np.float64)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    for _ in range(5):
        residual = y - x @ beta
        centre = np.median(residual)
        scale = max(1.4826 * float(np.median(np.abs(residual - centre))), 0.5)
        weights = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(residual - centre), 1e-12))
        beta = np.linalg.lstsq(x * np.sqrt(weights[:, None]), y * np.sqrt(weights), rcond=None)[0]
    # invalid pixels take their nearest valid residual: their copied values minus the plane would carry its slope
    residual = tile.astype(np.float64) - (DESIGN @ beta).reshape(H, W)
    _, nearest = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    filled = residual[valid][np.maximum(nearest - 1, 0)]
    filled[valid] = residual[valid]
    return filled.astype(np.float32), beta


def descriptor(residual: np.ndarray, scale: float) -> np.ndarray:
    smooth = cv2.GaussianBlur(residual, (3, 3), 0.8, borderType=cv2.BORDER_REFLECT) / scale
    blocks = smooth.reshape(H // 4, 4, W // 4, 4)
    return np.stack([blocks.mean((1, 3)), blocks.max((1, 3))]).astype(np.float32)


def image_features(field: np.ndarray, polygons: Sequence):
    """Descriptors (n, 2, H / 4, W / 4) and stats of the polygons of one frame; NaN for a polygon without interior."""
    tiles = [tile_from_polygon(field, p) for p in polygons]
    ranges = [float(np.percentile(t[v], 90) - np.percentile(t[v], 10)) for t, v, _ in tiles if t is not None]
    scale = max(float(np.median(ranges)), 4.0) if ranges else 4.0
    features, stats = [], []
    for p, (t, v, stat) in zip(polygons, tiles):
        stat.update(area=float(abs(cv2.contourArea(np.asarray(p, np.float32)))), frame_scale=scale)
        if t is None:
            features.append(np.full((2, H // 4, W // 4), np.nan, np.float32))
        else:
            residual, _ = detrend(t, v)
            features.append(descriptor(residual, scale))
        stats.append(stat)
    return np.stack(features), stats


def group_keys(records: Sequence[dict[str, Any]], tracks: Sequence[Sequence[int]]) -> list[tuple[int, str]]:
    """Group key per record (one per physical module); the sort order of the keys fixes the bank subsample."""
    keys = [(0, str(r['instance_id'])) for r in records]
    seen: set[int] = set()
    for j, track in enumerate(tracks):
        for i in track:
            if i in seen:
                raise ValueError('Tracks overlap')
            seen.add(i)
            keys[i] = (1, str(j))
    return keys


def representatives(indices, groups, stats) -> np.ndarray:
    by = defaultdict(list)
    for i in indices:
        by[groups[i]].append(int(i))
    choices = [max(ii, key=lambda i: (stats[i]['valid_fraction'], stats[i]['area'], -i))
               for _, ii in sorted(by.items())]
    if len(choices) > MAX_BANK:
        choices = np.random.default_rng(SEED).choice(choices, MAX_BANK, replace=False).tolist()
    return np.asarray(sorted(choices), int)


def knn_scores(features, groups, stats, query_indices, bank_indices):
    """Mean RMS distance of each query to its ``K`` nearest bank modules, own group excluded; returns (scores, meta)."""
    finite = np.isfinite(features).all((1, 2, 3))
    bank_indices = np.asarray(bank_indices)[finite[bank_indices]]
    rep = representatives(bank_indices, groups, stats)
    if len(rep) <= K:
        raise RuntimeError('Insufficient distinct physical modules in memory')
    base = features[rep]
    # four flips per bank tile, nearest counts: quad fixes a tile only up to a half turn; mirror images count as alike
    bank = np.concatenate([base, base[..., ::-1], base[..., ::-1, :], base[..., ::-1, ::-1]])
    memory = np.ascontiguousarray(bank.reshape(len(bank), -1))
    norm = (memory ** 2).sum(1)
    scores = np.full(len(features), np.nan, np.float64)
    qi = np.asarray(query_indices)[finite[query_indices]]
    group_column = {groups[int(i)]: j for j, i in enumerate(rep)}
    for start in range(0, len(qi), 128):
        ix = qi[start:start + 128]
        q = np.ascontiguousarray(features[ix].reshape(len(ix), -1))
        d = np.maximum((q ** 2).sum(1)[:, None] + norm[None] - 2 * q @ memory.T, 0)
        d = d.reshape(len(ix), 4, len(rep)).min(1)
        for row, i in enumerate(ix):
            col = group_column.get(groups[int(i)])
            if col is not None:
                d[row, col] = np.inf
        nearest = np.partition(d, K - 1, axis=1)[:, :K]
        scores[ix] = np.sqrt(nearest / q.shape[1]).mean(1)
    names = '\n'.join(f'{groups[int(i)][0]}:{groups[int(i)][1]}' for i in rep)
    groups_available = len({groups[int(i)] for i in bank_indices})
    meta = dict(query_count=int(len(qi)), bank_physical_modules=int(len(rep)), bank_flip_vectors=int(len(memory)),
                bank_groups_available=int(groups_available), bank_subsampled=bool(groups_available > MAX_BANK),
                bank_group_sha256=hashlib.sha256(names.encode()).hexdigest(), same_group_excluded=True, k=K)
    return scores, meta


def anomaly_scores(records: Sequence[dict[str, Any]], polygons: Sequence, tracks: Sequence[Sequence[int]],
                   indices: Sequence[int] | None = None):
    """Scores of the views ``indices`` (default: all) against a bank of the same views; returns (scores, metadata).

    ``scores`` has one entry per record: NaN outside ``indices`` and for views without interior.
    """
    if len(records) != len(polygons):
        raise ValueError('One polygon per record is required')
    chosen = np.arange(len(records)) if indices is None else np.asarray(sorted({int(i) for i in indices}), int)
    keys = group_keys(records, tracks)
    groups = [keys[i] for i in chosen]
    by_image: dict[str, list[int]] = defaultdict(list)
    for local, i in enumerate(chosen):
        by_image[records[i]['image_id']].append(local)
    features = np.empty((len(chosen), 2, H // 4, W // 4), np.float32)
    stats: list[dict[str, Any] | None] = [None] * len(chosen)
    for number, (_, locals_) in enumerate(sorted(by_image.items())):
        with Image.open(records[chosen[locals_[0]]]['image_path']) as image:
            rgb = np.asarray(image.convert('RGB'))
        scalar = palette.frame_scalar(rgb, palette.active())
        field = (luma(rgb) if scalar is None else scalar).astype(np.float32)
        f, s = image_features(field, [polygons[chosen[k]] for k in locals_])
        features[locals_] = f
        for k, stat in zip(locals_, s):
            stats[k] = stat
    local_scores, meta = knn_scores(features, groups, stats, np.arange(len(chosen)), np.arange(len(chosen)))
    scores = np.full(len(records), np.nan, np.float64)
    scores[chosen] = local_scores
    meta.update(views=int(len(chosen)), images=len(by_image), unscored_views=int((~np.isfinite(local_scores)).sum()))
    return scores, meta
