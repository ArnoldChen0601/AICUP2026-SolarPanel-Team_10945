"""Relabels pseudo-colour IR views by heat pattern: square marker to ``hotspot``, small spot to ``solar_panel``.

Module types (``TYPES``, on palette indices): SQ for a square marker (a ring or an edge mark), else from the
highest-peak spot of ``ordinary_spots``: BAND if elongated, else MULTI, SPOTmed or SPOTsmall by area; NONE without one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from solarpanel import reasons
from solarpanel.common import palette


RING_EDGE = 4         # px: the ring centre's (2 RING_EDGE + 1)^2 neighbourhood lies inside the module polygon
RING_D = (3, 5)       # px: Chebyshev distances of the moat lines from the core centre, inclusive
RING_IN = 30.0        # minimum 3x3 core mean minus moat (palette index)
RING_OUT = 10.0       # minimum outside line (distance d + 2) minus moat (palette index)
WINDOW = 10           # px: margin around the polygon's box; zero padding of the shifted lines (>= RING_D[1] + 2)

PATCH_W, PATCH_H, PATCH_PAD = 36, 60, 4   # px: canonical module patch (width, height) and the margin around it
EDGE_BAND_U = (0.80, 0.97)    # core-centre x, fraction of the module width, near the right long edge (left: mirrored)
EDGE_V_RANGE = (0.02, 0.97)   # core-centre y, fraction of the module height
EDGE_D = (3, 5)               # px: Chebyshev distances of the moat lines from the core centre, inclusive
EDGE_CORE_MIN = 225.0         # minimum 3x3 core mean (palette index)
EDGE_IN = 30.0                # core minus moat that scores 1 (palette index)
EDGE_OUT = 10.0               # outside line (distance d + 2) minus moat that scores 1 (palette index)
EDGE_SCORE_MIN = 0.3
_PAD_OUT = 8                  # px: zero padding of the patch that keeps the shifted lines inside the array
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 3, 2, 4   # px: spot-region inset from the sides, top, bottom (cold frame)
BG_K = 13
BLUR_SIGMA = 0.8
SAL_ABS, SAL_SIGMA = 25.0, 5.0                  # strong spot: peak above background >= max(SAL_ABS, SAL_SIGMA * SD)
WEAK_ABS, WEAK_SIGMA = 12.0, 3.0                # spot pixels: >= max(WEAK_ABS, WEAK_SIGMA * SD) above background
SD_FLOOR = 2.5
DOT_ZONE = (2, 11)                              # diode-dot rows below the module's top edge (0-based px, inclusive)
DOT_AREA_MAX = 30
BAND_ASPECT, BAND_LONG = 2.5, 12
SMALL_AREA, MEDIUM_AREA = 30, 60
TYPES = ('SQ', 'BAND', 'MULTI', 'SPOTmed', 'SPOTsmall', 'NONE')   # order breaks ties in module_consistency.modal_type


def ring_found(idx: np.ndarray, points) -> bool:
    """Whether frame ``idx`` shows a ring in ``points``: a moat darker than both its 3x3 core and its outside lines."""
    pts = np.asarray(points, np.float32)
    poly = np.zeros(idx.shape, np.uint8)
    cv2.fillPoly(poly, [pts.astype(np.int32)], 1)
    poly = cv2.erode(poly, np.ones((2 * RING_EDGE + 1,) * 2, np.uint8)).astype(bool)
    X0, Y0 = np.floor(pts.min(0)).astype(int) - WINDOW
    X1, Y1 = np.ceil(pts.max(0)).astype(int) + WINDOW + 1
    X0, Y0 = max(X0, 0), max(Y0, 0)
    X1, Y1 = min(X1, idx.shape[1]), min(Y1, idx.shape[0])
    win = idx[Y0:Y1, X0:X1]
    inside = poly[Y0:Y1, X0:X1]
    hh, ww = win.shape
    big = np.pad(win, WINDOW, mode='constant')
    core = cv2.blur(big, (3, 3))
    vertical = cv2.blur(big, (1, 5))
    horizontal = cv2.blur(big, (5, 1))

    def shifted(a, dy, dx):  # value at (y + dy, x + dx) for each window pixel (y, x)
        return a[WINDOW + dy:WINDOW + dy + hh, WINDOW + dx:WINDOW + dx + ww]

    best = np.full((hh, ww), -1e9, np.float32)
    centre = shifted(core, 0, 0)
    for d in range(RING_D[0], RING_D[1] + 1):
        moats = np.stack([shifted(vertical, 0, -d), shifted(vertical, 0, d),
                          shifted(horizontal, -d, 0), shifted(horizontal, d, 0)])
        outs = np.stack([shifted(vertical, 0, -d - 2), shifted(vertical, 0, d + 2),
                         shifted(horizontal, -d - 2, 0), shifted(horizontal, d + 2, 0)])
        order = np.argsort(moats, axis=0)[:3]  # the three darkest sides: the moat may be open on one side
        moat = np.take_along_axis(moats, order, 0).max(0)
        out = np.take_along_axis(outs, order, 0).min(0)
        score = np.minimum((centre - moat) / RING_IN, (out - moat) / RING_OUT)
        best = np.where(score > best, score, best)
    return bool(((best >= 1.0) & inside).any())


def order_corners(points) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left; any other point count uses the min-area rectangle."""
    pts = np.asarray(points, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    by_y = np.argsort(pts[:, 1])
    top, bottom = pts[by_y[:2]], pts[by_y[2:]]
    top, bottom = top[np.argsort(top[:, 0])], bottom[np.argsort(bottom[:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], np.float32)


def canonical_patch(idx: np.ndarray, points) -> tuple[np.ndarray, np.ndarray]:
    """Returns (float32 patch, frame-to-patch homography) of the module warped onto the canonical rectangle."""
    pad = PATCH_PAD
    target = np.array([[pad, pad], [pad + PATCH_W, pad], [pad + PATCH_W, pad + PATCH_H], [pad, pad + PATCH_H]],
                      np.float32)
    matrix = cv2.getPerspectiveTransform(order_corners(points), target)
    patch = cv2.warpPerspective(idx, matrix, (PATCH_W + 2 * pad, PATCH_H + 2 * pad), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return patch.astype(np.float32), matrix


def _edge_score(patch: np.ndarray) -> float:
    pad, out_pad = PATCH_PAD, _PAD_OUT
    a = np.pad(patch[None], ((0, 0), (out_pad, out_pad), (out_pad, out_pad)), mode='constant')
    core = uniform_filter(a, size=(1, 3, 3), mode='constant')
    vertical = uniform_filter(a, size=(1, 5, 1), mode='constant')
    horizontal = uniform_filter(a, size=(1, 1, 5), mode='constant')
    # candidate cores (inclusive padded indices): pixels whose centres (index + 0.5) lie in EDGE_BAND_U, EDGE_V_RANGE
    x0 = int(np.ceil(pad + EDGE_BAND_U[0] * PATCH_W - 0.5)) + out_pad
    x1 = int(np.floor(pad + EDGE_BAND_U[1] * PATCH_W - 0.5)) + out_pad
    y0 = int(np.ceil(pad + EDGE_V_RANGE[0] * PATCH_H - 0.5)) + out_pad
    y1 = int(np.floor(pad + EDGE_V_RANGE[1] * PATCH_H - 0.5)) + out_pad
    Y, X = np.meshgrid(np.arange(y0, y1 + 1), np.arange(x0, x1 + 1), indexing='ij')
    centre = core[:, Y, X]
    best = np.full((1,) + Y.shape, -1e9, np.float32)
    big = np.float32(1e6)

    def inside(c, lo, hi):  # an outside line counts only inside the module, off its outermost pixel rows and columns
        return (c - out_pad >= lo) & (c - out_pad <= hi)

    for d in range(EDGE_D[0], EDGE_D[1] + 1):
        # moat sides facing the module interior: left, up and down; the right side faces the edge
        moats = [vertical[:, Y, X - d], horizontal[:, Y - d, X], horizontal[:, Y + d, X]]
        outs = [np.where(inside(X - d - 2, pad + 1, pad + PATCH_W - 2), vertical[:, Y, X - d - 2], big),
                np.where(inside(Y - d - 2, pad + 1, pad + PATCH_H - 2), horizontal[:, Y - d - 2, X], big),
                np.where(inside(Y + d + 2, pad + 1, pad + PATCH_H - 2), horizontal[:, Y + d + 2, X], big)]
        moat = np.stack(moats).max(0)
        outside = np.stack(outs).min(0)
        outside = np.where(outside > 1e5, moat + 2 * EDGE_OUT, outside)  # no outside line: score 2, the core decides
        score = np.minimum((centre - moat) / EDGE_IN, (outside - moat) / EDGE_OUT)
        score = np.where(centre >= EDGE_CORE_MIN, score, -1e3)
        best = np.where(score > best, score, best)
    return float(best.max())


def edge_mark_found(idx: np.ndarray, points) -> bool:
    """Whether frame ``idx`` shows an edge mark at either long edge of module ``points``."""
    patch, _ = canonical_patch(idx, points)
    return max(_edge_score(patch), _edge_score(patch[:, ::-1].copy())) >= EDGE_SCORE_MIN


def pseudo_colour_frames(view, built: dict[str, list[dict[str, Any]]], labels: tuple[str, ...] = ('solar_panel',)):
    """Yield (key, float32 palette-index frame, objects) per pseudo-colour IR frame with an object in ``labels``."""
    view = Path(view)
    fitted: dict[Path, Any] = {}
    for key, objects in built.items():
        if '/IR/' not in key or not any(o['label'] in labels for o in objects):
            continue
        path = view / key
        if not palette.is_pseudo_colour(path):
            continue
        if path.parent not in fitted:
            fitted[path.parent] = palette.Palette.fit(palette.frame_paths(path.parent))
        with Image.open(path) as image:
            idx = fitted[path.parent].index(np.asarray(image.convert('RGB'))).astype(np.float32)
        yield key, idx, objects


def select_square_marks(
    view, built: dict[str, list[dict[str, Any]]]
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], dict[str, Any]]:
    """Ring-marked ``solar_panel`` views, edge-mark-only ones, and a report; each view is (key, object index)."""
    ring: list[tuple[str, int]] = []
    edge_only: list[tuple[str, int]] = []
    frames = 0
    for key, idx, objects in pseudo_colour_frames(view, built):
        frames += 1
        for i, o in enumerate(objects):
            if o['label'] != 'solar_panel':
                continue
            if ring_found(idx, o['points']):
                ring.append((key, i))
            elif edge_mark_found(idx, o['points']):
                edge_only.append((key, i))
    report = dict(frames=frames, modules=len(ring), images=len({k for k, _ in ring}))
    report.update(edge_modules=len(edge_only), edge_images=len({k for k, _ in edge_only}))
    return ring, edge_only, report


def _relabel(built, chosen, text):
    out = dict(built)
    for key in {k for k, _ in chosen}:
        objects = list(out[key])
        for k, i in chosen:
            if k == key:
                objects[i] = dict(label='hotspot', points=built[key][i]['points'], reason=text[(k, i)])
        out[key] = objects
    return out


def relabel_square_marks(
    view, built: dict[str, list[dict[str, Any]]], reasoner: Callable[[], Any]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Relabel the square-marked ``solar_panel`` views as ``hotspot`` with a reason; returns (new submission, report).

    ``reasoner`` is a fitted reasoner or a zero-argument factory, called only when some view is relabelled.
    """
    ring, edge_only, report = select_square_marks(view, built)
    if not ring and not edge_only:
        return dict(built), report
    model = reasoner() if callable(reasoner) else reasoner
    chosen = ring + edge_only
    return _relabel(built, chosen, reasons.hotspot_sentences(Path(view), built, chosen, model)), report


def ordinary_spots(patch: np.ndarray) -> list[dict[str, float]]:
    """Strong non-dot spots of a canonical patch as dicts of ``peak`` (above background), ``area`` (px) and ``band``."""
    pad = PATCH_PAD
    x0, x1 = pad + MARGIN_X, pad + PATCH_W - MARGIN_X
    y0, y1 = pad + MARGIN_TOP, pad + PATCH_H - MARGIN_BOTTOM
    inner = patch[y0:y1, x0:x1]
    padded = cv2.copyMakeBorder(np.clip(np.round(inner), 0, 255).astype(np.uint8), 8, 8, 8, 8, cv2.BORDER_REFLECT_101)
    background = cv2.medianBlur(padded, BG_K).astype(np.float32)[8:-8, 8:-8]
    smooth = np.zeros(patch.shape, np.float32)
    smooth[y0:y1, x0:x1] = cv2.GaussianBlur(inner, (0, 0), BLUR_SIGMA, borderType=cv2.BORDER_REFLECT_101) - background
    region = np.zeros(patch.shape, bool)
    region[y0:y1, x0:x1] = True
    values = smooth[region]
    sd = max(1.4826 * np.median(np.abs(values - np.median(values))), SD_FLOOR)
    strong_threshold = max(SAL_ABS, SAL_SIGMA * sd)
    weak_threshold = max(WEAK_ABS, WEAK_SIGMA * sd)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ((smooth >= weak_threshold) & region).astype(np.uint8), connectivity=8)
    spots = []
    for i in range(1, count):
        area = int(stats[i][4])
        ys, xs = np.nonzero(labels == i)
        peak_at = int(np.argmax(smooth[ys, xs]))
        peak = float(smooth[ys[peak_at], xs[peak_at]])
        peak_row = float(ys[peak_at] - pad + 0.5)
        if area >= 3:
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            long_side, short_side = max(rw, rh) + 1, min(rw, rh) + 1  # + 1: the rectangle runs through pixel centres
        else:
            long_side, short_side = float(max(stats[i][2], stats[i][3])), float(min(stats[i][2], stats[i][3]))
        band = (long_side / max(short_side, 1) >= BAND_ASPECT) and long_side >= BAND_LONG
        # peak_row is a pixel centre, so this tests peak pixel row <= DOT_ZONE[1]; the region starts at row MARGIN_TOP
        dot = peak_row <= DOT_ZONE[1] + 1 and area <= DOT_AREA_MAX and not band
        if peak >= strong_threshold and not dot:
            spots.append(dict(peak=peak, area=area, band=band))
    return spots


def module_type(idx: np.ndarray, points) -> str:
    if ring_found(idx, points) or edge_mark_found(idx, points):
        return 'SQ'
    patch, _ = canonical_patch(idx, points)
    spots = ordinary_spots(patch)
    if not spots:
        return 'NONE'
    strongest = max(spots, key=lambda s: s['peak'])
    if strongest['band']:
        return 'BAND'
    if strongest['area'] >= MEDIUM_AREA:
        return 'MULTI'
    return 'SPOTmed' if strongest['area'] >= SMALL_AREA else 'SPOTsmall'


def select_small_spots(view, built: dict[str, list[dict[str, Any]]]) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """SPOTsmall ``hotspot`` views as (key, object index), and a report."""
    chosen: list[tuple[str, int]] = []
    types = {t: 0 for t in TYPES}
    frames = 0
    for key, idx, objects in pseudo_colour_frames(Path(view), built, labels=('hotspot',)):
        frames += 1
        for i, o in enumerate(objects):
            if o['label'] != 'hotspot':
                continue
            kind = module_type(idx, o['points'])
            types[kind] += 1
            if kind == 'SPOTsmall':
                chosen.append((key, i))
    return chosen, dict(frames=frames, modules=len(chosen), images=len({k for k, _ in chosen}),
                        hotspot_types={t: n for t, n in types.items() if n})


def withdraw_small_spots(
    view, built: dict[str, list[dict[str, Any]]]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """A new submission with the SPOTsmall ``hotspot`` views relabelled ``solar_panel`` (no reason), and a report."""
    chosen, report = select_small_spots(view, built)
    out = dict(built)
    for key in {k for k, _ in chosen}:
        objects = list(built[key])
        for k, i in chosen:
            if k == key:
                objects[i] = dict(label='solar_panel', points=built[key][i]['points'])
        out[key] = objects
    return out, report
