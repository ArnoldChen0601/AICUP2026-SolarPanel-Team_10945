"""Polygon toolkit of the geometry stages: quadrilateral fit, mask refinement, output rings and polygon NMS.

Points are (x, y) pixel coordinates with y down; masks are boolean H x W arrays indexed [y, x].
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image


# px, outward. Detector contours run through the centres of the predicted mask's boundary pixels, about 0.5 px inside
# its outline; assets/edge_refinement.json and assets/edge_cnn_starts.json.gz were made with this value.
PIXEL_EDGE_OFFSET = 0.25
# Mask refinement: T non-black threshold on the largest RGB channel; d grid offset, point (x, y) reads mask pixel
# (floor(x + d), floor(y + d)); w ray half-length, maxshift largest edge-midpoint shift, bias signed outward offset
# of a refitted edge (all px); theta least fraction (and at least 3) of valid rays that turn black on an outer edge
MASK_REFINEMENT_PARAMS: dict[str, dict[str, float]] = {
    'EO': dict(T=16, d=0.0, w=5, maxshift=5, theta=0.6, bias=-0.25),
    'IR': dict(T=8, d=0.25, w=2, maxshift=3, theta=0.6, bias=-0.25),
}
_RAY_STEP = 0.25  # px between samples along a ray
# Snap starts: each vertex >= BORDER_MARGIN px inside the image, minimum-area-rectangle short side >= MIN_SHORT_SIDE px
BORDER_MARGIN, MIN_SHORT_SIDE = 1.0, 4.0
SMALL_SNAP_MODALITY = 'IR'
SMALL_SNAP_LABEL = 'solar_panel'
MAX_VERTICES = 100  # official format limit of vertices per polygon


def convex_hull(points) -> np.ndarray:
    return cv2.convexHull(np.asarray(points, np.float32).reshape(-1, 1, 2)).reshape(-1, 2).astype(float)


def offset_convex(polygon, distance: float) -> np.ndarray:
    """``polygon`` with every edge moved ``distance`` px along its outward normal (miter joins), either orientation."""
    p = np.asarray(polygon, float)
    if distance == 0 or len(p) < 3:
        return p
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    edges = np.roll(p, -1, axis=0) - p
    length = np.linalg.norm(edges, axis=1, keepdims=True)
    keep = length[:, 0] > 1e-9
    p, edges, length = p[keep], edges[keep], length[keep]
    normal = (1.0 if area > 0 else -1.0) * np.stack([edges[:, 1], -edges[:, 0]], axis=1) / length
    previous = np.roll(normal, 1, axis=0)
    denominator = np.clip(1.0 + np.sum(normal * previous, axis=1, keepdims=True), 0.25, None)
    return p + distance * (normal + previous) / denominator


def short_side(points) -> float:
    p = np.asarray(points, float)
    return float(min(np.ptp(p[:, 0]), np.ptp(p[:, 1])))


def pixel_edge(points, distance: float = PIXEL_EDGE_OFFSET):
    return points if not distance else offset_convex(points, distance).tolist()


def shoelace_area(p: np.ndarray) -> float:
    return (0.5 * abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))
            if len(p) >= 3 else 0.0)


def is_convex(p: np.ndarray) -> bool:
    """Whether all turns share one sign (collinear vertices allowed, either orientation); a pentagram also passes."""
    e = np.roll(p, -1, 0) - p
    cross = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
    return bool((cross >= -1e-9).all() or (cross <= 1e-9).all())


def clip_convex(subject: np.ndarray, convex: np.ndarray) -> np.ndarray:
    """Part of ``subject`` inside the polygon ``convex`` (Sutherland-Hodgman, either orientation); (0, 2) when empty."""
    if np.sum(convex[:, 0] * np.roll(convex[:, 1], -1) - np.roll(convex[:, 0], -1) * convex[:, 1]) < 0:
        convex = convex[::-1]
    out = [tuple(v) for v in subject]
    for i in range(len(convex)):
        if not out:
            break
        ax, ay = convex[i]
        bx, by = convex[(i + 1) % len(convex)]
        side = lambda x, y: (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        inp, out = out, []
        sx, sy = inp[-1]
        s_in = side(sx, sy)
        for x, y in inp:
            e_in = side(x, y)
            if e_in >= 0:
                if s_in < 0:
                    t = s_in / (s_in - e_in)
                    out.append((sx + t * (x - sx), sy + t * (y - sy)))
                out.append((x, y))
            elif s_in >= 0:
                t = s_in / (s_in - e_in)
                out.append((sx + t * (x - sx), sy + t * (y - sy)))
            sx, sy, s_in = x, y, e_in
    return np.asarray(out, float) if len(out) >= 3 else np.zeros((0, 2))


def points_in_polygon(points: np.ndarray, polygon) -> np.ndarray:
    """Even-odd membership (k booleans) of ``points`` (k x 2) in the ring ``polygon``."""
    p = np.asarray(polygon, float)
    a, b = p, np.roll(p, -1, 0)
    x, y = points[:, 0, None], points[:, 1, None]
    crossing = (a[:, 1] > y) != (b[:, 1] > y)
    dy = b[:, 1] - a[:, 1]
    xs = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(abs(dy) > 1e-12, dy, 1)
    return np.logical_xor.reduce(crossing & (x < xs), axis=1)


def quad_fit(points, size: tuple[int, int] | None = None) -> np.ndarray | None:
    """Quadrilateral of total-least-squares lines fitted to the four sides of a contour, or None."""
    raw = np.asarray(points, float)
    hull = convex_hull(raw)
    if len(hull) < 4:
        return None
    h = hull.astype(np.float32).reshape(-1, 1, 2)
    # bisect the Douglas-Peucker tolerance (px) for exactly four hull vertices
    lo, hi, corners = 0.0, float(cv2.arcLength(h, True)), None
    for _ in range(40):
        eps = 0.5 * (lo + hi)
        approx = cv2.approxPolyDP(h, eps, True).reshape(-1, 2)
        if len(approx) > 4:
            lo = eps
        elif len(approx) < 4:
            hi = eps
        else:
            corners = approx.astype(float)
            break
    if corners is None:
        return None
    samples = []
    for a, b in zip(raw, np.roll(raw, -1, 0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
        samples.append(a + (b - a) * np.arange(n)[:, None] / n)
    samples = np.concatenate(samples)

    def distance(a, b):
        ab = b - a
        t = np.clip(((samples - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        return np.linalg.norm(samples - (a + t[:, None] * ab), axis=1)

    side = np.stack([distance(corners[i], corners[(i + 1) % 4]) for i in range(4)], 1).argmin(1)
    lines = []
    for i in range(4):
        pts = samples[side == i]
        if len(pts) < 3:
            return None
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], float), np.array([vx, vy], float)))
    quad = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        m = np.array([d1, -d2]).T
        if abs(np.linalg.det(m)) < 1e-9:
            return None
        quad.append(p1 + np.linalg.solve(m, p2 - p1)[0] * d1)
    quad = np.array(quad)
    if not is_convex(quad):
        return None
    area_q, area_h = shoelace_area(quad), shoelace_area(hull)
    if not 0.85 * area_h <= area_q <= 1.15 * area_h:
        return None
    inter = shoelace_area(clip_convex(quad, hull))
    if inter / (area_q + area_h - inter) < 0.9:
        return None
    if size is not None and ((quad < 0).any() or (quad[:, 0] > size[0]).any() or (quad[:, 1] > size[1]).any()):
        return None
    area_r = shoelace_area(raw)
    inter = shoelace_area(clip_convex(raw, quad))
    if area_r <= 0 or inter / (area_q + area_r - inter) < 0.9:
        return None
    return quad


def nonblack_mask(path, threshold: float) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB')).max(axis=2) > threshold


def line_intersection(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    m = np.array([d1, -d2]).T
    if abs(np.linalg.det(m)) < 1e-9:
        return None
    return p1 + np.linalg.solve(m, p2 - p1)[0] * d1


def edge_frame(polygon, i: int):
    """(start, end, unit tangent, unit normal away from the vertex mean, length) of edge i, from vertex i to i + 1."""
    a, b = polygon[i], polygon[(i + 1) % len(polygon)]
    e = b - a
    length = float(np.linalg.norm(e))
    t = e / max(length, 1e-9)
    n = np.array([t[1], -t[0]])
    if float(n @ ((a + b) / 2 - polygon.mean(0))) < 0:
        n = -n
    return a, b, t, n, length


def _outer_rays(a, t, n, length: float, mask: np.ndarray, us: np.ndarray, d: float):
    """(origins, valid, transition, index of the first black sample past the innermost) of an edge's rays, or None."""
    count = int(0.84 * length)
    if count < 3:
        return None
    height, width = mask.shape
    s = a + t * (np.linspace(0.08, 0.92, count) * length)[:, None]
    pts = s[:, None, :] + us[None, :, None] * n
    gx = np.floor(pts[..., 0] + d).astype(int)
    gy = np.floor(pts[..., 1] + d).astype(int)
    inside_image = ((gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)).all(axis=1)
    nonblack = mask[np.clip(gy, 0, height - 1), np.clip(gx, 0, width - 1)]
    valid = inside_image & nonblack[:, 0]
    if valid.sum() < 3:
        return None
    black = ~nonblack
    has = black[:, 1:].any(axis=1)
    first = np.where(has, black[:, 1:].argmax(axis=1) + 1, 0)
    hold = np.ones(len(s), bool)
    for k in range(len(s)):  # the black run lasts 4 samples (1 px) or to the ray's end
        if has[k]:
            hold[k] = black[k, first[k]:first[k] + 4].all()
    return s, valid, valid & has & hold, first


def is_outer_edge(polygon, i: int, mask: np.ndarray, *, d: float, w: float, theta: float) -> bool:
    """Whether edge i borders the black background, by the outer-edge test of ``mask_refine``."""
    a, _, t, n, length = edge_frame(np.asarray(polygon, float), i)
    rays = _outer_rays(a, t, n, length, mask, np.arange(-w, w + 1e-9, _RAY_STEP), d)
    if rays is None:
        return False
    _, valid, trans, _ = rays
    return bool(trans.sum() / valid.sum() >= theta and trans.sum() >= 3)


def mask_refine(points, mask: np.ndarray, *, d: float, w: float, maxshift: float, theta: float, bias: float):
    """Quadrilateral with each outer edge refitted to the mask boundary, or None."""
    P = np.asarray(points, float)
    if len(P) != 4:
        return None
    us = np.arange(-w, w + 1e-9, _RAY_STEP)
    lines, changed = [], False
    for i in range(4):
        a, b, t, n, length = edge_frame(P, i)
        lines.append((a.copy(), t.copy()))
        rays = _outer_rays(a, t, n, length, mask, us, d)
        if rays is None:
            continue
        s, valid, trans, first = rays
        if trans.sum() / valid.sum() < theta or trans.sum() < 3:
            continue
        # midway between the last non-black and the first black sample of each ray
        boundary = s[trans] + n * (us[first[trans]] - _RAY_STEP / 2)[:, None]
        for _ in range(2):
            vx, vy, x0, y0 = cv2.fitLine(boundary.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            direction, point = np.array([vx, vy], float), np.array([x0, y0], float)
            normal = np.array([direction[1], -direction[0]])
            residual = np.abs((boundary - point) @ normal)
            keep = residual <= 1.5
            if keep.all() or keep.sum() < 3:
                break
            boundary = boundary[keep]
        if float(abs(direction @ t)) < 0.9:
            continue  # more than 25.8 degrees off the edge direction
        if normal @ n < 0:
            normal = -normal
        k = float(normal @ (point - (a + b) / 2)) / float(normal @ n)
        if abs(k) > maxshift:
            continue
        lines[-1] = (point + bias * n, direction)
        changed = True
    if not changed:
        return None
    quad = []
    for i in range(4):
        v = line_intersection(lines[i - 1], lines[i])
        if v is None:
            return None
        quad.append(v)
    quad = np.array(quad)
    if not is_convex(quad):
        return None
    ratio = shoelace_area(quad) / max(shoelace_area(P), 1e-9)
    if not 0.8 <= ratio <= 1.25 or np.linalg.norm(quad - P, axis=1).max() > 2 * maxshift + 2:
        return None
    return quad.tolist()


@lru_cache(maxsize=4096)
def image_size(path) -> tuple[int, int]:
    """(width, height) of an image file."""
    with Image.open(path) as image:
        return image.size


def module_polygon(points, size: tuple[int, int] | None = None):
    quad = quad_fit(points, size)
    return pixel_edge(points if quad is None else quad.tolist(), PIXEL_EDGE_OFFSET)


def correct_small_polygon(points, size_limit: float, distance: float):
    """Predicted masks of small modules come out too small; ``ir.state.select`` picks both values."""
    if short_side(points) >= size_limit:
        return points
    return offset_convex(convex_hull(points), distance).tolist()


def is_convex_quad(p: np.ndarray) -> bool:
    return len(p) == 4 and shoelace_area(p) > 1e-9 and is_convex(p)


def rect_short_side(points) -> float:
    return float(min(cv2.minAreaRect(np.asarray(points, np.float32))[1]))


def inside_margin(p: np.ndarray, size: tuple[int, int]) -> bool:
    w, h = size
    return bool((p[:, 0] >= BORDER_MARGIN).all() and (p[:, 0] <= w - BORDER_MARGIN).all()
                and (p[:, 1] >= BORDER_MARGIN).all() and (p[:, 1] <= h - BORDER_MARGIN).all())


def start_quadrilateral(p, size: tuple[int, int], modality: str):
    """(start quadrilateral, kind) of the small-module snap, or (None, None) when ``p`` is not eligible."""
    p = np.asarray(p, float)
    if len(p) < 4 or not inside_margin(p, size) or rect_short_side(p) < MIN_SHORT_SIDE:
        return None, None
    if len(p) == 4:
        return (p, 'quad') if is_convex_quad(p) else (None, None)
    if modality != 'IR' or not is_convex(p):
        return None, None
    q = quad_fit(p, size)
    if q is None or not is_convex_quad(q):
        q = cv2.boxPoints(cv2.minAreaRect(convex_hull(p).astype(np.float32))).astype(float)
    if not is_convex_quad(q) or not inside_margin(q, size):
        return None, None
    return np.asarray(q, float), 'derived'


def snap_small_module(points, mask: np.ndarray, size: tuple[int, int], round_points) -> tuple[list | None, str]:
    """Small-module snap of an IR polygon: a convex polygon with more than four vertices becomes a quadrilateral.

    ``correct_small_polygon`` makes such polygons; ``mask_refine`` and ``inner_edges`` refine only quadrilaterals.
    """
    start, kind = start_quadrilateral(points, size, SMALL_SNAP_MODALITY)
    if kind != 'derived':
        return None, 'not_small_polygon'
    quad = np.asarray(round_points(start, size), float)
    params = MASK_REFINEMENT_PARAMS[SMALL_SNAP_MODALITY]
    refined = mask_refine(quad, mask, **{k: v for k, v in params.items() if k != 'T'})
    if refined is None:
        return quad.tolist(), 'quadrilateral'
    return round_points(refined, size), 'snapped'


def output_ring(points, size: tuple[int, int] | None = None) -> list[list[float]]:
    """Submission ring: at most ``MAX_VERTICES`` vertices, clipped to ``size`` (width, height), rounded to 0.001 px."""
    array = np.asarray(points, dtype=np.float64)
    if len(array) > MAX_VERTICES:
        contour = array.astype(np.float32).reshape(-1, 1, 2)
        perimeter, epsilon = float(cv2.arcLength(contour, True)), 0.0005
        while len(contour) > MAX_VERTICES:
            contour = cv2.approxPolyDP(array.astype(np.float32).reshape(-1, 1, 2), epsilon * perimeter, True)
            epsilon *= 1.5
        array = contour.reshape(-1, 2).astype(np.float64)
    if size is not None:
        array = np.clip(array, 0.0, [float(size[0]), float(size[1])])
    array = np.round(array, 3)
    keep = np.ones(len(array), dtype=bool)
    for i in range(1, len(array)):
        keep[i] = not np.array_equal(array[i], array[:i][keep[:i]][-1])
    array = array[keep]
    if len(array) > 1 and np.array_equal(array[0], array[-1]):
        array = array[:-1]
    if not np.isfinite(array).all() or not 3 <= len(array) <= MAX_VERTICES:
        raise ValueError(f'Invalid polygon for submission: {points}')
    return [[float(x), float(y)] for x, y in array]


def output_polygon(record: dict[str, Any], selection: dict[str, Any]) -> list:
    """Output polygon of an IR row: ``correct_small_polygon`` for a small module, else ``module_polygon``."""
    points = record['points']
    if selection['offset_distance'] and short_side(points) < selection['offset_size']:
        return correct_small_polygon(points, selection['offset_size'], selection['offset_distance'])
    return module_polygon(points, image_size(record['image_path']))


def module_short_side(points) -> float:
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] != 2:
        return 0.0
    (_, _), (width, height), _ = cv2.minAreaRect(array)
    return float(min(width, height))


IOU = 0.50  # a polygon is a duplicate when its IoU with a kept same-label polygon exceeds this
EPS = 1e-10  # tolerance of the self-intersection test


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _self_intersecting(points: np.ndarray) -> bool:
    """Whether non-adjacent edges cross or touch, a vertex repeats, or collinear non-adjacent edges overlap."""
    a = np.asarray(points, float)
    e = np.roll(a, -1, axis=0) - a
    den = _cross(e[:, None], e[None])
    delta = a[None] - a[:, None]
    good = abs(den) > 1e-12
    safe = np.where(good, den, 1.0)
    t, u = _cross(delta, e[None]) / safe, _cross(delta, e[:, None]) / safe
    ii, jj = np.indices(good.shape)
    nonadjacent = (jj > ii + 1) & ~((ii == 0) & (jj == len(a) - 1))
    proper = good & nonadjacent & (t >= -EPS) & (t <= 1 + EPS) & (u >= -EPS) & (u <= 1 + EPS)
    repeated = len(np.unique(a, axis=0)) != len(a)
    collinear = ~good & (abs(_cross(delta, e[:, None])) < EPS) & nonadjacent
    hi = np.minimum(np.maximum(a, a + e)[:, None], np.maximum(a, a + e)[None])
    lo = np.maximum(np.minimum(a, a + e)[:, None], np.minimum(a, a + e)[None])
    overlap = (hi - lo).max(axis=2) > EPS
    return bool(proper.any() or repeated or (collinear & overlap & ((hi - lo).min(axis=2) >= -EPS)).any())


def _intervals(p: np.ndarray, x: float) -> list[tuple[float, float]]:
    """Even-odd y intervals inside ``p`` on the vertical line at ``x``, which must differ from every vertex x."""
    end = np.roll(p, -1, 0)
    use = (np.minimum(p[:, 0], end[:, 0]) < x) & (x < np.maximum(p[:, 0], end[:, 0]))
    a, b = p[use], end[use]
    ys = np.sort(a[:, 1] + (x - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0]))
    if len(ys) % 2:
        raise ValueError('odd number of edge crossings in a vertical slab')
    return [(float(lo), float(hi)) for lo, hi in ys.reshape(-1, 2) if hi - lo > 1e-12]


def _intersect_intervals(a, b):
    """Intersection of two sorted lists of disjoint intervals."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _slab_area(polygons: Sequence[np.ndarray]) -> float:
    """Exact area of the intersection of the polygons' even-odd interiors."""
    polys = [np.asarray(p, float) for p in polygons]
    starts = np.concatenate(polys)
    ends = np.concatenate([np.roll(p, -1, 0) for p in polys])
    e = ends - starts
    den = _cross(e[:, None], e[None])
    delta = starts[None] - starts[:, None]
    good = abs(den) > 1e-12
    safe = np.where(good, den, 1.0)
    t, u = _cross(delta, e[None]) / safe, _cross(delta, e[:, None]) / safe
    good &= (t > 0) & (t < 1) & (u > 0) & (u < 1) & np.triu(np.ones_like(good), 1)
    ix = np.nonzero(good)
    xs = np.unique(np.r_[starts[:, 0], starts[ix[0], 0] + t[ix] * e[ix[0], 0]])
    result = 0.0
    # inside a slab the covered length is linear in x, so its value at the middle times the width is exact
    for left, right in zip(xs[:-1], xs[1:]):
        if right - left <= 1e-12:
            continue
        groups = [_intervals(p, (left + right) / 2) for p in polys]
        current = groups[0]
        for group in groups[1:]:
            current = _intersect_intervals(current, group)
        result += (right - left) * sum(b - a for a, b in current)
    return max(0.0, float(result))


class Ring:
    """Polygon for exact IoU: closing and consecutive repeats dropped, oriented to a non-negative signed area."""

    def __init__(self, points):
        p = np.asarray(points, float)
        if len(p) > 1 and np.array_equal(p[0], p[-1]):
            p = p[:-1]
        if len(p) > 1:
            p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
        signed = float(_cross(p, np.roll(p, -1, 0)).sum() / 2)
        if signed < 0:
            p = p[::-1]
        self.p = p
        self.lo, self.hi = p.min(0), p.max(0)
        edges = np.roll(p, -1, 0) - p
        candidate = bool(len(p) >= 3 and np.all(_cross(edges, np.roll(edges, -1, 0)) >= -1e-9) and abs(signed) > 1e-9)
        # equal turn signs alone accept a pentagram, so every vertex must also lie on the inner side of every edge
        self.convex = bool(candidate and len(np.unique(p, axis=0)) == len(p)
                           and np.all(_cross(edges[:, None], p[None] - p[:, None]) >= -1e-9))
        self.complex = False if self.convex else _self_intersecting(p)
        self.area = _slab_area([p]) if self.complex else abs(signed)


def intersection_area(a: Ring, b: Ring) -> float:
    if np.any(np.minimum(a.hi, b.hi) <= np.maximum(a.lo, b.lo)):
        return 0.0
    if not a.complex and b.convex:
        area = shoelace_area(clip_convex(a.p, b.p))
    elif not b.complex and a.convex:
        area = shoelace_area(clip_convex(b.p, a.p))
    else:
        area = _slab_area([a.p, b.p])
    return min(area, a.area, b.area)


def keep_indices(polygons: Sequence, labels: Sequence[str], scores: Sequence[float],
                 iou: float = IOU) -> tuple[list[int], list[int]]:
    """Greedy class-aware NMS with exact polygon IoU; return ascending (kept, removed) indices."""
    rings = [Ring(p) for p in polygons]
    order = sorted(range(len(rings)), key=lambda i: (-float(scores[i]), -rings[i].area, i))
    kept: list[int] = []
    removed: list[int] = []
    overlaps: dict[tuple[int, int], float] = {}
    for i in order:
        duplicate = False
        for j in kept:
            if labels[i] != labels[j]:
                continue
            key = (min(i, j), max(i, j))
            if key not in overlaps:
                overlaps[key] = intersection_area(rings[i], rings[j])
            x = overlaps[key]
            if x and x / (rings[i].area + rings[j].area - x) > iou:
                duplicate = True
                break
        (removed if duplicate else kept).append(i)
    return sorted(kept), sorted(removed)
