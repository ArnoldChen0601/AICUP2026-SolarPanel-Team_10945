"""Mask vertex recovery: moves quadrilateral edges onto the annotation vertices read from the black background.
Forward model: the non-black region is the PIL fill of the annotation polygons with their vertices floored to integers;
``recover`` inverts it on the visible edges, ``rebuild`` puts each well-fitted edge through its end-cell centres."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from solarpanel.geometry import polygons


CONVENTION = 0.5  # px added to a recovered integer cell: its centre, the mean of a sub-pixel vertex uniform on it
FIT_MIN = 0.98  # least share of an edge's scanned columns the recovered fill must reproduce for the edge to move
HALF = 3  # px scanned on each side of the pixel that an edge line crosses
VISIBLE_SHARE = 0.6  # least share of columns over the middle 84 % of an edge with a transition, for a visible edge
MAX_STEP = 3  # px per coordinate: largest move of a vertex from floor(points) in the coordinate ascent
MAX_MOVE = 4.0  # px; largest vertex move of a rebuilt quadrilateral
# IR only, px added to x (left, right) or y (top, bottom) of each edge not moved onto a recovered line: per-side
# medians of annotation minus prediction over such edges of out-of-fold Training IR objects with sub-pixel annotations.
IR_SIDE_SHIFTS = {'L': 0.155, 'R': 0.199, 'T': 0.143, 'B': 0.318}


def edge_frame(q: np.ndarray, i: int):
    """(start vertex, unit tangent, unit normal pointing away from the vertex mean, length) of edge ``i`` of ``q``."""
    a, b = q[i], q[(i + 1) % len(q)]
    e = b - a
    length = float(np.linalg.norm(e))
    t = e / max(length, 1e-9)
    n = np.array([t[1], -t[0]])
    if float(n @ ((a + b) / 2 - q.mean(0))) < 0:
        n = -n
    return a, t, n, length


def scan_edge(mask: np.ndarray, a, t, n, length: float, f0: float, f1: float, need: float):
    """(``vert``: the columns are x, for a top or bottom edge; column indices; scanned pixel indices, inside first;
    index in ``rows[:, 1:]`` of the first black pixel) of the edge's columns between fractions ``f0`` and ``f1``,
    inside the image, that turn non-black to black outward; None when fewer than max(4, ``need`` x all columns) do."""
    h, w = mask.shape
    vert = abs(n[1]) >= abs(n[0])
    ax, ay = (0, 1) if vert else (1, 0)
    if abs(t[ax]) < 1e-6:
        return None
    s0, s1 = a[ax] + f0 * length * t[ax], a[ax] + f1 * length * t[ax]
    lo, hi = min(s0, s1), max(s0, s1)
    cols = np.arange(int(np.ceil(lo - 0.5)), int(np.floor(hi - 0.5)) + 1)
    if len(cols) < 4:
        return None
    pos = a[ay] + (cols + 0.5 - a[ax]) / t[ax] * t[ay]
    sign = 1 if n[ay] > 0 else -1
    rows = np.floor(pos)[:, None].astype(int) + sign * np.arange(-HALF, HALF + 1)[None, :]
    extent, other = (h, w) if vert else (w, h)
    inside = (rows >= 0) & (rows < extent) & (cols[:, None] >= 0) & (cols[:, None] < other)
    rr = np.clip(rows, 0, extent - 1)
    cc = np.clip(np.broadcast_to(cols[:, None], rows.shape), 0, other - 1)
    v = (mask[rr, cc] if vert else mask[cc, rr]) & inside
    black = ~v[:, 1:]
    ok = v[:, 0] & black.any(1) & inside.all(1)
    if ok.sum() < max(4, need * len(cols)):
        return None
    return vert, cols[ok], rows[ok], black.argmax(1)[ok]


def _outermost(rendered: np.ndarray, x0: int, y0: int, vert: bool, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    h, w = rendered.shape
    if vert:
        yy, xx = rows - y0, np.broadcast_to(cols[:, None], rows.shape) - x0
    else:
        xx, yy = rows - x0, np.broadcast_to(cols[:, None], rows.shape) - y0
    ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    v = np.zeros(rows.shape, bool)
    v[ok] = rendered[yy[ok], xx[ok]]
    black = ~v[:, 1:]
    return np.where(v[:, 0] & black.any(1), black.argmax(1), -1)


def render(quad: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    image = Image.new('1', (w, h), 0)
    ImageDraw.Draw(image).polygon([(int(x) - x0, int(y) - y0) for x, y in quad], fill=1)
    return np.asarray(image, dtype=bool)


def recover(points, mask: np.ndarray):
    """(integer 4 x 2 vertices, {visible edge: (end_a, end_b, fit)}) of 4-vertex ``points``, or None without a visible
    edge. fit is the best share of the edge's scanned columns that the fill reproduces; end_a and end_b are the mean
    end vertices over the moves of at most 1 px per coordinate that tie for it."""
    p = np.asarray(points, float)
    visible = {}
    for e in range(4):
        a, t, n, length = edge_frame(p, e)
        if scan_edge(mask, a, t, n, length, 0.08, 0.92, VISIBLE_SHARE) is not None:
            visible[e] = scan_edge(mask, a, t, n, length, 0.02, 0.98, 0.0)
    if not visible:
        return None
    q = np.floor(p).astype(int)
    base = q.copy()
    # Raster window with an 8 px margin, more than any vertex moves (MAX_STEP + 1 px).
    x0, y0 = int(q[:, 0].min()) - 8, int(q[:, 1].min()) - 8
    w, h = int(q[:, 0].max()) - x0 + 9, int(q[:, 1].max()) - y0 + 9

    def edge_score(r, s):
        return int((_outermost(r, x0, y0, *s[:3]) == s[3]).sum())

    def score(qq):
        r = render(qq, x0, y0, w, h)
        return sum(edge_score(r, s) for s in visible.values())

    best = score(q)
    free = sorted(set(visible) | {(e + 1) % 4 for e in visible})
    groups = [[v] for v in free] + [[e, (e + 1) % 4] for e in sorted(visible)]
    for _ in range(10):
        moved = False
        for group in groups:
            top, top_q = best, None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    qq = q.copy()
                    qq[group] += [dx, dy]
                    if np.abs(qq - base).max() > MAX_STEP:
                        continue
                    s = score(qq)
                    if s > top:
                        top, top_q = s, qq
            if top_q is not None:
                q, best, moved = top_q, top, True
        if not moved:
            break
    steps = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    ends = {}
    for e, s in sorted(visible.items()):
        top, tied = -1, []
        for d1 in steps:
            for d2 in steps:
                qq = q.copy()
                qq[e] += d1
                qq[(e + 1) % 4] += d2
                sc = edge_score(render(qq, x0, y0, w, h), s)
                if sc > top:
                    top, tied = sc, [(qq[e].copy(), qq[(e + 1) % 4].copy())]
                elif sc == top:
                    tied.append((qq[e].copy(), qq[(e + 1) % 4].copy()))
        ends[e] = (np.mean([x[0] for x in tied], 0), np.mean([x[1] for x in tied], 0), top / max(len(s[3]), 1))
    return q, ends


def is_strictly_convex(p: np.ndarray) -> bool:
    d = np.roll(p, -1, 0) - p
    c = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
    return bool((c > 0).all() or (c < 0).all())


def refine_polygon(points, mask: np.ndarray, modality: str):
    """``rebuild`` with ``recover``'s ends; (None, 0, None) unless ``points`` is a strictly convex quadrilateral."""
    p = np.asarray(points, float)
    shifts = IR_SIDE_SHIFTS if modality == 'IR' else {}
    if len(p) != 4 or not is_strictly_convex(p):
        return None, 0, None
    found = recover(p, mask)
    if found is None and not shifts:
        return None, 0, None
    return rebuild(p, {} if found is None else found[1], modality)


def edge_side(p: np.ndarray, e: int) -> tuple[str, bool]:
    """(``L``, ``R``, ``T`` or ``B`` by the outward normal of edge ``e``, whether it is steep: abs(dy) >= abs(dx))."""
    _, t, n, _ = edge_frame(p, e)
    steep = abs(t[1]) >= abs(t[0])
    return (('R' if n[0] > 0 else 'L') if steep else ('B' if n[1] > 0 else 'T')), steep


def _quad(p: np.ndarray, lines: list):
    new = []
    for i in range(4):
        v = polygons.line_intersection(lines[i - 1], lines[i])
        if v is None:
            return None
        new.append(v)
    new = np.array(new)
    if not is_strictly_convex(new) or np.linalg.norm(new - p, axis=1).max() > MAX_MOVE:
        return None
    return new


def rebuild(p: np.ndarray, ends: dict, modality: str):
    """(quadrilateral, edge count, mean fit) of ``p``: each ``ends`` edge of fit >= ``FIT_MIN`` goes through its
    end-cell centres and, for IR, the other edges shift by ``IR_SIDE_SHIFTS``; (None, 0, None) without a rebuild."""
    shifts = IR_SIDE_SHIFTS if modality == 'IR' else {}
    used = {e: v for e, v in ends.items() if v[2] >= FIT_MIN}
    if not used and not shifts:
        return None, 0, None
    c = CONVENTION
    frames = [(a.copy(), t.copy()) for a, t, _, _ in (edge_frame(p, e) for e in range(4))]
    lines, replaced = list(frames), set()
    for e, (end_a, end_b, _) in used.items():
        direction = end_b - end_a
        if np.linalg.norm(direction) >= 1:
            lines[e] = (end_a + c, direction / np.linalg.norm(direction))
            replaced.add(e)
    new = _quad(p, lines) if used else None
    fit = float(np.mean([v[2] for v in used.values()])) if used else None
    if shifts:
        if new is None:
            lines, replaced = list(frames), set()
        shifted = 0
        for e in range(4):
            if e in replaced:
                continue
            side, steep = edge_side(p, e)
            s = shifts.get(side, 0.0)
            if s:
                a, t = lines[e]
                lines[e] = (a + (np.array([s, 0.0]) if steep else np.array([0.0, s])), t)
                shifted += 1
        moved = _quad(p, lines) if shifted else None
        if moved is not None:
            return moved, (len(used) if new is not None else 0) + shifted, fit
    if new is None:
        return None, 0, None
    return new, len(used), fit


def refine_objects(objects: Sequence[dict], mask: np.ndarray, modality: str, size,
                   tally: dict | None = None) -> list[dict]:
    """Objects of one image with refined points; a changed object is a new dict, an unchanged one the same dict."""
    out = []
    for obj in objects:
        new, moved, fit = refine_polygon(obj['points'], mask, modality)
        if tally is not None:
            tally['polygons'] = tally.get('polygons', 0) + 1
            tally['moved'] = tally.get('moved', 0) + int(new is not None)
            tally['edges_moved'] = tally.get('edges_moved', 0) + moved
        if new is None:
            out.append(obj)
        else:
            obj = dict(obj)
            obj['points'] = polygons.output_ring(new.tolist(), size)
            out.append(obj)
    return out


def apply(view, submission: dict) -> tuple[dict, dict]:
    """(new submission with refined coordinates, report); ``submission`` is not modified."""
    view = Path(view)
    out, report = {}, {}
    for key, objects in submission.items():
        modality = 'EO' if '/EO/' in key else 'IR'
        path = view / key
        tally = report.setdefault(modality, {})
        if not objects:
            out[key] = objects
            continue
        mask = polygons.nonblack_mask(path, polygons.MASK_REFINEMENT_PARAMS[modality]['T'])
        out[key] = refine_objects(objects, mask, modality, polygons.image_size(str(path)), tally)
    return out, dict(counts=report)
