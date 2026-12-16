"""EO edge offsets: hidden row seams move ``THETA`` px in y, and sides revealed by the mask move outward.
Row seams: EO frames paired with a pseudo-colour IR frame; revealed sides: EO frames paired with a gray IR frame.
Input: the submission and the EO frames' non-black masks. Output: a new submission and a report per step."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.eo import junctions
from solarpanel.geometry import mask_vertex, polygons


THETA = -0.80  # px in y (negative: up) added to both edges of a hidden row seam
MAX_MOVE = 1.0  # px: largest vertex move; a larger one leaves the seam or side unchanged
MAX_SEPARATION = 3.0  # px: largest y distance between the facing edges of a seam
MIN_OVERLAP = 8.0  # px: least x overlap of the facing edges of a seam
MAX_VISIBLE = 0.1


def visible_share(mask, p, e, f0=0.08, f1=0.92, half=mask_vertex.HALF) -> float:
    """Share of pixel lines across the ``f0``-``f1`` part of edge ``e`` of ``p`` turning non-black to black outward."""
    a, t, n, length = mask_vertex.edge_frame(p, e)
    h, w = mask.shape
    vert = abs(n[1]) >= abs(n[0])
    ax, ay = (0, 1) if vert else (1, 0)
    if abs(t[ax]) < 1e-6:
        return 0.0
    s0, s1 = a[ax] + f0 * length * t[ax], a[ax] + f1 * length * t[ax]
    lo, hi = min(s0, s1), max(s0, s1)
    cols = np.arange(int(np.ceil(lo - 0.5)), int(np.floor(hi - 0.5)) + 1)
    if len(cols) < 2:
        return 0.0
    pos = a[ay] + (cols + 0.5 - a[ax]) / t[ax] * t[ay]
    sign = 1 if n[ay] > 0 else -1
    rows = np.floor(pos)[:, None].astype(int) + sign * np.arange(-half, half + 1)[None, :]
    extent, other = (h, w) if vert else (w, h)
    inside = (rows >= 0) & (rows < extent) & (cols[:, None] >= 0) & (cols[:, None] < other)
    rr = np.clip(rows, 0, extent - 1)
    cc = np.clip(np.broadcast_to(cols[:, None], rows.shape), 0, other - 1)
    v = (mask[rr, cc] if vert else mask[cc, rr]) & inside
    black = ~v[:, 1:]
    ok = v[:, 0] & black.any(1) & inside.all(1)
    return float(ok.mean())


def side_edge_index(p, side):
    for e in range(4):
        if mask_vertex.edge_side(p, e)[0] == side:
            return e
    return None


def _y_at(p0, p1, x):
    return p0[1] + (x - p0[0]) / (p1[0] - p0[0]) * (p1[1] - p0[1])


def _intersect(P, Q, A, B):
    d1, d2 = Q - P, B - A
    m = np.array([d1, -d2]).T
    if abs(np.linalg.det(m)) < 1e-9:
        return None
    return P + np.linalg.solve(m, A - P)[0] * d1


def row_seams(quads):
    """(i, j) pairs where the bottom edge of ``quads[i]`` faces the top edge of ``quads[j]``; skips None entries."""
    E = [junctions.classify_edges(q) if q is not None else None for q in quads]
    out = []
    for i, ei in enumerate(E):
        if ei is None:
            continue
        a0, a1 = np.asarray(ei['B'][0], float), np.asarray(ei['B'][1], float)
        for j, ej in enumerate(E):
            if j == i or ej is None:
                continue
            b0, b1 = np.asarray(ej['T'][0], float), np.asarray(ej['T'][1], float)
            lo, hi = max(a0[0], b0[0]), min(a1[0], b1[0])
            if hi - lo < MIN_OVERLAP or hi - lo < 0.5 * min(a1[0] - a0[0], b1[0] - b0[0]):
                continue
            m = 0.5 * (lo + hi)
            if abs(_y_at(b0, b1, m) - _y_at(a0, a1, m)) > MAX_SEPARATION:
                continue
            out.append((i, j))
    return out


def repair_image(objects: list[dict[str, Any]], mask: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(objects, counts) of one EO frame with hidden row seams moved ``THETA`` px in y; ``objects`` if none moves."""
    counts = dict(seams=0, hidden=0, held=0, multi=0, capped=0, nonconvex=0, moved_seams=0, moved_objects=0,
                  max_move=0.0)
    idx = [k for k, o in enumerate(objects) if o['label'] == 'solar_panel' and len(o['points']) == 4]
    raw_quads = [np.asarray(objects[k]['points'], float) for k in idx]
    quads = [q if junctions.classify_edges(q) is not None else None for q in raw_quads]
    seams = row_seams(quads)
    counts['seams'] = len(seams)
    cnt: dict = {}
    for i, j in seams:
        cnt[(i, 'B')] = cnt.get((i, 'B'), 0) + 1
        cnt[(j, 'T')] = cnt.get((j, 'T'), 0) + 1
    held = set()
    for r in junctions.junction_steps(mask, raw_quads):
        if r['side'] in ('L', 'R') and r['prot'] in ('A', 'B'):
            held.add((r['ia'], r['ib']))
    newq = {k: q.copy() for k, q in enumerate(quads) if q is not None}
    touched = set()
    for i, j in seams:
        if cnt[(i, 'B')] > 1 or cnt[(j, 'T')] > 1:
            counts['multi'] += 1
            continue
        ei, ej = side_edge_index(quads[i], 'B'), side_edge_index(quads[j], 'T')
        if ei is None or ej is None:
            continue
        if not (visible_share(mask, quads[i], ei) < MAX_VISIBLE and visible_share(mask, quads[j], ej) < MAX_VISIBLE):
            continue
        counts['hidden'] += 1
        if (i, j) in held:
            counts['held'] += 1
            continue
        prop = {}
        ok = True
        for m_, e_ in ((i, ei), (j, ej)):
            p = newq[m_]
            k0, k1 = e_, (e_ + 1) % 4
            A, B = p[k0] + np.array([0.0, THETA]), p[k1] + np.array([0.0, THETA])
            # each end of the edge slides along its other edge onto the shifted line
            for k, nb in ((k0, (k0 - 1) % 4), (k1, (k1 + 1) % 4)):
                X = _intersect(p[k], p[nb], A, B)
                if X is None or np.linalg.norm(X - p[k]) > MAX_MOVE:
                    ok = False
                    break
                prop[(m_, k)] = X
            if not ok:
                break
        if not ok:
            counts['capped'] += 1
            continue
        trial = {m_: newq[m_].copy() for m_ in (i, j)}
        for (m_, k), X in prop.items():
            trial[m_][k] = X
        if any(junctions.classify_edges(trial[m_]) is None or not mask_vertex.is_strictly_convex(trial[m_])
               for m_ in (i, j)):
            counts['nonconvex'] += 1
            continue
        for (m_, k), X in prop.items():
            counts['max_move'] = max(counts['max_move'], float(np.linalg.norm(X - newq[m_][k])))
            newq[m_][k] = X
        touched.add(i)
        touched.add(j)
        counts['moved_seams'] += 1
    if not touched:
        return objects, counts
    pos = {k: n for n, k in enumerate(idx)}
    out = []
    for k, o in enumerate(objects):
        if k in pos and pos[k] in touched:
            q = newq[pos[k]]
            out.append({**o, 'points': [[round(float(x), 3), round(float(y), 3)] for x, y in q]})
            counts['moved_objects'] += 1
        else:
            out.append(o)
    return out, counts


def offset_row_seams(view, built: dict[str, list[dict[str, Any]]]
                     ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """(new submission dict, report): ``repair_image`` on every EO frame paired with a pseudo-colour IR frame."""
    view = Path(view)
    threshold = polygons.MASK_REFINEMENT_PARAMS['EO']['T']
    out = dict(built)
    report: dict[str, Any] = dict(theta=THETA, frames=0, frames_changed=0, seams=0, hidden=0, held=0, multi=0, capped=0,
                                  nonconvex=0, moved_seams=0, moved_objects=0, max_move=0.0)
    for key in sorted(k for k in built if '/EO/' in k):
        if not is_pseudo_colour(view / key.replace('/EO/', '/IR/')):
            continue
        report['frames'] += 1
        new, c = repair_image(built[key], polygons.nonblack_mask(view / key, threshold))
        for name in ('seams', 'hidden', 'held', 'multi', 'capped', 'nonconvex', 'moved_seams', 'moved_objects'):
            report[name] += c[name]
        report['max_move'] = max(report['max_move'], c['max_move'])
        if c['moved_seams']:
            out[key] = new
            report['frames_changed'] += 1
    return out, report


OUTWARD = dict(T=(0.0, -1.0), B=(0.0, 1.0), L=(-1.0, 0.0), R=(1.0, 0.0))  # outward unit vector per side (y down)

# px outward: from the posterior median (the line through the cell centres) to the 0.6 quantile, the optimum under the
# official score, of an edge whose two ends lie independently and uniformly in their 1 px cells
REVEALED_SHIFT = 0.07
REVEALED_MIN_VISIBLE = 0.6
REVEALED_LABELS = ('solar_panel', 'crack')
BORDER_GUARD = 1.5  # px: least distance of a side's midpoint from the image border, across the side


def move_side(q: np.ndarray, side: str, shift) -> tuple[np.ndarray | None, str, float]:
    """Translate side ``side`` of ``q`` by ``shift`` (dx, dy in px), each end sliding along its other edge."""
    e = side_edge_index(q, side)
    if e is None:
        return None, 'noside', 0.0
    k0, k1 = e, (e + 1) % 4
    s = np.asarray(shift, float)
    A, B = q[k0] + s, q[k1] + s
    new = q.copy()
    largest = 0.0
    for k, nb in ((k0, (k0 - 1) % 4), (k1, (k1 + 1) % 4)):
        X = _intersect(q[k], q[nb], A, B)
        if X is None:
            return None, 'degenerate', 0.0
        d = float(np.linalg.norm(X - q[k]))
        if d > MAX_MOVE:
            return None, 'capped', d
        largest = max(largest, d)
        new[k] = X
    if junctions.classify_edges(new) is None or not mask_vertex.is_strictly_convex(new):
        return None, 'nonconvex', largest
    return new, 'moved', largest


def shift_image(objects: list[dict[str, Any]], mask: np.ndarray, plan,
                labels=('solar_panel',)) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """(objects, counts, rows) of one frame after moving the sides that ``plan`` picks; ``objects`` if none moves.
    ``plan(k, q, edge index by side, j)`` returns {side: (dx, dy)} for object ``k``."""
    counts = dict(candidates=0, moved=0, capped=0, nonconvex=0, noside=0, degenerate=0,
                  moved_objects=0, max_move=0.0)
    idx = [k for k, o in enumerate(objects) if o['label'] in labels and len(o['points']) == 4]
    quads = [np.asarray(objects[k]['points'], float) for k in idx]
    ok = [q if junctions.classify_edges(q) is not None else None for q in quads]
    rows = []
    wanted = {}
    for j, (k, q) in enumerate(zip(idx, ok)):
        if q is None:
            continue
        sides = plan(k, q, {s: side_edge_index(q, s) for s in 'TBLR'}, j)
        if sides:
            wanted[j] = sides
    if not wanted:
        return objects, counts, rows
    newq = {}
    for j, sides in sorted(wanted.items()):
        cur = ok[j].copy()
        changed = False
        for side in 'TBLR':
            if side not in sides:
                continue
            counts['candidates'] += 1
            new, status, d = move_side(cur, side, sides[side])
            rows.append(dict(k=idx[j], side=side, status=status, dx=float(sides[side][0]), dy=float(sides[side][1]),
                             move=d))
            counts[status] += 1
            if status == 'moved':
                cur = new
                changed = True
                counts['max_move'] = max(counts['max_move'], d)
        if changed:
            newq[j] = cur
    if not newq:
        return objects, counts, rows
    out = list(objects)
    for j, q in newq.items():
        out[idx[j]] = {**objects[idx[j]], 'points': [[round(float(x), 3), round(float(y), 3)] for x, y in q]}
        counts['moved_objects'] += 1
    return out, counts, rows


def gray_group(view, keys) -> list[str]:
    view = Path(view)
    out = []
    for key in sorted(k for k in keys if '/EO/' in k):
        twin = view / key.replace('/EO/', '/IR/')
        if twin.is_file() and not is_pseudo_colour(twin):
            out.append(key)
    return out


def _midpoint_clear(q, e, side, h, w) -> bool:
    mid = (q[e] + q[(e + 1) % 4]) / 2
    if side in 'LR':
        return min(mid[0], w - mid[0]) >= BORDER_GUARD
    return min(mid[1], h - mid[1]) >= BORDER_GUARD


def revealed_edge_plan(mask):
    """Plan for ``shift_image`` that moves every revealed side ``REVEALED_SHIFT`` px outward."""
    h, w = mask.shape

    def plan(k, q, eidx, j):
        out = {}
        for side in 'TBLR':
            e = eidx[side]
            if e is None or not _midpoint_clear(q, e, side, h, w):
                continue
            if visible_share(mask, q, e) >= REVEALED_MIN_VISIBLE:
                out[side] = (REVEALED_SHIFT * OUTWARD[side][0], REVEALED_SHIFT * OUTWARD[side][1])
        return out
    return plan


def offset_revealed_edges(view, built: dict[str, list[dict[str, Any]]]
                          ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """(new submission dict, report): the revealed-side shift on every EO frame paired with a gray IR frame."""
    view = Path(view)
    threshold = polygons.MASK_REFINEMENT_PARAMS['EO']['T']
    out = dict(built)
    report = dict(frames=0, frames_changed=0, candidates=0, moved=0, capped=0, nonconvex=0, noside=0,
                  degenerate=0, moved_objects=0, max_move=0.0, delta=REVEALED_SHIFT,
                  min_visible=REVEALED_MIN_VISIBLE, labels=list(REVEALED_LABELS), moved_by_label={})
    for key in gray_group(view, built):
        report['frames'] += 1
        mask = polygons.nonblack_mask(view / key, threshold)
        new, c, rows = shift_image(built[key], mask, revealed_edge_plan(mask), labels=REVEALED_LABELS)
        for name in ('candidates', 'moved', 'capped', 'nonconvex', 'noside', 'degenerate', 'moved_objects'):
            report[name] += c[name]
        report['max_move'] = max(report['max_move'], c['max_move'])
        for r in rows:
            if r['status'] == 'moved':
                lab = built[key][r['k']]['label']
                report['moved_by_label'][lab] = report['moved_by_label'].get(lab, 0) + 1
        if c['moved_objects']:
            out[key] = new
            report['frames_changed'] += 1
    return out, report
