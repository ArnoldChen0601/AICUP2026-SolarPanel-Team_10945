"""EO strip lines and junction corners: mask-read moves of the vertices of EO ``solar_panel`` quadrilaterals.
Strip lines (EO frames paired with a pseudo-colour IR frame) put column sides on robust column lines and close row
seams; junction corners (all EO frames) move a corner along its side to the cell centre of an outline step or notch."""
from __future__ import annotations

import collections
import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.geometry import mask_vertex, polygons


# px: a notch centre must lie within K of the predicted junction x_j, a step's break column b in [x_j - K - 1, x_j + K]
K = 12
SPAN = 45  # px: outline profile read on each side of a junction
MIN_LEN = 10  # px
MAX_SLOPE = 0.04
MIN_JUMP = 0.75  # px: smallest step height between the two outline segments
SSE_RATIO = 0.5
MIN_EDGE = 16  # px
MAX_TANGENTIAL = 2.5  # px
MAX_EUCLIDEAN = 3.0  # px
UNMOVED_TOL = 1.5  # px: a corner moves only while some current vertex lies within this distance of its input position
THRESHOLD = polygons.MASK_REFINEMENT_PARAMS['EO']['T']  # non-black: largest RGB channel above this
# T, B, L, R: top, bottom, left, right; prot: A or B (that module protrudes), N (notch), 0 (no single clear step)
SIDES = ('T', 'B', 'L', 'R')
COL_GAP = 0.5  # a module starts a new column when its centre x is over this many median widths past the column's mean
MIN_COL = 3
MIN_TABLE = 6
STRAIGHT = 1.0  # px: largest residual of a straight left or right table outline
STEP_RATE = 0.05
MIN_JUNC = 3
TRIM = 20
ROW_GAP = 6.0  # px
MAX_MOVE = 3.0  # px: largest vertex move of the strip passes
MIN_CORNERS = 100
CAP = 2.5  # px: a corner reading counts when the column line passes within this distance of the current corner
VIS_BLACK = 0.25
GUARD_SHARE = 0.5
GUARD_END = 2  # px
GUARD_HALF = 5  # px


def classify_edges(q):
    """{side: (lo end, hi end, length px, outward unit normal)} of a (4, 2) quadrilateral, or None; ends are ordered
    by x on T and B, by y on L and R."""
    q = np.asarray(q, float)
    if q.shape != (4, 2):
        return None
    c = q.mean(0)
    angle = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(angle)]
    out = {}
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = b - a
        length = np.linalg.norm(t)
        if length < 4:
            return None
        n = np.array([t[1], -t[0]]) / length
        if np.dot(n, (a + b) / 2 - c) < 0:
            n = -n
        if abs(n[1]) >= abs(n[0]):
            side = 'B' if n[1] > 0 else 'T'
            lo, hi = (a, b) if a[0] <= b[0] else (b, a)
        else:
            side = 'R' if n[0] > 0 else 'L'
            lo, hi = (a, b) if a[1] <= b[1] else (b, a)
        if side in out:
            return None
        out[side] = (lo, hi, length, n)
    return out if len(out) == 4 else None


def _canon(mask, side):
    """(mask, point map, tangent axis) flipped or transposed so that ``side`` faces up and reads like a top side."""
    if side == 'T':
        return mask, (lambda p: p), 'x'
    if side == 'B':
        height = mask.shape[0]
        return mask[::-1, :], (lambda p: np.array([p[0], height - p[1]])), 'x'
    if side == 'L':
        return mask.T, (lambda p: np.array([p[1], p[0]])), 'y'
    width = mask.shape[1]
    return mask.T[::-1, :], (lambda p: np.array([p[1], width - p[0]])), 'y'


def top_profile(m, x0, x1, yfun, half=6):
    """(columns, first non-black row) for the integer columns in [x0, x1] of the canonical mask ``m`` near ``yfun``;
    nan when the search window leaves the mask or its top row is non-black, -inf when it is all black."""
    height, width = m.shape
    xs = np.arange(max(int(np.ceil(x0)), 0), min(int(np.floor(x1)), width - 1) + 1)
    ys = np.full(len(xs), np.nan)
    for k, x in enumerate(xs):
        yc = int(np.floor(yfun(x + 0.5)))
        r0, r1 = yc - half, yc + half
        if r0 < 1 or r1 >= height:
            continue
        col = m[r0 - 1:r1 + 1, x]
        if col[0]:
            continue
        nz = np.flatnonzero(col)
        if len(nz) == 0:
            ys[k] = -np.inf
            continue
        ys[k] = r0 - 1 + nz[0]
    return xs, ys


def _fit(x, y):
    if len(x) < 2 or np.ptp(x) == 0:
        return 0.0, float(np.mean(y)), float(np.sum((y - np.mean(y)) ** 2))
    a = np.stack([x, np.ones_like(x)], 1).astype(float)
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    r = y - a @ coef
    return float(coef[0]), float(coef[1]), float(r @ r)


def junction_steps(mask, quads):
    """Junction readings of adjacent quadrilaterals along each outline side: dicts with ``side``, ``ia``, ``ib`` (after
    ``ia`` along the side), ``prot``, the current corners ``predA``, ``predB`` and the read cell centres ``est`` (A, B)
    or ``estA``, ``estB`` (N), all image coordinates along the side: x on T and B, y on L and R."""
    edges = [classify_edges(q) for q in quads]
    out = []
    n = len(quads)
    centres = np.array([np.mean(q, 0) if e is not None else [np.nan, np.nan] for q, e in zip(quads, edges)])
    for side in SIDES:
        m, tf, tangent = _canon(mask, side)
        for ia in range(n):
            if edges[ia] is None:
                continue
            lo_a, hi_a, la, _ = edges[ia][side]
            a_lo, a_hi = tf(lo_a), tf(hi_a)
            if a_lo[0] > a_hi[0]:
                a_lo, a_hi = a_hi, a_lo
            d = np.linalg.norm(centres - centres[ia], axis=1)
            for ib in np.flatnonzero(d < 2.2 * la + 5):
                if ib == ia or edges[ib] is None:
                    continue
                lo_b, hi_b, lb, _ = edges[ib][side]
                b_lo, b_hi = tf(lo_b), tf(hi_b)
                if b_lo[0] > b_hi[0]:
                    b_lo, b_hi = b_hi, b_lo
                # b continues a along the side: b starts near the end of a, and the two barely overlap
                if abs(b_lo[0] - a_hi[0]) > 0.15 * min(la, lb) + 2 or abs(b_lo[1] - a_hi[1]) > 0.15 * min(la, lb) + 3:
                    continue
                if b_hi[0] - a_lo[0] < 0.8 * (la + lb) * 0.9:
                    continue
                if min(la, lb) < MIN_LEN:
                    continue
                x_j = 0.5 * (a_hi[0] + b_lo[0])
                sa = (a_hi[1] - a_lo[1]) / max(a_hi[0] - a_lo[0], 1e-6)
                sb = (b_hi[1] - b_lo[1]) / max(b_hi[0] - b_lo[0], 1e-6)
                if abs(sa) > MAX_SLOPE * 6 or abs(sb) > MAX_SLOPE * 6:
                    continue

                def yfun(x, a_hi=a_hi, b_lo=b_lo, x_j=x_j, sa=sa, sb=sb):
                    return a_hi[1] + sa * (x - a_hi[0]) if x <= x_j else b_lo[1] + sb * (x - b_lo[0])

                wa, wb = min(SPAN, 0.8 * la), min(SPAN, 0.8 * lb)
                xs, ys = top_profile(m, x_j - wa, x_j + wb, yfun)
                if len(xs) < 16:
                    continue
                bad = np.isnan(ys)
                if bad.mean() > 0.1:
                    continue
                notch = np.isneginf(ys)
                rec = dict(side=side, ia=int(ia), ib=int(ib), tangent=tangent, predA=float(a_hi[0]),
                           predB=float(b_lo[0]), La=float(la), Lb=float(lb))
                if notch.any():
                    idx = np.flatnonzero(notch)
                    if (idx[0] == 0 or idx[-1] == len(xs) - 1 or (np.diff(idx) != 1).any()
                        or abs(xs[idx].mean() + 0.5 - x_j) > K):
                        continue
                    rec.update(prot='N', b=int(xs[idx[0] - 1]), estA=float(xs[idx[0] - 1] + 0.5),
                               estB=float(xs[idx[-1] + 1] + 0.5), jump=0.0, width=int(len(idx)))
                    out.append(rec)
                    continue
                ok = ~bad
                x, y = xs[ok].astype(float), ys[ok]
                _, _, sse1 = _fit(x, y)
                best = None
                for b in x[(x >= x_j - K - 1) & (x <= x_j + K)]:
                    left, right = x <= b, x > b
                    if left.sum() < 6 or right.sum() < 6:
                        continue
                    sl, cl, el = _fit(x[left], y[left])
                    sr, cr, er = _fit(x[right], y[right])
                    if best is None or el + er < best[0] - 1e-9:
                        best = (el + er, b, sl, cl, sr, cr)
                if best is None:
                    continue
                sse2, b, sl, cl, sr, cr = best
                jump = (sr * (b + 0.5) + cr) - (sl * (b + 0.5) + cl)
                if abs(sl) > MAX_SLOPE or abs(sr) > MAX_SLOPE:
                    continue
                raw = np.flatnonzero(np.diff(y) != 0)
                in_window = [i for i in raw if abs(x[i] + 0.5 - x_j) <= K + 1]
                rec.update(b=int(b), jump=float(jump), sse1=float(sse1), sse2=float(sse2), nsteps=len(in_window),
                           n=int(len(x)))
                if abs(jump) < MIN_JUMP or len(in_window) != 1 or x[in_window[0]] != b or sse2 > SSE_RATIO * sse1:
                    rec['prot'] = '0'
                    out.append(rec)
                    continue
                if jump > 0:   # A's segment is further out (smaller canonical y): A protrudes, its corner in column b
                    rec.update(prot='A', est=float(b + 0.5))
                else:          # B protrudes, its corner in column b + 1
                    rec.update(prot='B', est=float(b + 1.5))
                out.append(rec)
    return out


def snap_image(objects: list[dict[str, Any]], mask: np.ndarray,
               size: tuple[int, int]) -> tuple[list[dict[str, Any]], list[tuple], int]:
    """One EO frame: (objects with the junction corners moved, moves, number of candidate corners); a move is
    (object index, vertex index, old point, new point, side, prot)."""
    width, height = size
    idx = [i for i, o in enumerate(objects) if len(o['points']) == 4 and o['label'] == 'solar_panel']
    quads = [np.asarray(objects[i]['points'], float) for i in idx]
    edges = [classify_edges(q) for q in quads]
    new = [q.copy() for q in quads]
    moves = []
    candidates = 0
    for r in junction_steps(mask, quads):
        todo = []
        if r['prot'] == 'A':
            todo.append((r['ia'], 'hi', r['est']))
        elif r['prot'] == 'B':
            todo.append((r['ib'], 'lo', r['est']))
        elif r['prot'] == 'N':
            todo += [(r['ia'], 'hi', r['estA']), (r['ib'], 'lo', r['estB'])]
        ax = 0 if r['side'] in 'TB' else 1
        for i, end, est in todo:
            if edges[i] is None:
                continue
            lo, hi, _, _ = edges[i][r['side']]
            if min(edges[i]['T'][2], edges[i]['L'][2]) < MIN_EDGE:
                continue
            p = hi if end == 'hi' else lo
            other = lo if end == 'hi' else hi
            candidates += 1
            dt = est - p[ax]
            if abs(dt) > MAX_TANGENTIAL or abs(dt) < 1e-6:
                continue
            t = p - other
            if abs(t[ax]) < 1e-6:
                continue
            pn = np.round(p + dt * t / t[ax], 3)
            if np.linalg.norm(pn - p) > MAX_EUCLIDEAN:
                continue
            if pn[0] < 0 or pn[1] < 0 or pn[0] > width or pn[1] > height:
                continue
            v = int(np.argmin(np.linalg.norm(new[i] - p, axis=1)))
            if np.linalg.norm(new[i][v] - p) > UNMOVED_TOL:
                continue
            trial = new[i].copy()
            trial[v] = pn
            if not mask_vertex.is_strictly_convex(trial):
                continue
            new[i] = trial
            moves.append((idx[i], v, tuple(p), tuple(pn), r['side'], r['prot']))
    out = list(objects)
    for i, q in zip(idx, new):
        out[i] = dict(objects[i], points=q.tolist())
    return out, moves, candidates


def apply_junction_corners(
        view, built: dict[str, list[dict[str, Any]]], hold: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """(new submission dict, report) with the junction corners (``snap_image``) of every EO frame moved.
    With ``hold`` from ``apply_strip_lines``, anchor vertices keep their first-pass snapped positions; anchored objects
    that then are not strictly convex or leave the image, or that ``hold`` marks, revert to their first-pass snap."""
    view = Path(view)
    out = dict(built)
    report = dict(eo_images=0, candidates=0, vertices_moved=0, objects_moved=0, images_changed=0, by_type={})
    if hold:
        report['held'] = dict(images=0, reimposed=0, fallback_objects=0)
    for key in sorted(k for k in built if '/EO/' in k):
        objects = built[key]
        if not any(len(o['points']) == 4 and o['label'] == 'solar_panel' for o in objects):
            continue
        report['eo_images'] += 1
        image = cv2.imread(str(view / key))
        size = (image.shape[1], image.shape[0])
        mask = polygons.nonblack_mask(view / key, THRESHOLD)
        new, moves, candidates = snap_image(objects, mask, size)
        report['candidates'] += candidates
        held = hold.get(key) if hold else None
        if held is not None:
            new = list(new)
            report['held']['images'] += 1
            for (j, v), pos in held['anchor'].items():
                p = [list(map(float, pt)) for pt in new[j]['points']]
                if tuple(p[v]) != pos:
                    p[v] = [pos[0], pos[1]]
                    new[j] = dict(new[j], points=p)
                    report['held']['reimposed'] += 1
            fallback = set(held['fallback'])
            for j in {j for (j, _) in held['anchor']}:
                q = np.asarray(new[j]['points'], float)
                if (not mask_vertex.is_strictly_convex(q) or not (q[:, 0] >= 0).all() or not (q[:, 1] >= 0).all()
                        or not (q[:, 0] <= size[0]).all() or not (q[:, 1] <= size[1]).all()):
                    fallback.add(j)
            for j in sorted(fallback):
                new[j] = held['orig'][j]
            report['held']['fallback_objects'] += len(fallback)
        if moves or (held is not None and new != list(objects)):
            out[key] = new
            report['vertices_moved'] += len(moves)
            report['objects_moved'] += len({m[0] for m in moves})
            report['images_changed'] += 1
            for m in moves:
                report['by_type'][m[5]] = report['by_type'].get(m[5], 0) + 1
    return out, report


def fit_line(points, iters=2):
    """(a, b) of the line x = a + b y through ``points``, refit ``iters`` times on the points within 2.5 sd, or None."""
    p = np.asarray(points, float)
    ok = np.ones(len(p), bool)
    coef = None
    for _ in range(iters + 1):
        if ok.sum() < 3:
            return None
        a = np.stack([np.ones(ok.sum()), p[ok, 1]], 1)
        coef = np.linalg.lstsq(a, p[ok, 0], rcond=None)[0]
        r = p[:, 0] - (coef[0] + coef[1] * p[:, 1])
        s = max(np.std(r[ok]), 0.3)
        ok = np.abs(r) < 2.5 * s
    return coef


def outline_straight(component):
    """{'L', 'R'}: (largest residual in px of a line fit to that outline, rows used); (nan, 0) when too short."""
    h, w = component.shape
    result = {}
    for name, arr in (('L', component.argmax(1).astype(float)),
                      ('R', (w - 1 - component[:, ::-1].argmax(1)).astype(float))):
        ok = component.any(1)
        yy = np.arange(h)[ok]
        xx = arr[ok]
        if len(yy) < 2 * TRIM + 20:
            result[name] = (np.nan, 0)
            continue
        yy, xx = yy[TRIM:-TRIM].astype(float), xx[TRIM:-TRIM]
        a = np.stack([yy, np.ones_like(yy)], 1)
        coef = np.linalg.lstsq(a, xx, rcond=None)[0]
        result[name] = (float(np.abs(xx - a @ coef).max()), int(len(yy)))
    return result


def analyse(mask: np.ndarray, quads) -> dict[str, Any]:
    """{'tables': tables with their columns and gate, 'steps': ``junction_steps``, 'E': ``classify_edges`` per quad};
    a table's gate needs straight side outlines and a measured step or notch share <= ``STEP_RATE`` on both."""
    height, width = mask.shape
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    edges = [classify_edges(q) for q in quads]
    centres = np.array([np.mean(q, 0) for q in quads]) if quads else np.zeros((0, 2))
    cid = np.array([lab[int(np.clip(c[1], 0, height - 1)), int(np.clip(c[0], 0, width - 1))]
                    for c in centres]) if quads else np.zeros(0, int)
    steps = junction_steps(mask, [np.asarray(q, float) for q in quads])
    tables = []
    for c in sorted(set(cid.tolist()) - {0}):
        idx = [i for i in np.flatnonzero(cid == c) if edges[i] is not None]
        if len(idx) < MIN_TABLE:
            continue
        wmed = float(np.median([edges[i]['T'][2] for i in idx]))
        hmed = float(np.median([edges[i]['L'][2] for i in idx]))
        order = sorted(idx, key=lambda i: centres[i][0])
        columns = [[order[0]]]
        for i in order[1:]:
            if centres[i][0] - np.mean([centres[j][0] for j in columns[-1]]) > COL_GAP * wmed:
                columns.append([i])
            else:
                columns[-1].append(i)
        for column in columns:
            column.sort(key=lambda i: centres[i][1])
        x, y, w, h, _ = stats[c]
        straight = outline_straight(lab[y:y + h, x:x + w] == c)
        iset = set(idx)
        why = []
        rate = {}
        for side in 'LR':
            rr = [r for r in steps if r['side'] == side and r['ia'] in iset and r['ib'] in iset]
            ns = sum(1 for r in rr if r['prot'] in ('A', 'B', 'N'))
            rate[side] = (ns / len(rr), len(rr)) if len(rr) >= MIN_JUNC else (np.nan, len(rr))
            residual, rows = straight[side]
            if not (rows >= 3 * hmed and residual <= STRAIGHT):
                why.append(f'{side}:straight')
            if not (rate[side][0] <= STEP_RATE):
                why.append(f'{side}:steps')
        tables.append(dict(cid=int(c), idx=idx, columns=columns, gate=not why, why=why, straight=straight, rate=rate,
                           wmed=wmed, hmed=hmed))
    return dict(tables=tables, steps=steps, E=edges)


def column_lines(table: dict[str, Any], edges) -> dict[tuple[int, str], np.ndarray]:
    """{(column index, side): (a, b)} of the robust line x = a + b y (``fit_line``) through that side of the column."""
    out = {}
    columns = table['columns']
    for ci, column in enumerate(columns):
        if len(column) < MIN_COL:
            continue
        for side in 'LR':
            if (ci == 0 and side == 'L') or (ci == len(columns) - 1 and side == 'R'):
                continue
            pts = []
            for i in column:
                lo, hi, _, _ = edges[i][side]
                pts += [lo, hi]
            fitted = fit_line(pts)
            if fitted is not None:
                out[ci, side] = fitted
    return out


def corner_readings(analysis: dict[str, Any]) -> list[tuple[str, float, float]]:
    """(side, ``est`` - current corner x, ``est`` - column-line x) of every top or bottom step reading whose
    protruding corner lies on a column line of a gated table; side is that corner's side, ``L`` or ``R``."""
    edges = analysis['E']
    where = {}
    lines = []
    for t, table in enumerate(analysis['tables']):
        lines.append(column_lines(table, edges))
        for ci, column in enumerate(table['columns']):
            for i in column:
                where[i] = (t, ci)
    rows = []
    for r in analysis['steps']:
        if r['side'] not in ('T', 'B') or r['prot'] not in ('A', 'B'):
            continue
        i, side = (r['ia'], 'R') if r['prot'] == 'A' else (r['ib'], 'L')
        if i not in where:
            continue
        t, ci = where[i]
        table = analysis['tables'][t]
        if not table['gate'] or (ci, side) not in lines[t]:
            continue
        a, b = lines[t][ci, side]
        lo, hi, _, _ = edges[i][side]
        yc = lo[1] if r['side'] == 'T' else hi[1]
        current = r['predA'] if r['prot'] == 'A' else r['predB']
        rows.append((side, r['est'] - current, r['est'] - (a + b * yc)))
    return rows


def roles(q: np.ndarray, e: dict[str, Any]):
    """Vertex indices of ``q`` as {'TL', 'TR', 'BL', 'BR'} from its classified edges ``e``, or None if they disagree."""
    def find(pt):
        d = np.linalg.norm(q - np.asarray(pt), axis=1)
        j = int(np.argmin(d))
        return j if d[j] < 1e-6 else None
    tl, tr = find(e['T'][0]), find(e['T'][1])
    bl, br = find(e['B'][0]), find(e['B'][1])
    if None in (tl, tr, bl, br) or len({tl, tr, bl, br}) != 4:
        return None
    if find(e['L'][0]) != tl or find(e['L'][1]) != bl or find(e['R'][0]) != tr or find(e['R'][1]) != br:
        return None
    return dict(TL=tl, TR=tr, BL=bl, BR=br)


def anchor_pass(analysis: dict[str, Any], quads, offsets: dict[str, float]):
    """First strip pass on one frame: (new arrays, info); column sides move onto column lines and row seams close."""
    edges = analysis['E']
    new = [np.asarray(q, float).copy() for q in quads]
    info = dict(tables=len(analysis['tables']), gated=0, vert_edges=0, row_seams=0, skipped_cap=0, skipped_invalid=0,
                changed=set())
    for table in analysis['tables']:
        if not table['gate']:
            continue
        info['gated'] += 1
        lines = column_lines(table, edges)
        columns = table['columns']
        trial = {}

        def get(i):
            if i not in trial:
                trial[i] = new[i].copy()
            return trial[i]

        for (ci, side), (a, b) in lines.items():
            for i in columns[ci]:
                rl = roles(new[i], edges[i]) if edges[i] is not None else None
                if rl is None:
                    continue
                for v in ((rl['TL'], rl['BL']) if side == 'L' else (rl['TR'], rl['BR'])):
                    x_new = a + b * new[i][v][1] + offsets[side]
                    if abs(x_new - new[i][v][0]) > MAX_MOVE:
                        info['skipped_cap'] += 1
                        continue
                    get(i)[v][0] = x_new
                info['vert_edges'] += 1
        for column in columns:
            for ia, ib in zip(column[:-1], column[1:]):
                if edges[ia] is None or edges[ib] is None:
                    continue
                ra, rb = roles(new[ia], edges[ia]), roles(new[ib], edges[ib])
                if ra is None or rb is None:
                    continue
                ya = np.mean([new[ia][ra['BL']][1], new[ia][ra['BR']][1]])
                yb = np.mean([new[ib][rb['TL']][1], new[ib][rb['TR']][1]])
                if abs(yb - ya) >= ROW_GAP:
                    continue
                pa, pb = get(ia), get(ib)
                ok = True
                for va, vb in ((ra['BL'], rb['TL']), (ra['BR'], rb['TR'])):
                    ym = 0.5 * (pa[va][1] + pb[vb][1])
                    if abs(ym - pa[va][1]) > MAX_MOVE or abs(ym - pb[vb][1]) > MAX_MOVE:
                        ok = False
                if not ok:
                    info['skipped_cap'] += 1
                    continue
                for va, vb in ((ra['BL'], rb['TL']), (ra['BR'], rb['TR'])):
                    ym = 0.5 * (pa[va][1] + pb[vb][1])
                    pa[va][1] = ym
                    pb[vb][1] = ym
                info['row_seams'] += 1
        for i, q in trial.items():
            if not Polygon(q).is_valid or Polygon(q).area <= 0:
                info['skipped_invalid'] += 1
                continue
            if np.abs(q - new[i]).max() < 1e-9:
                continue
            new[i] = q
            info['changed'].add(i)
    return new, info


def pseudo_colour_group(view, keys) -> list[str]:
    view = Path(view)
    group = []
    for key in sorted(k for k in keys if '/EO/' in k):
        twin = view / key.replace('/EO/', '/IR/')
        if twin.is_file() and is_pseudo_colour(twin):
            group.append(key)
    return group


def _quads(objects):
    index = [j for j, o in enumerate(objects) if o['label'] == 'solar_panel' and len(o['points']) == 4]
    return index, [np.asarray(objects[j]['points'], float) for j in index]


def estimate_offsets(readings: list[tuple[str, float, float]]) -> tuple[dict[str, float] | None, dict[str, int]]:
    """(offset per side, readings per side); the offsets are None with fewer than ``MIN_CORNERS`` readings on a side."""
    count = {side: sum(1 for r in readings if r[0] == side) for side in 'LR'}
    if min(count.values()) < MIN_CORNERS:
        return None, count
    offsets = {}
    for side in 'LR':
        values = [r[2] for r in readings if r[0] == side and abs(r[1] - r[2]) <= CAP]
        offsets[side] = round(float(np.mean(values)), 4)
    return offsets, count


def relaxed_gate(analysis: dict[str, Any]) -> dict[str, Any]:
    """Deep copy of an ``analyse`` result whose gate fails a table only for a measured step rate above ``STEP_RATE``."""
    out = copy.deepcopy(analysis)
    for table in out['tables']:
        table['orig_gate'] = table['gate']
        if not table['gate'] and not any((not np.isnan(table['rate'][s][0])) and table['rate'][s][0] > STEP_RATE
                                         for s in 'LR'):
            table['gate'] = True
    return out


def visible_seam(mask: np.ndarray, qa, ea, qb, eb) -> bool:
    """Whether some mask row at the seam of ``qa`` (above) and ``qb`` (below) is at least ``VIS_BLACK`` black."""
    ra, rb = roles(qa, ea), roles(qb, eb)
    if ra is None or rb is None:
        return False
    ya = np.mean([qa[ra['BL']][1], qa[ra['BR']][1]])
    yb = np.mean([qb[rb['TL']][1], qb[rb['TR']][1]])
    xl = max(qa[ra['BL']][0], qb[rb['TL']][0])
    xr = min(qa[ra['BR']][0], qb[rb['TR']][0])
    x0, x1 = int(np.ceil(xl + 0.25 * (xr - xl))), int(np.floor(xr - 0.25 * (xr - xl)))
    y0, y1 = int(np.floor(min(ya, yb))) - 1, int(np.ceil(max(ya, yb))) + 1
    if x1 <= x0 or y0 < 0 or y1 >= mask.shape[0]:
        return False
    return bool((~mask[y0:y1 + 1, x0:x1 + 1]).mean(1).max() >= VIS_BLACK)


def blocks_of(mask: np.ndarray, quads, edges, column: list[int]) -> list[list[int]]:
    """``column`` (module indices, top to bottom) split into blocks at every visible seam."""
    out = [[column[0]]]
    for ia, ib in zip(column[:-1], column[1:]):
        if (edges[ia] is not None and edges[ib] is not None
                and visible_seam(mask, quads[ia], edges[ia], quads[ib], edges[ib])):
            out.append([ib])
        else:
            out[-1].append(ib)
    return out


def block_lines(table: dict[str, Any], edges, mask: np.ndarray, quads):
    """(lines as ``column_lines`` but per block: {(column, block, side): (a, b)}, {column: its ``blocks_of``})."""
    out = {}
    columns = table['columns']
    blocks = {}
    for ci, column in enumerate(columns):
        blocks[ci] = blocks_of(mask, quads, edges, column)
        for bi, block in enumerate(blocks[ci]):
            if len(block) < MIN_COL:
                continue
            for side in 'LR':
                if (ci == 0 and side == 'L') or (ci == len(columns) - 1 and side == 'R'):
                    continue
                pts = []
                for i in block:
                    lo, hi, _, _ = edges[i][side]
                    pts += [lo, hi]
                fitted = fit_line(pts)
                if fitted is not None:
                    out[ci, bi, side] = fitted
    return out, blocks


def side_readable_share(mask: np.ndarray, e: dict[str, Any], side: str) -> tuple[float, int]:
    """(share of readable probe rows, probe rows) along side ``side`` (``L`` or ``R``) of edges ``e``; a readable row
    holds exactly one outer mask edge, with two non-black pixels on its inner side."""
    lo, hi, _, _ = e[side]
    height, width = mask.shape
    r0, r1 = int(np.ceil(lo[1] + GUARD_END)), int(np.floor(hi[1] - GUARD_END))
    if r1 < r0 or abs(hi[1] - lo[1]) < 1e-9:
        return 0.0, 0
    ok = 0
    for u in range(r0, r1 + 1):
        x = lo[0] + (hi[0] - lo[0]) * (u + 0.5 - lo[1]) / (hi[1] - lo[1])
        mid = int(np.floor(x))
        z = np.arange(mid - GUARD_HALF, mid + GUARD_HALF + 1)
        if z[0] < 0 or z[-1] >= width or u < 0 or u >= height:
            continue
        v = mask[u, z]
        if side == 'L':
            ch = [k for k in np.flatnonzero((~v[:-1]) & v[1:]) if k + 2 < len(v) and v[k + 1:k + 3].all()]
        else:
            ch = [k for k in np.flatnonzero(v[:-1] & (~v[1:])) if k >= 1 and v[k - 1:k + 1].all()]
        ok += len(ch) == 1
    n = r1 - r0 + 1
    return ok / n, n


def main_pass(analysis: dict[str, Any], quads, offsets: dict[str, float], mask: np.ndarray):
    """Main strip pass on one frame: (new arrays, counts, changed indices, {(index, side): readable share}); as
    ``anchor_pass``, but per block (columns split at visible seams) and with readable sides left in place."""
    edges = analysis['E']
    new = [np.asarray(q, float).copy() for q in quads]
    info: collections.Counter = collections.Counter()
    changed = set()
    protected = {}
    for table in analysis['tables']:
        if not table['gate']:
            continue
        lines, blocks = block_lines(table, edges, mask, quads)
        trial = {}

        def get(i):
            if i not in trial:
                trial[i] = new[i].copy()
            return trial[i]

        for (ci, bi, side), (a, b) in lines.items():
            for i in blocks[ci][bi]:
                rl = roles(new[i], edges[i]) if edges[i] is not None else None
                if rl is None:
                    continue
                share, n = side_readable_share(mask, edges[i], side)
                if n and share >= GUARD_SHARE:
                    protected[i, side] = share
                    info['protected_sides'] += 1
                    continue
                for v in ((rl['TL'], rl['BL']) if side == 'L' else (rl['TR'], rl['BR'])):
                    x_new = a + b * new[i][v][1] + offsets[side]
                    if abs(x_new - new[i][v][0]) > MAX_MOVE:
                        info['skipped_cap'] += 1
                        continue
                    get(i)[v][0] = x_new
                info['vert_edges'] += 1
        for ci in range(len(table['columns'])):
            for block in blocks[ci]:
                for ia, ib in zip(block[:-1], block[1:]):
                    if edges[ia] is None or edges[ib] is None:
                        continue
                    ra, rb = roles(new[ia], edges[ia]), roles(new[ib], edges[ib])
                    if ra is None or rb is None:
                        continue
                    ya = np.mean([new[ia][ra['BL']][1], new[ia][ra['BR']][1]])
                    yb = np.mean([new[ib][rb['TL']][1], new[ib][rb['TR']][1]])
                    if abs(yb - ya) >= ROW_GAP:
                        continue
                    pa, pb = get(ia), get(ib)
                    ok = True
                    for va, vb in ((ra['BL'], rb['TL']), (ra['BR'], rb['TR'])):
                        ym = 0.5 * (pa[va][1] + pb[vb][1])
                        if abs(ym - pa[va][1]) > MAX_MOVE or abs(ym - pb[vb][1]) > MAX_MOVE:
                            ok = False
                    if not ok:
                        info['skipped_cap'] += 1
                        continue
                    for va, vb in ((ra['BL'], rb['TL']), (ra['BR'], rb['TR'])):
                        ym = 0.5 * (pa[va][1] + pb[vb][1])
                        pa[va][1] = ym
                        pb[vb][1] = ym
                    info['row_seams'] += 1
        for i, q in trial.items():
            if not Polygon(q).is_valid or Polygon(q).area <= 0:
                info['skipped_invalid'] += 1
                continue
            if np.abs(q - new[i]).max() < 1e-9:
                continue
            new[i] = q
            changed.add(i)
    return new, info, changed, protected


def _inside(q: np.ndarray, width: int, height: int) -> bool:
    return bool((q[:, 0] >= 0).all() and (q[:, 1] >= 0).all() and (q[:, 0] <= width).all()
                and (q[:, 1] <= height).all())


def _with_points(obj: dict[str, Any], q) -> dict[str, Any]:
    return dict(obj, points=[[round(float(x), 3), round(float(y), 3)] for x, y in q])


def apply_passes(built, group, analyses, offsets, report):
    """Strip passes on the ``group`` frames: (new submission dict, hold for ``apply_junction_corners``); the main pass
    uses the relaxed gate, anchors keep their first-pass snapped positions, and counts go to ``report['extension']``."""
    out = dict(built)
    hold = {}
    counts: collections.Counter = collections.Counter()
    for key in group:
        index, quads, analysis, mask = analyses[key]
        if not quads:
            continue
        height, width = mask.shape
        objs = built[key]
        # anchors: the vertices that junction snapping moves after the first pass (original gate)
        n0, i0 = anchor_pass(analysis, quads, offsets)
        o0 = list(objs)
        for i in sorted(i0['changed']):
            o0[index[i]] = _with_points(o0[index[i]], n0[i])
        f0, moves0, _ = snap_image(o0, mask, (width, height))
        anchor = {(j, v): tuple(f0[j]['points'][v]) for (j, v, _, _, _, _) in moves0}
        relaxed = relaxed_gate(analysis)
        n1, i1, changed1, protected = main_pass(relaxed, quads, offsets, mask)
        for name, value in i1.items():
            counts[name] += value
        counts['gated_tables_extension'] += sum(t['gate'] for t in relaxed['tables'])
        counts['gated_tables_original'] += sum(t['orig_gate'] for t in relaxed['tables'])
        o1 = list(objs)
        for i in sorted(changed1):
            o1[index[i]] = _with_points(o1[index[i]], n1[i])
        for (j, v), pos in anchor.items():
            p = [list(map(float, pt)) for pt in o1[j]['points']]
            if tuple(p[v]) != pos:
                p[v] = [pos[0], pos[1]]
                o1[j] = dict(o1[j], points=p)
                counts['anchors_restored'] += 1
            counts['anchors'] += 1
        fallback = set()
        for j in {j for (j, _) in anchor}:
            q = np.asarray(o1[j]['points'], float)
            if not mask_vertex.is_strictly_convex(q) or not _inside(q, width, height):
                fallback.add(j)
        if o1 != list(objs):
            out[key] = o1
            counts['images_changed'] += 1
            counts['objects_moved'] += sum(1 for a, b in zip(o1, objs) if a != b)
        if anchor:
            hold[key] = dict(anchor=anchor, orig={j: f0[j] for j in {j for (j, _) in anchor}}, fallback=fallback)
    report['extension'] = dict(counts)
    return out, hold


def apply_strip_lines(view, built: dict[str, list[dict[str, Any]]]):
    """(new submission dict, report, hold or None): strip lines on the EO frames paired with a pseudo-colour IR frame.
    Nothing moves when the corner readings are too few for the offsets. The hold must go to ``apply_junction_corners``,
    which completes the fallback of anchored objects."""
    view = Path(view)
    group = pseudo_colour_group(view, built)
    out = dict(built)
    report: dict[str, Any] = dict(group_frames=len(group), tables=0, gated_tables=0, corners={}, offsets=None)
    analyses = {}
    readings = []
    for key in group:
        index, quads = _quads(built[key])
        mask = polygons.nonblack_mask(view / key, THRESHOLD)
        analysis = analyse(mask, quads)
        analyses[key] = (index, quads, analysis, mask)
        report['tables'] += len(analysis['tables'])
        report['gated_tables'] += sum(t['gate'] for t in analysis['tables'])
        readings += corner_readings(analysis)
    offsets, report['corners'] = estimate_offsets(readings)
    report['offsets'] = offsets
    if offsets is None:
        return out, report, None
    out, hold = apply_passes(built, group, analyses, offsets, report)
    return out, report, hold
