"""Moves pseudo-colour IR edges using the mask: junction snapping, visible-edge placement, hidden-edge translation.
The mask is the fill of the floor-rounded annotation vertices, so an edge's boundary row or column n in the mask is its
cell: the vertex lies in [n, n + 1)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.geometry import mask_vertex


THR_FC = 24  # a pixel is in the mask when its largest channel exceeds this
CONV = 0.5  # px: a snapped edge goes to n + CONV in its cell n
MAX_MOVE = 3.0  # px: larger snaps and translations are refused
PAIR_TOL = 3.5  # px: largest distance between the facing ends of a junction pair
WINDOW = 6  # px: half-size of the window read around a junction
INNER = 3  # px: a step farther than INNER + 0.5 from the junction centre is ignored
MAX_SLOPE = 0.04
VIS_JUNCTION = 0.6
VIS_FLAT = 0.8
VIS_HIDDEN = 0.6  # visible share from which an edge counts as visible
BOX = 4  # px: half-size of the square around a junction that no third module may reach
MIN_SIDE_FRAC = 0.5  # a moved quad keeps every side at least this share of the frame's median side
FLAT_TRIM = 0.12  # share cut at each end of an edge: cells and flatness are read on the middle 76 %

TRANS_EDGE = {'L': 'T', 'R': 'B', 'T': 'L', 'B': 'R'}  # side in the transposed mask -> side in the image
LABELS = ('hotspot', 'solar_panel')  # labels whose visible edges are placed
D_OUT = 0.10  # px outward of the cell centre: the cell's 0.6 quantile, the first-order optimum under the official score
VISIBLE_MAX_MOVE = 1.0  # px: larger visible-edge moves are refused
NARROW_FLAT_SHARE = 0.95  # least share of the middle 76 % columns with a transition to black (``read_cell_narrow``)
OUTWARD = {'L': -1, 'T': -1, 'R': 1, 'B': 1}  # sign of the outward direction in image coordinates
INSIDE_INNER = 2  # px inside the edge where ``read_cell_inside`` starts
INSIDE_REACH = 8  # px: longest outward walk of ``read_cell_inside`` to a black pixel or the image border
INSIDE_TRIM = 2.0  # px cut at each end of the edge by ``read_cell_inside``


def sides_idx(p):
    """{side: (ia, ib)} vertex indices of each edge of a quad by its outward normal, ``ia`` the upper (L, R) or left
    (T, B) end; None when ``p`` is not 4 x 2, an edge is degenerate or two edges face the same side."""
    p = np.asarray(p, float)
    if p.shape != (4, 2):
        return None
    c = p.mean(0)
    out = {}
    for k in range(4):
        ia, ib = k, (k + 1) % 4
        a, b = p[ia], p[ib]
        t = b - a
        L = np.hypot(*t)
        if L < 1e-6:
            return None
        t = t / L
        n = np.array([t[1], -t[0]])
        if np.dot((a + b) / 2 - c, n) < 0:
            n = -n
        s = 'R' if n[0] > 0.7071 else 'L' if n[0] < -0.7071 else 'B' if n[1] > 0 else 'T'
        if s in out:
            return None
        if (s in 'LR' and a[1] > b[1]) or (s in 'TB' and a[0] > b[0]):
            ia, ib = ib, ia
        out[s] = (ia, ib)
    return out if len(out) == 4 else None


def edge_points(p, S, s):
    a, b = S[s]
    return p[a], p[b]


def _profile(M, xs, yj, top=True, half=6):
    """Per column ``xs``: the first (``top``) or last non-black row within ``half`` px of row floor(``yj``); -1 when
    that window is black, -2 for a column off the image or a non-black outer end of the window."""
    H, W = M.shape
    out = []
    y0, y1 = int(np.floor(yj)) - half, int(np.floor(yj)) + half
    for x in xs:
        if x < 0 or x >= W:
            out.append(-2)
            continue
        col = np.zeros(y1 - y0 + 1, bool)
        ya, yb = max(0, y0), min(H - 1, y1)
        col[ya - y0:yb - y0 + 1] = M[ya:yb + 1, x]
        if not col.any():
            out.append(-1)
            continue
        if top:
            if col[0] or y0 < 0:
                out.append(-2 if col[0] else int(np.argmax(col)) + y0)
                continue
            out.append(int(np.argmax(col)) + y0)
        else:
            if col[-1]:
                out.append(-2)
                continue
            out.append(y1 - int(np.argmax(col[::-1])))
    return np.array(out)


def _visible(M, a, b, top=True):
    H, W = M.shape
    n = max(4, int(abs(b[0] - a[0]) * 0.7))
    ok = 0
    for s in np.linspace(0.15, 0.85, n):
        x = int(np.floor(a[0] + s * (b[0] - a[0])))
        y = a[1] + s * (b[1] - a[1])
        yo, yi = ((int(np.floor(y - 2.5)), int(np.floor(y + 2.0))) if top
                  else (int(np.floor(y + 2.5)), int(np.floor(y - 2.0))))
        if 0 <= x < W and 0 <= yi < H and M[yi, x] and (yo < 0 or yo >= H or not M[yo, x]):
            ok += 1
    return ok / n


def edge_visible_share(M, Mt, p, S, side):
    a, b = edge_points(p, S, side)
    if side in 'TB':
        return _visible(M, a, b, side == 'T')
    return _visible(Mt, a[::-1], b[::-1], side == 'L')


def _junctions(M, P, S, max_slope=MAX_SLOPE, window=WINDOW, inner=INNER):
    """Junction records where one visible top or bottom edge's right end meets another's left end: a black notch
    reveals both facing cells ('notch'), a single boundary-row step the cell of the farther-reaching module ('step')."""
    recs = []
    for boundary, top in (('T', True), ('B', False)):
        vis = {}
        for i, s in enumerate(S):
            if s is None:
                continue
            a, b = edge_points(P[i], s, boundary)
            if abs(b[0] - a[0]) < 6 or abs((b[1] - a[1]) / (b[0] - a[0])) > max_slope:
                continue
            if _visible(M, a, b, top) >= VIS_JUNCTION:
                vis[i] = (a, b)
        ids = list(vis)
        if len(ids) < 2:
            continue
        Lc = np.array([vis[i][0] for i in ids])
        Rc = np.array([vis[i][1] for i in ids])
        for ia, i in enumerate(ids):
            d = np.hypot(*(Lc - Rc[ia]).T)
            d[ia] = 1e9
            jb = int(np.argmin(d))
            if d[jb] > PAIR_TOL:
                continue
            j = ids[jb]
            amb = None
            if (np.sort(d)[1] if len(d) > 1 else 1e9) <= PAIR_TOL:
                amb = 'ambig_pair'
            dr = np.hypot(*(Rc - Lc[jb]).T)
            dr[jb] = 1e9
            if int(np.argmin(dr)) != ia or (len(dr) > 1 and np.sort(dr)[1] <= PAIR_TOL):
                amb = 'ambig_pair'
            xa, ya = Rc[ia]
            xb, yb = Lc[jb]
            xj, yj = (xa + xb) / 2, (ya + yb) / 2
            if amb is None:
                for k, pk in enumerate(P):
                    if pk is None or k in (i, j):
                        continue
                    lo, hi = pk.min(0), pk.max(0)
                    if lo[0] <= xj + BOX and hi[0] >= xj - BOX and lo[1] <= yj + BOX and hi[1] >= yj - BOX:
                        amb = 'three_rect'
                        break
            xs = np.arange(int(np.floor(xj)) - window, int(np.floor(xj)) + window + 1)
            pr = _profile(M, xs, yj, top, window)
            if (pr == -2).any():
                continue
            valid = pr >= 0
            if not valid[0] or not valid[-1]:
                continue
            if (~valid).any():  # a black notch: the two facing cells border it
                bl = np.flatnonzero(~valid)
                if bl[-1] - bl[0] + 1 != len(bl):
                    continue
                left, right = pr[:bl[0]], pr[bl[-1] + 1:]
                if len(set(left[-4:])) != 1 or len(set(right[:4])) != 1:
                    continue
                recs.append(dict(m=i, partner=j, boundary=boundary, edge='R', n=int(xs[bl[0] - 1]), pred=float(xa),
                                 kind='notch', y=float(yj), ambiguous=amb))
                recs.append(dict(m=j, partner=i, boundary=boundary, edge='L', n=int(xs[bl[-1] + 1]), pred=float(xb),
                                 kind='notch', y=float(yj), ambiguous=amb))
                continue
            ch = np.flatnonzero(pr[1:] != pr[:-1]) + 1
            if len(ch) != 1:
                continue
            k = ch[0]
            if abs(xs[k] - xj) > inner + 0.5:
                continue
            higher_right = (pr[k] < pr[k - 1]) if top else (pr[k] > pr[k - 1])
            if higher_right:
                recs.append(dict(m=j, partner=i, boundary=boundary, edge='L', n=int(xs[k]), pred=float(xb),
                                 kind='step', y=float(yj), ambiguous=amb))
            else:
                recs.append(dict(m=i, partner=j, boundary=boundary, edge='R', n=int(xs[k]) - 1, pred=float(xa),
                                 kind='step', y=float(yj), ambiguous=amb))
    return recs


def find_reveals(M, Mt, P, S, St):
    """Junction records of the mask (``axis`` 'x') and of its transpose (``axis`` 'y'), sides mapped to the image."""
    out = []
    for r in _junctions(M, P, S):
        out.append(dict(r, axis='x', corner=r['boundary'] + r['edge'], end=r['boundary']))
    Pt = [None if p is None else p[:, ::-1] for p in P]
    for r in _junctions(Mt, Pt, St):
        bo = {'T': 'L', 'B': 'R'}[r['boundary']]
        ed = TRANS_EDGE[r['edge']]
        out.append(dict(r, axis='y', boundary=bo, edge=ed, corner=bo + ed, end=bo))
    return out


def _edge_flat(Mx, a, b, top):
    if b[0] - a[0] < 10:
        return None
    if _visible(Mx, a, b, top) < VIS_FLAT:
        return None
    x0, x1 = int(np.ceil(a[0] + FLAT_TRIM * (b[0] - a[0]))), int(np.floor(a[0] + (1 - FLAT_TRIM) * (b[0] - a[0])))
    xs = np.arange(x0, x1 + 1)
    pr = _profile(Mx, xs, (a[1] + b[1]) / 2, top, half=5)
    if (pr < 0).any():
        return None
    return bool(pr.max() == pr.min())


def _corner_pixel(Mx, a, b, top):
    if b[0] - a[0] < 10:
        return None
    xs = np.arange(int(np.floor(a[0])) - 1, int(np.floor(b[0])) + 2)
    ymid = (a[1] + b[1]) / 2
    pr = _profile(Mx, xs, ymid, top, half=4)
    n = len(xs)
    lo, hi = int(0.15 * n), int(0.85 * n)
    mid = pr[lo:hi]
    if len(mid) == 0 or (mid < 0).any() or mid.max() != mid.min():
        return None
    row = mid[0]
    xl, xr = xs[0] - 1, xs[-1] + 1
    if xl < 0 or xr >= Mx.shape[1]:
        return None
    y0 = max(0, int(row) - 3)
    y1 = min(Mx.shape[0], int(row) + 4)
    rin = int(row) + (1 if top else -1)
    if rin < 0 or rin >= Mx.shape[0]:
        return None
    c0 = int(xs[lo])
    while c0 - 1 >= 0 and Mx[rin, c0 - 1]:
        c0 -= 1
    c1 = int(xs[hi - 1])
    while c1 + 1 < Mx.shape[1] and Mx[rin, c1 + 1]:
        c1 += 1
    if c0 - 2 < 0 or c1 + 2 >= Mx.shape[1]:
        return None
    if abs(c0 - a[0]) > 3 or abs(c1 - b[0]) > 3:
        return None
    if Mx[y0:y1, c0 - 2:c0].any() or Mx[y0:y1, c1 + 1:c1 + 3].any():
        return None
    rout = int(row) + (-1 if top else 1)
    if rout < 0 or rout >= Mx.shape[0]:
        return None
    outer = np.array([Mx[rout, c0], Mx[rout, c1], Mx[rout, c0 + 1], Mx[rout, c1 - 1]])
    inner = np.array([not Mx[int(row), c0], not Mx[int(row), c1]])
    return bool(outer.any() or inner.any())


def gate_module(M, Mt, p, S, min_flat=1):
    """Whether the module's mask footprint looks like a filled axis-parallel rectangle: (passes, reason, counts)."""
    ev = flat = nonflat = cp = 0
    for side in 'TBLR':
        a, b = edge_points(p, S, side)
        if side in 'TB':
            Mx, aa, bb, top = M, a, b, side == 'T'
        else:
            Mx, aa, bb, top = Mt, a[::-1], b[::-1], side == 'L'
        f = _edge_flat(Mx, aa, bb, top)
        if f is None:
            continue
        ev += 1
        if not f:
            nonflat += 1
            continue
        flat += 1
        c = _corner_pixel(Mx, aa, bb, top)
        if c:
            cp += 1
    info = dict(evaluable=ev, flat=flat, nonflat=nonflat, corner=cp)
    if nonflat:
        return False, 'gate_nonflat', info
    if cp:
        return False, 'gate_corner', info
    if flat < min_flat:
        return False, 'gate_unevaluable', info
    return True, 'pass', info


def signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def is_simple(p):
    g = Polygon(p)
    return g.is_valid and g.area > 0


def snap_frame(M, objs, size=None, trace=None):
    """Move to n + ``CONV`` each edge under ``VIS_HIDDEN`` visible that a junction step reveals on a gated module;
    returns (new points or None per object, step records, applied edges, counts, gate results by module) and sets
    ``trace['own']`` to every (m, side) the junction search found, notches included."""
    H, W = M.shape
    if size is not None:
        W, H = size
    Mt = np.ascontiguousarray(M.T)
    P = [np.asarray(o['points'], float) if len(o['points']) == 4 else None for o in objs]
    S = [None if p is None else sides_idx(p) for p in P]
    St = [None if p is None else sides_idx(p[:, ::-1]) for p in P]
    Pu = [p if S[i] is not None else None for i, p in enumerate(P)]
    St = [s if Pu[i] is not None else None for i, s in enumerate(St)]
    found = find_reveals(M, Mt, Pu, S, St)
    if trace is not None:
        trace['own'] = {(r['m'], r['edge']) for r in found}
    reveals = [r for r in found if r['kind'] == 'step']
    counts = Counter()
    counts['reveals_found'] = len(reveals)
    sides_all = [np.hypot(*(np.roll(p, -1, 0) - p).T) for p in P if p is not None]
    med_side = float(np.median(np.concatenate(sides_all))) if sides_all else 0.0
    gate_cache, vis_cache = {}, {}
    cand = {}
    for r in reveals:
        m = r['m']
        r['status'] = None
        if Pu[m] is None:
            r['status'] = 'not_quad'
        elif r['ambiguous']:
            r['status'] = r['ambiguous']
        else:
            key = (m, r['edge'])
            if key not in vis_cache:
                vis_cache[key] = edge_visible_share(M, Mt, P[m], S[m], r['edge'])
            if vis_cache[key] >= VIS_HIDDEN:
                r['status'] = 'edge_visible'
            else:
                if m not in gate_cache:
                    gate_cache[m] = gate_module(M, Mt, P[m], S[m])
                ok, why, _ = gate_cache[m]
                if not ok:
                    r['status'] = why
        if r['status'] is None:
            cand.setdefault((m, r['edge']), []).append(r)
        r['pos_before'] = (None if Pu[m] is None else
                           float(P[m][S[m][r['edge']][0 if r['end'] in 'TL' else 1], 0 if r['axis'] == 'x' else 1]))
        r['pos_after'] = r['pos_before']
    new = [None] * len(objs)
    edges = []
    work = {}  # m -> moved points; a later edge of the same module builds on them
    for (m, edge), rs in cand.items():
        ns = sorted({r['n'] for r in rs})
        if len(ns) > 1:
            for r in rs:
                r['status'] = 'edge_disagree'
            continue
        n = ns[0]
        ax = 0 if rs[0]['axis'] == 'x' else 1
        target = n + CONV
        ia, ib = S[m][edge]
        q = work.get(m, P[m]).copy()
        old = q[[ia, ib], ax].copy()
        if np.abs(target - old).max() > MAX_MOVE:
            for r in rs:
                r['status'] = 'move_gt_3'
            continue
        if np.abs(target - old).max() < 1e-9:
            for r in rs:
                r['status'] = 'already_at_cell'
            continue
        q[[ia, ib], ax] = target
        why = None
        if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > W or q[:, 1].max() > H:
            why = 'safeguard_outside'
        elif (np.hypot(*(np.roll(q, -1, 0) - q).T) < MIN_SIDE_FRAC * med_side).any():
            why = 'safeguard_short_side'
        elif signed_area(q) * signed_area(P[m]) <= 0:
            why = 'safeguard_orientation'
        elif not is_simple(q):
            why = 'safeguard_invalid'
        if why:
            for r in rs:
                r['status'] = why
            continue
        work[m] = q
        for r in rs:
            r['status'] = 'applied'
            r['pos_after'] = float(target)
        edges.append(dict(m=m, edge=edge, axis='x' if ax == 0 else 'y', n=n, target=float(target), old=old.tolist(),
                          nrev=len(rs), ends=''.join(sorted(r['end'] for r in rs))))
    for m, q in work.items():
        new[m] = np.round(q, 3).tolist()
    counts.update(r['status'] for r in reveals)
    counts['edges_moved'] = len(edges)
    counts['modules_moved'] = len(work)
    counts['modules_gate_pass'] = sum(1 for v in gate_cache.values() if v[0])
    counts['modules_gate_eval'] = len(gate_cache)
    return new, reveals, edges, counts, gate_cache


def snap_junctions(view, built: dict[str, list[dict[str, Any]]]
                   ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, dict[str, Any]]]:
    """Junction snapping (``snap_frame``) on every pseudo-colour IR frame; returns (objects, report, records), with
    ``records[key]`` holding the input objects ``pre``, the applied ``edges`` and the junction-search pairs ``own``."""
    view = Path(view)
    out = dict(built)
    counts: Counter = Counter()
    frames = 0
    records: dict[str, dict[str, Any]] = {}
    for key in sorted(k for k in built if '/IR/' in k):
        objects = built[key]
        path = view / key
        if not objects or not is_pseudo_colour(path):
            continue
        frames += 1
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        mask = image.max(2) > THR_FC
        trace: dict[str, Any] = {}
        new, reveals, edges, frame_counts, _ = snap_frame(mask, objects, size=(width, height), trace=trace)
        records[key] = dict(pre=objects, edges=edges, own=trace['own'])
        counts['reveals_found'] += frame_counts['reveals_found']
        counts.update(r['status'] for r in reveals)
        counts['edges_moved'] += len(edges)
        if any(q is not None for q in new):
            out[key] = [o if q is None else dict(o, points=q) for o, q in zip(objects, new)]
            counts['objects_moved'] += sum(q is not None for q in new)
            counts['images_changed'] += 1
    skipped = {k: v for k, v in sorted(counts.items())
               if k not in ('reveals_found', 'applied', 'edges_moved', 'objects_moved', 'images_changed')}
    report = dict(false_colour_frames=frames, reveals=counts['reveals_found'], applied=counts['applied'],
                  skipped=skipped, skipped_total=sum(skipped.values()), edges_moved=counts['edges_moved'],
                  objects_moved=counts['objects_moved'], images_changed=counts['images_changed'])
    return out, report, records


def read_cell(mx: np.ndarray, a, b, top: bool):
    """Cell of a visible top or bottom edge of ``mx``: its boundary row; None unless constant on the middle 76 %."""
    if b[0] - a[0] < 10:
        return None
    x0 = int(np.ceil(a[0] + FLAT_TRIM * (b[0] - a[0])))
    x1 = int(np.floor(a[0] + (1 - FLAT_TRIM) * (b[0] - a[0])))
    xs = np.arange(x0, x1 + 1)
    profile = _profile(mx, xs, (a[1] + b[1]) / 2, top, half=5)
    if len(profile) == 0 or (profile < 0).any() or profile.max() != profile.min():
        return None
    return int(profile[0])


def read_cell_inside(mx: np.ndarray, a, b, top: bool, inner: int = INSIDE_INNER, reach: int = INSIDE_REACH,
                     trim: float = INSIDE_TRIM, min_len: int = 10):
    """Cell of a top or bottom edge read from inside the module, so a module past a narrow black run cannot block it."""
    if b[0] - a[0] < min_len:
        return None
    H, W = mx.shape
    x0 = int(np.ceil(a[0] + trim))
    x1 = int(np.floor(b[0] - trim))
    if x1 - x0 + 1 < min_len:
        return None
    step = -1 if top else 1
    values = set()
    for x in range(x0, x1 + 1):
        if x < 0 or x >= W:
            return None
        t = (x - a[0]) / (b[0] - a[0])
        y = int(np.floor(a[1] + t * (b[1] - a[1])))
        cur = y - step * inner
        if cur < 0 or cur >= H or not mx[cur, x]:
            return None
        for _ in range(reach):
            nxt = cur + step
            if nxt < 0 or nxt >= H or not mx[nxt, x]:
                break
            cur = nxt
        else:
            return None
        values.add(cur)
        if len(values) > 1:
            return None
    return int(next(iter(values)))


def read_cell_narrow(mask: np.ndarray, p: np.ndarray, sides, side: str, ends):
    """Cell of a T or B edge read by ``mask_vertex.scan_edge``, which also sees black runs too narrow for ``_visible``;
    returns (cell, None) or (None, reason)."""
    ia, ib = sides[side]
    e = ia if (ia + 1) % 4 == ib else ib  # mask_vertex numbers the edge from vertex e to e + 1
    a, t, n, length = mask_vertex.edge_frame(p, e)
    if abs(t[0]) * length < 10:
        return None, 'narrow_short'
    if mask_vertex.scan_edge(mask, a, t, n, length, 0.08, 0.92, mask_vertex.VISIBLE_SHARE) is None:
        return None, 'narrow_not_visible'
    if e not in ends or ends[e][2] < mask_vertex.FIT_MIN:
        return None, 'narrow_no_fit'
    sc = mask_vertex.scan_edge(mask, a, t, n, length, FLAT_TRIM, 1 - FLAT_TRIM, NARROW_FLAT_SHARE)
    if sc is None or not sc[0]:  # sc[0]: the edge is scanned column by column (top or bottom edge)
        return None, 'narrow_unreadable'
    _, _, rows, idx = sc
    outer = rows[np.arange(len(idx)), idx]  # per column, the last non-black row before the first black one
    if outer.min() != outer.max():
        return None, 'narrow_not_flat'
    return int(outer[0]), None


def apply_image(mask: np.ndarray, objects: list[dict[str, Any]], size: tuple[int, int]):
    """Move each visible edge of the gated hotspot and solar_panel quads of one frame to n + 0.5 + ``D_OUT`` outward;
    returns (new points or None per object, records), a record's ``cls`` 'hot' marking a moved edge of either label."""
    width, height = size
    mask_t = np.ascontiguousarray(mask.T)
    new = [None] * len(objects)
    records = []
    for m, o in enumerate(objects):
        if o['label'] not in LABELS or len(o['points']) != 4:
            continue
        p = np.asarray(o['points'], float)
        sides = sides_idx(p)
        if sides is None:
            records.append(dict(m=m, side='', cls='no_quad'))
            continue
        ok, why, _ = gate_module(mask, mask_t, p, sides)
        if not ok:
            records.append(dict(m=m, side='', cls=why))
            continue
        q = p.copy()
        touched = False
        for side in 'LRTB':
            ax = 0 if side in 'LR' else 1
            ia, ib = sides[side]
            share = edge_visible_share(mask, mask_t, p, sides, side)
            if share < VIS_HIDDEN:
                continue
            a, b = edge_points(p, sides, side)
            mx, aa, bb, top = ((mask, a, b, side == 'T') if side in 'TB'
                               else (mask_t, a[::-1], b[::-1], side == 'L'))
            n = read_cell(mx, aa, bb, top)
            if n is None:
                records.append(dict(m=m, side=side, cls='visible_unreadable'))
                continue
            target = np.array([n + 0.5 + OUTWARD[side] * D_OUT] * 2)
            target = np.clip(target, 0, width if ax == 0 else height)
            move = target - q[[ia, ib], ax]
            if np.abs(move).max() > VISIBLE_MAX_MOVE:
                records.append(dict(m=m, side=side, cls='hot_gt1'))
                continue
            if np.abs(move).max() < 1e-9:
                records.append(dict(m=m, side=side, cls='hot_nomove'))
                continue
            q2 = q.copy()
            q2[[ia, ib], ax] = target
            if signed_area(q2) * signed_area(p) <= 0 or not is_simple(q2):
                records.append(dict(m=m, side=side, cls='hot_invalid'))
                continue
            q = q2
            touched = True
            records.append(dict(m=m, side=side, cls='hot'))
        if touched:
            new[m] = np.round(q, 3).tolist()
    return new, records


def apply_visible_edges(view, built: dict[str, list[dict[str, Any]]]
                        ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Visible-edge placement (``apply_image``) on every pseudo-colour IR frame; returns (objects, report)."""
    view = Path(view)
    out = dict(built)
    counts: Counter = Counter()
    frames = 0
    by_side: Counter = Counter()
    for key in sorted(k for k in built if '/IR/' in k):
        objects = built[key]
        path = view / key
        if not any(o['label'] in LABELS for o in objects) or not is_pseudo_colour(path):
            continue
        frames += 1
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        mask = image.max(2) > THR_FC
        new, records = apply_image(mask, objects, (width, height))
        counts.update(r['cls'] for r in records)
        by_side.update(r['side'] for r in records if r['cls'] == 'hot')
        if any(q is not None for q in new):
            out[key] = [o if q is None else dict(o, points=q) for o, q in zip(objects, new)]
            counts['objects_moved'] += sum(q is not None for q in new)
            counts['images_changed'] += 1
    skipped = {k: v for k, v in sorted(counts.items()) if k not in ('hot', 'objects_moved', 'images_changed')}
    report = dict(false_colour_frames=frames, edges_moved=counts['hot'], objects_moved=counts['objects_moved'],
                  images_changed=counts['images_changed'], edges_by_side={s: by_side[s] for s in 'LRTB'},
                  skipped=skipped)
    return out, report


HIDDEN_MAX_VIS = 0.1  # an edge with a smaller visible share is hidden
RIGIDITY_MIN = 0.5  # least correlation of opposite snapped offsets for the translation to run
MIN_PAIRS = 30  # least number of opposite snapped pairs for the translation to run
HIDDEN_LABELS = ('solar_panel', 'hotspot')
SIDES = 'TBLR'
OPPOSITE = {'T': 'B', 'B': 'T', 'L': 'R', 'R': 'L'}


def _axis(side: str) -> str:
    return 'x' if side in 'LR' else 'y'


def snapped_edges(
    built: dict[str, list[dict[str, Any]]], records: dict[str, dict[str, Any]]
) -> dict[tuple[str, int, str], dict[str, float]]:
    """Snapped solar_panel and hotspot edges: snapped coordinate ``c``, pre-snap ``p`` and offset ``o`` = c - p."""
    out = {}
    for key, record in records.items():
        objects = built.get(key, ())
        for edge in record['edges']:
            m = edge['m']
            if m >= len(objects) or objects[m]['label'] not in HIDDEN_LABELS:
                continue
            c = edge['n'] + CONV
            p = float(np.mean(edge['old']))
            out[(key, m, edge['edge'])] = dict(o=c - p, c=c, p=p)
    return out


def rigidity(snapped: dict[tuple[str, int, str], dict[str, float]]) -> tuple[float, int]:
    """Correlation of per-side-demeaned offsets of opposite snapped edges (nan under 3 pairs), and the pair count."""
    mean = {}
    for side in SIDES:
        values = [v['o'] for (_, _, s), v in snapped.items() if s == side]
        if values:
            mean[side] = float(np.mean(values))
    first, second = [], []
    for (key, m, side), v in snapped.items():
        if side in 'TL' and (key, m, OPPOSITE[side]) in snapped:
            first.append(v['o'] - mean[side])
            second.append(snapped[(key, m, OPPOSITE[side])]['o'] - mean[OPPOSITE[side]])
    if len(first) < 3:
        return float('nan'), len(first)
    return float(np.corrcoef(first, second)[0, 1]), len(first)


def fit_slopes(snapped: dict[tuple[str, int, str], dict[str, float]]) -> tuple[dict[str, float], int]:
    """Per-axis least-squares slope through the origin of a snapped offset on the opposite one, and the item count."""
    items = {'x': [], 'y': []}
    for (key, m, side), v in snapped.items():
        other = snapped.get((key, m, OPPOSITE[side]))
        if other is not None:
            items[_axis(side)].append((v['o'], other['o']))
    slopes = {}
    for axis, pairs in items.items():
        denominator = sum(q * q for _, q in pairs)
        slopes[axis] = float(sum(o * q for o, q in pairs) / denominator) if pairs and denominator > 0 else 0.0
    return slopes, len(items['x']) + len(items['y'])


def valid_quad(new: np.ndarray, old: np.ndarray, width: int, height: int, median_side: float) -> bool:
    if new[:, 0].min() < 0 or new[:, 1].min() < 0 or new[:, 0].max() > width or new[:, 1].max() > height:
        return False
    if (np.hypot(*(np.roll(new, -1, 0) - new).T) < MIN_SIDE_FRAC * median_side).any():
        return False
    if signed_area(new) * signed_area(old) <= 0:
        return False
    return is_simple(new)


def translate_hidden_edges(
    view, built: dict[str, list[dict[str, Any]]], records: dict[str, dict[str, Any]]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Shift each hidden edge by the axis slope times its snapped opposite edge's offset; returns (objects, report).
    Hidden: under ``HIDDEN_MAX_VIS`` visible on the pre-snap quad and not found by the junction search."""
    view = Path(view)
    snapped = snapped_edges(built, records)
    rigid, pairs = rigidity(snapped)
    slopes, items = fit_slopes(snapped)
    fires = bool(pairs >= MIN_PAIRS and rigid >= RIGIDITY_MIN)
    report: dict[str, Any] = dict(
        rigidity=None if np.isnan(rigid) else round(rigid, 4), pairs=pairs, fires=fires,
        slope_x=round(slopes['x'], 4), slope_y=round(slopes['y'], 4), slope_items=items, targets=0,
        skipped_gt3=0, skipped_invalid=0, modules_moved=0, edges_moved=0, images_changed=0)
    out = dict(built)
    if not fires:
        return out, report
    by_module: dict[tuple[str, int], list[str]] = {}
    for key, m, side in snapped:
        by_module.setdefault((key, m), []).append(side)
    frames: dict[str, list[int]] = {}
    for key, m in by_module:
        frames.setdefault(key, []).append(m)
    for key in sorted(frames):
        objects = built[key]
        record = records[key]
        image = cv2.imread(str(view / key))
        height, width = image.shape[:2]
        mask = image.max(2) > THR_FC
        mask_t = np.ascontiguousarray(mask.T)
        sides_all = [np.hypot(*(np.roll(np.asarray(o['points'], float), -1, 0) - np.asarray(o['points'], float)).T)
                     for o in objects if len(o['points']) == 4]
        median_side = float(np.median(np.concatenate(sides_all))) if sides_all else 0.0
        new_objects = list(objects)
        changed = False
        for m in sorted(frames[key]):
            pre = np.asarray(record['pre'][m]['points'], float)
            pre_sides = sides_idx(pre)
            current = np.asarray(objects[m]['points'], float)
            sides = sides_idx(current)
            if pre_sides is None or sides is None:
                continue
            moves = []
            for side in SIDES:
                if (key, m, side) in snapped or (key, m, OPPOSITE[side]) not in snapped:
                    continue
                if (m, side) in record['own'] or (
                        edge_visible_share(mask, mask_t, pre, pre_sides, side) >= HIDDEN_MAX_VIS):
                    continue
                report['targets'] += 1
                delta = slopes[_axis(side)] * snapped[(key, m, OPPOSITE[side])]['o']
                if abs(delta) > MAX_MOVE:
                    report['skipped_gt3'] += 1
                    continue
                moves.append((side, delta))
            if not moves:
                continue
            q = current.copy()
            for side, delta in moves:
                ia, ib = sides[side]
                q[[ia, ib], 0 if side in 'LR' else 1] += delta
            if not valid_quad(q, current, width, height, median_side):
                report['skipped_invalid'] += len(moves)
                continue
            new_objects[m] = dict(objects[m], points=np.round(q, 3).tolist())
            changed = True
            report['modules_moved'] += 1
            report['edges_moved'] += len(moves)
        if changed:
            out[key] = new_objects
            report['images_changed'] += 1
    return out, report
