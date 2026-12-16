"""Rules that leave one box per module in the built submission, from the module lattice and the non-black mask.

Each submission step maps the submission to a new one and a count report without mutating it; objects it leaves
unchanged keep their identity (the pipeline finds relabelled objects by ``id()``). ``size`` is (width, height) in px.
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon, box as _box

from solarpanel.geometry import mask_vertex, polygons
from solarpanel.geometry.polygons import output_ring


LABEL = 'solar_panel'

COVER, RATIO = 0.97, 1.4  # box B contains box j: >= 97% of j's area inside B and area(B) >= 1.4 x area(j)
# The container rules measure areas in ref, the median area of the non-container boxes in B's non-black component.
MERGED_MIN, MERGED_BAND = 1.8, (0.75, 1.33)
FRAG_BAND, FRAG_INNER_MAX = (0.7, 1.4), 0.6
MIN_REFERENCE_BOXES = 3

ASPECT = (1.4, 2.0)
TOL = 0.15  # relative tolerance of a row: one module side across, n module sides along
NS = (2, 3, 4)  # modules per row
COVERED = 0.5  # a piece is dropped when other boxes cover at least this share of it
SEAM = 0.2  # x the local module short side: largest distance from a cut end to a vertex of a nearby box
K_NEAR, NEAR_DIST, NEAR_MIN = 6, 2.5, 3  # local module: <= 6 nearest boxes within 2.5 x sqrt(own area), >= 3 used

STEP = (0.85, 1.25)  # neighbour centre offset along an axis, x the box side along it: one lattice step
PERP = 0.15  # neighbour centre offset across the axis stays below this x the box side across it
SIZE_TOL = 0.12
MASK_MIN = 0.90
COVER_MAX = 0.20
DUP_IOU = 0.3
ROUNDS = 3
EDGE_MIN = 0.15  # least share of a border-cut new box inside the image
LABELS = ('solar_panel', 'hotspot')  # labels of the boxes that act as lattice modules; others only count as cover

BIG_MIN = 1.8  # a box of at least this many local module areas may be replaced by lattice cells
CELL_IN = 0.5
COVER_MIN = 0.6  # least share of the box's non-black pixels that its free cells cover
MULTI_MIN = 1.5  # least box area, in median areas of its free cells

OVERLAP_IOU_MIN, OVERLAP_SMALL_MIN = 0.3, 0.5
OVERLAP_MATCH, OVERLAP_MISS = 0.7, 0.5
OVERLAP_UNCOVER_MAX = 0.20
BORDER_PX = 1.0

HOLE_FILL_OPEN_FRAC, HOLE_FILL_OPEN_MIN = 0.3, 3  # opening side: 0.3 x the median short side, >= 3 px, made odd
HOLE_FILL_AREA = (0.6, 1.4)  # hole area, x the median module area
HOLE_FILL_RATIO_MIN = 0.85
HOLE_FILL_SIDE = (0.75, 1.33)  # rectangle sides, x the median module sides
HOLE_FILL_LOCAL = (0.75, 1.33)  # new box area, x its local module area

MIN_BOXES = 8
IRREG = (0.88, 1.12)  # regular box: minimum-area rectangle sides within this band of the local module sides
UNCOVERED_OPEN = 5  # px, side of the square opening of the uncovered non-black mask: drops strips under 5 px wide
UNCOVERED_TOUCH_DIL, UNCOVERED_TOUCH_PX = 7, 10  # a box touches a hole that, dilated by 7 x 7, meets it in >= 10 px
K_IN = 0.5
SPILL = 0.85
MAX_CELLS = 4
BESIDE_HOLE_BORDER_PX = 2
BESIDE_HOLE_MIN_HOLE = 0.10  # least hole area, x the median module area
BESIDE_HOLE_COVER_NEW = 0.90
BESIDE_HOLE_COVER_GAIN = 0.10
OFF_LATTICE_MIN_HOLE = 0.04  # least hole area, x the median module area
OFF_LATTICE_COVER_NEW = 0.90
OFF_LATTICE_GAIN = 0.08  # least gain of covered free territory over the removed boxes, x the median module area
OFF = 0.08  # a regular box is off the lattice when its centre is off by more than this x its side on an axis


def _poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def components(mask):
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return lab


def comp_of(points, poly, lab):
    h, w = lab.shape
    c = poly.centroid
    x, y = int(np.floor(c.x)), int(np.floor(c.y))
    if 0 <= x < w and 0 <= y < h and lab[y, x] > 0:
        return int(lab[y, x])
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points, float)).astype(np.int32)], 1)
    ids = lab[m > 0]
    ids = ids[ids > 0]
    return int(np.bincount(ids).argmax()) if len(ids) else 0


def container_kind(aB, rel, ref):
    half = 0.5 * len(rel)
    if aB >= MERGED_MIN * ref and sum(MERGED_BAND[0] <= r <= MERGED_BAND[1] for r in rel) >= half:
        return 'merged'
    if FRAG_BAND[0] * ref <= aB <= FRAG_BAND[1] * ref and sum(r < FRAG_INNER_MAX for r in rel) >= half:
        return 'fragment'
    return 'none'


def decide_containers(objs, mask):
    """Indices to remove (merged containers, or fragments inside a one-module container) and a record per container."""
    idx = [i for i, o in enumerate(objs) if o['label'] == LABEL]
    if len(idx) < 2:
        return set(), []
    P = {i: _poly(objs[i]['points']) for i in idx}
    tree = shapely.STRtree([P[i] for i in idx])
    inner = collections.defaultdict(list)
    for i in idx:
        p = P[i]
        if p.area <= 0:
            continue
        for b in tree.query(p):
            j = idx[int(b)]
            if j == i or P[j].area <= 0:
                continue
            if p.intersection(P[j]).area / P[j].area >= COVER and p.area >= RATIO * P[j].area:
                inner[i].append(j)
    if not inner:
        return set(), []
    lab = components(mask)
    comp = {i: comp_of(objs[i]['points'], P[i], lab) for i in idx}
    noncont = [i for i in idx if i not in inner]
    removed, info = set(), []
    for B, js in inner.items():
        same = [P[i].area for i in noncont if comp[i] == comp[B]]
        aB = P[B].area
        if len(same) >= MIN_REFERENCE_BOXES:
            ref = float(np.median(same))
            rel = [P[j].area / ref for j in js]
            action = container_kind(aB, rel, ref)
        else:
            ref, rel, action = None, None, 'none'
        if action == 'merged':
            removed.add(B)
        elif action == 'fragment':
            removed.update(j for j, r in zip(js, rel) if r < FRAG_INNER_MAX)
        info.append(dict(B=B, inner=list(js), action=action, ref=ref, n_comp_noncontainers=len(same)))
    return removed, info


def remove_merged(objs, mask):
    removed, info = decide_containers(objs, mask)
    return [o for i, o in enumerate(objs) if i not in removed], info


def mean_sides(points):
    p = np.asarray(points, float)
    e = [np.linalg.norm(p[(k + 1) % 4] - p[k]) for k in range(4)]
    return (e[0] + e[2]) / 2, (e[1] + e[3]) / 2


def cut_ends(points, n, split_first):
    p = np.asarray(points, float)
    if split_first:
        A0, A1, B0, B1 = p[0], p[1], p[3], p[2]
    else:
        A0, A1, B0, B1 = p[1], p[2], p[0], p[3]
    return [(A0 + k / n * (A1 - A0), B0 + k / n * (B1 - B0)) for k in range(1, n)]


def matches(points, dom):
    """Splits ``(n, split_first, misfit)`` that make the box a row of n modules of sides ``dom[:2]``, within ``TOL``."""
    if len(points) != 4:
        return []
    a, b = mean_sides(points)
    s0, l0 = dom[:2]
    out = []
    for split_first, (ss, sk) in ((True, (a, b)), (False, (b, a))):
        for u, w in ((s0, l0), (l0, s0)):
            if not (1 - TOL) <= sk / w <= (1 + TOL):
                continue
            for n in NS:
                if n * (1 - TOL) <= ss / u <= n * (1 + TOL):
                    out.append((n, split_first, abs(ss / u / n - 1) + abs(sk / w - 1)))
    return out


def seam_ok(points, n, split_first, verts, dom):
    if len(verts) == 0:
        return False
    tol = SEAM * min(dom[:2])
    for e0, e1 in cut_ends(points, n, split_first):
        if min(np.linalg.norm(verts - e0, axis=1).min(), np.linalg.norm(verts - e1, axis=1).min()) > tol:
            return False
    return True


def split(points, n, split_first):
    """The n pieces between the cuts of ``cut_ends``, each in the vertex order of the original quadrilateral."""
    p = np.asarray(points, float)
    if split_first:
        A0, A1, B0, B1 = p[0], p[1], p[3], p[2]
    else:
        A0, A1, B0, B1 = p[1], p[2], p[0], p[3]
    out = []
    for k in range(n):
        t0, t1 = k / n, (k + 1) / n
        a0, a1 = A0 + t0 * (A1 - A0), A0 + t1 * (A1 - A0)
        b0, b1 = B0 + t0 * (B1 - B0), B0 + t1 * (B1 - B0)
        out.append([a0, a1, b1, b0] if split_first else [b0, a0, a1, b1])
    return [np.asarray(q).tolist() for q in out]


def local_module(i, idx, P, objs, C, A):
    """``(s0, l0, n)``: median short and long side (px) of the n like-sized boxes nearest to box ``i``, or None."""
    pos = idx.index(i)
    d = np.linalg.norm(C - C[pos], axis=1)
    d[pos] = np.inf
    lim = NEAR_DIST * math.sqrt(A[pos])
    cand = []
    for q in np.argsort(d):
        if d[q] > lim or len(cand) >= K_NEAR:
            break
        j = idx[q]
        if len(objs[j]['points']) != 4 or A[q] <= 0:
            continue
        if P[i].intersection(P[j]).area > 0.05 * A[q]:
            continue
        cand.append(j)
    if len(cand) < NEAR_MIN:
        return None
    med = np.median([P[j].area for j in cand])
    use = [j for j in cand if 0.75 <= P[j].area / med <= 1.33]
    if len(use) < NEAR_MIN:
        return None
    S = np.array([sorted(mean_sides(objs[j]['points'])) for j in use])
    s0, l0 = float(np.median(S[:, 0])), float(np.median(S[:, 1]))
    if not ASPECT[0] <= l0 / s0 <= ASPECT[1]:
        return None
    return s0, l0, len(use)


def decide_rows(objs):
    """``{box index: pieces that replace it (may be none)}`` for boxes that form a row of n modules, and a report."""
    idx = [i for i, o in enumerate(objs) if o['label'] == LABEL]
    if len(idx) < NEAR_MIN + 1:
        return {}, dict(boxes=[])
    P = {i: _poly(objs[i]['points']) for i in idx}
    tree = shapely.STRtree([P[i] for i in idx])
    C = np.array([P[i].centroid.coords[0] if P[i].area > 0 else (np.inf, np.inf) for i in idx])
    A = np.array([P[i].area for i in idx])
    plan, info = {}, dict(boxes=[])
    for i in idx:
        if len(objs[i]['points']) != 4 or P[i].area <= 0:
            continue
        ref = local_module(i, idx, P, objs, C, A)
        if ref is None:
            continue
        cands = matches(objs[i]['points'], ref)
        if not cands:
            continue
        near = [idx[int(b)] for b in tree.query(P[i].buffer(SEAM * min(ref[:2]) + 1.0)) if idx[int(b)] != i]
        verts = np.array([v for j in near if len(objs[j]['points']) == 4 for v in objs[j]['points']],
                         float).reshape(-1, 2)
        ok = sorted([c for c in cands if seam_ok(objs[i]['points'], c[0], c[1], verts, ref)], key=lambda c: c[2])
        if not ok:
            continue
        n, sf = ok[0][:2]
        pieces = split(objs[i]['points'], n, sf)
        others = [P[idx[int(b)]] for b in tree.query(P[i]) if idx[int(b)] != i]
        U = shapely.union_all(others) if others else None
        keep = []
        for q in pieces:
            g = _poly(q)
            cov = g.intersection(U).area / g.area if (U is not None and g.area > 0) else 0.0
            if cov < COVERED:
                keep.append(q)
        info['boxes'].append(dict(i=i, n=n, split_first=sf, n_kept=len(keep)))
        plan[i] = keep
    return plan, info


def split_rows(objs):
    plan, info = decide_rows(objs)
    if not plan:
        return objs, info
    out = []
    for i, o in enumerate(objs):
        if i not in plan:
            out.append(o)
            continue
        for q in plan[i]:
            out.append(dict(o, points=[[float(x), float(y)] for x, y in q]))
    return out, info


def _axes(p):
    e0 = ((p[1] - p[0]) + (p[2] - p[3])) / 2
    e1 = ((p[3] - p[0]) + (p[2] - p[1])) / 2
    L0, L1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if L0 <= 0 or L1 <= 0:
        return None
    return e0 / L0, e1 / L1, L0, L1


def _mask_frac(Q, mask):
    h, w = mask.shape
    ras = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ras, [np.round(Q * 1.0).astype(np.int32)], 1)
    n = int(ras.sum())
    return 0.0 if n == 0 else float((ras.astype(bool) & mask.astype(bool)).sum()) / n


def decide_completion(objs, mask, size):
    """New boxes (point lists) at the empty lattice positions of an image, and a report."""
    W, H = size
    refs = [np.asarray(o['points'], float) for o in objs if o['label'] in LABELS and len(o['points']) == 4]
    refs = [p for p in refs if _poly(p).area > 0 and _axes(p) is not None]
    allpolys = [_poly(o['points']) for o in objs if len(o['points']) >= 3]
    allpolys = [g for g in allpolys if g.area > 0]
    U = shapely.union_all(allpolys) if allpolys else None
    added, info = [], dict(rounds=[], rejected=dict(image=0, mask=0, cover=0, dup=0))
    for rnd in range(ROUNDS):
        if len(refs) < 2:
            break
        C = np.array([p.mean(0) for p in refs])
        S = np.array([sorted(_axes(p)[2:]) for p in refs])
        new = []
        for a, p in enumerate(refs):
            u0, u1, L0, L1 = _axes(p)
            d = np.linalg.norm(C - C[a], axis=1)
            near = np.where((d > 0) & (d < 1.6 * max(L0, L1)))[0]
            adj = []
            for b in near:
                if np.abs(S[b] / S[a] - 1).max() > SIZE_TOL:
                    continue
                v = C[b] - C[a]
                for ax, (u, L, uo, Lo) in enumerate(((u0, L0, u1, L1), (u1, L1, u0, L0))):
                    t = float(v @ u)
                    if STEP[0] <= abs(t) / L <= STEP[1] and abs(float(v @ uo)) < PERP * Lo:
                        adj.append((ax, int(np.sign(t)), v))
            have = {(ax, s) for ax, s, _ in adj}
            for ax, s, v in adj:
                if (ax, -s) in have:
                    continue
                Q = p - v
                G = _poly(Q)
                if G.area <= 0:
                    continue
                whole = Q[:, 0].min() >= 0 and Q[:, 1].min() >= 0 and Q[:, 0].max() <= W and Q[:, 1].max() <= H
                if not whole:
                    Gc = G.intersection(_box(0, 0, W, H))
                    if Gc.is_empty or Gc.geom_type != 'Polygon' or Gc.area < EDGE_MIN * G.area:
                        info['rejected']['image'] += 1
                        continue
                    G = Gc
                    Q = np.asarray(Gc.exterior.coords, float)[:-1]
                if U is not None and G.intersection(U).area > COVER_MAX * G.area:
                    info['rejected']['cover'] += 1
                    continue
                if _mask_frac(Q, mask) < MASK_MIN:
                    info['rejected']['mask'] += 1
                    continue
                if any(G.intersection(_poly(q)).area > DUP_IOU * G.union(_poly(q)).area for q, _ in new):
                    info['rejected']['dup'] += 1
                    continue
                new.append((Q, whole))
        info['rounds'].append(len(new))
        info.setdefault('edge', 0)
        info['edge'] += sum(not w for _, w in new)
        if not new:
            break
        added += [q for q, _ in new]
        refs += [q for q, w in new if w]
        polys = [_poly(q) for q, _ in new]
        U = shapely.union_all(([U] if U is not None else []) + polys)
    return [[[float(x), float(y)] for x, y in q] for q in added], info


def complete(objs, mask, size):
    quads, info = decide_completion(objs, mask, size)
    return list(objs) + [dict(label='solar_panel', points=q) for q in quads], info


def _raster(polys, shape):
    r = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(r, [np.round(np.asarray(p, float)).astype(np.int32)], 1)
    return r.astype(bool)


def decide_replacement(objs, mask, size):
    """``{box index: cells that replace it}`` and a record per box of >= ``BIG_MIN`` local module areas."""
    idx = [i for i, o in enumerate(objs) if o['label'] == 'solar_panel']
    if len(idx) < NEAR_MIN + 1:
        return {}, []
    P = {i: _poly(objs[i]['points']) for i in idx}
    C = np.array([P[i].centroid.coords[0] if P[i].area > 0 else (np.inf, np.inf) for i in idx])
    A = np.array([P[i].area for i in idx])
    big = {}
    for i in idx:
        if len(objs[i]['points']) != 4 or P[i].area <= 0:
            continue
        ref = local_module(i, idx, P, objs, C, A)
        if ref is None:
            continue
        rel = P[i].area / (ref[0] * ref[1])
        if rel >= BIG_MIN:
            big[i] = rel
    if not big:
        return {}, []
    rest = [o for k, o in enumerate(objs) if k not in big]
    quads, _ = decide_completion(rest, mask, size)
    G = [_poly(q) for q in quads]
    m = mask.astype(bool)
    cells_of = {i: [k for k, g in enumerate(G) if g.area > 0 and g.intersection(P[i]).area >= CELL_IN * g.area]
                for i in big}
    Bm = {i: _raster([objs[i]['points']], m.shape) & m for i in big}
    others = [_poly(o['points']) for k, o in enumerate(objs) if k not in big and len(o['points']) >= 3]
    others = [g for g in others if g.area > 0]
    repl = set(big)
    for _ in range(len(big) + 1):  # a big box that stays covers the cells of the others: iterate to a fixed point
        kept = others + [P[i] for i in big if i not in repl]
        U = shapely.union_all(kept) if kept else None
        good = {i: [k for k in cells_of[i]
                    if U is None or G[k].intersection(U).area <= COVER_MAX * G[k].area] for i in big}
        new = set()
        for i in big:
            ks = good[i]
            if not ks:
                continue
            cov = float((Bm[i] & _raster([quads[k] for k in ks], m.shape)).sum() / max(int(Bm[i].sum()), 1))
            multi = float(P[i].area / np.median([G[k].area for k in ks]))
            if cov >= COVER_MIN and multi >= MULTI_MIN:
                new.add(i)
        if new == repl:
            break
        repl = new
    plan, info = {}, []
    for i, rel in big.items():
        ks = good[i] if i in repl else cells_of[i]
        cov = float((Bm[i] & _raster([quads[k] for k in ks], m.shape)).sum() / max(int(Bm[i].sum()), 1)) if ks else 0.0
        multi = float(P[i].area / np.median([G[k].area for k in ks])) if ks else 0.0
        info.append(dict(i=i, rel=round(rel, 2), n_cells=len(ks), cover=round(cov, 3), multi=round(multi, 2),
                         replace=i in repl))
        if i in repl:
            plan[i] = [quads[k] for k in ks]
    return plan, info


def replace_multi(objs, mask, size):
    plan, info = decide_replacement(objs, mask, size)
    out = []
    for k, o in enumerate(objs):
        if k not in plan:
            out.append(o)
            continue
        out += [dict(label='solar_panel', points=[[float(x), float(y)] for x, y in q]) for q in plan[k]]
    return out, info


def _iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def near_border(points, size):
    p = np.asarray(points, float)
    w, h = size
    return bool(((p[:, 0] <= BORDER_PX) | (p[:, 0] >= w - BORDER_PX)
                 | (p[:, 1] <= BORDER_PX) | (p[:, 1] >= h - BORDER_PX)).any())


def decide_overlaps(objs, mask, size):
    """Sorted indices of boxes to delete, and a record per judged pair of overlapping same-label 4-point boxes."""
    P = {i: _poly(o['points']) for i, o in enumerate(objs) if len(o['points']) >= 3}
    P = {i: g for i, g in P.items() if g.area > 0}
    dead, recs = set(), []
    h, w = mask.shape
    m = mask.astype(bool)
    for lab in LABELS:
        own = [i for i in P if objs[i]['label'] == lab and len(objs[i]['points']) == 4]
        if len(own) < 2:
            continue
        tree = shapely.STRtree([P[i] for i in own])
        pairs = sorted({(min(own[a], own[int(b)]), max(own[a], own[int(b)]))
                        for a in range(len(own)) for b in tree.query(P[own[a]]) if own[int(b)] != own[a]})
        for i, j in pairs:
            if i in dead or j in dead:
                continue
            inter = P[i].intersection(P[j]).area
            if inter <= 0:
                continue
            iou = inter / P[i].union(P[j]).area
            small = inter / min(P[i].area, P[j].area)
            if not (iou > OVERLAP_IOU_MIN or small > OVERLAP_SMALL_MIN):
                continue
            rest = [o for k, o in enumerate(objs) if k not in (i, j) and k not in dead]
            quads, _ = decide_completion(rest, mask, size)
            region = P[i].union(P[j])
            cells = [g for g in (_poly(q) for q in quads) if g.area > 0 and g.intersection(region).area > 0]
            bi = max((_iou(P[i], g) for g in cells), default=0.0)
            bj = max((_iou(P[j], g) for g in cells), default=0.0)
            rec = dict(i=i, j=j, iou=round(iou, 3), small=round(small, 3), n_cells=len(cells), best_i=round(bi, 3),
                       best_j=round(bj, 3), drop=None)
            drop = (j if (bi >= OVERLAP_MATCH and bj < OVERLAP_MISS)
                    else i if (bj >= OVERLAP_MATCH and bi < OVERLAP_MISS) else None)
            if drop is not None and near_border(objs[drop]['points'], size):
                rec['guard'] = True
                drop = None
            if drop is not None:
                ras = _raster([objs[drop]['points']], (h, w))
                cov = _raster([objs[k]['points'] for k in P if k != drop and k not in dead], (h, w))
                vis = ras & m
                unc = int((vis & ~cov).sum())
                rec['uncover'] = round(unc / max(int(vis.sum()), 1), 3)
                if unc <= OVERLAP_UNCOVER_MAX * max(int(vis.sum()), 1):
                    rec['drop'] = drop
                    dead.add(drop)
            recs.append(rec)
    return sorted(dead), recs


def remove_overlaps(objs, mask, size):
    dead, info = decide_overlaps(objs, mask, size)
    drop = set(dead)
    return [o for k, o in enumerate(objs) if k not in drop], info


def _corners(xs, ys):
    """Corners of the pixel squares at (xs, ys): pixel (x, y) covers [x, x + 1] x [y, y + 1]."""
    return np.concatenate([np.stack([xs + dx, ys + dy], 1) for dx in (0, 1) for dy in (0, 1)]).astype(np.float32)


def _clockwise(box):
    """Vertices in clockwise order on screen (y down), starting at the smallest x + y."""
    b = np.asarray(box, float)
    c = b.mean(0)
    ang = np.arctan2(b[:, 1] - c[1], b[:, 0] - c[0])
    b = b[np.argsort(ang)]
    return np.roll(b, -int(np.argmin(b.sum(1))), 0)


def module_stats(objs):
    """``dict(area, short, long, n)``: medians (px^2, px) and count of the 4-point ``solar_panel`` boxes, or None."""
    quads = [np.asarray(o['points'], np.float32) for o in objs if o['label'] == LABEL and len(o['points']) == 4]
    if not quads:
        return None
    areas = np.array([cv2.contourArea(q) for q in quads])
    areas = areas[areas > 0]
    sides = np.array([sorted(cv2.minAreaRect(q)[1]) for q in quads])
    if len(areas) == 0:
        return None
    return dict(area=float(np.median(areas)), short=float(np.median(sides[:, 0])), long=float(np.median(sides[:, 1])),
                n=len(quads))


def hole_candidates(objs, mask):
    """Module-area components of the opened uncovered non-black mask; ``rect`` encloses the unopened ones under each."""
    st = module_stats(objs)
    if st is None:
        return []
    h, w = mask.shape
    cov = _raster([o['points'] for o in objs if len(o['points']) >= 3], (h, w))
    unc = (mask.astype(bool) & ~cov).astype(np.uint8)
    k = int(round(HOLE_FILL_OPEN_FRAC * st['short']))
    k = max(HOLE_FILL_OPEN_MIN, k)
    k += (k % 2 == 0)
    opened = cv2.morphologyEx(unc, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    _, lab0, _, _ = cv2.connectedComponentsWithStats(unc, connectivity=8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    out = []
    for c in range(1, n):
        area = int(stats[c, cv2.CC_STAT_AREA])
        if not (HOLE_FILL_AREA[0] * st['area'] <= area <= HOLE_FILL_AREA[1] * st['area']):
            continue
        ys, xs = np.nonzero(lab == c)
        (_cx, _cy), (rw, rh), ang = cv2.minAreaRect(_corners(xs, ys))
        fill = area / max(rw * rh, 1e-9)
        s_short, s_long = sorted((rw, rh))
        x0, y0, bw, bh = (int(stats[c, i]) for i in range(4))
        touch_lr = x0 <= 0 or x0 + bw >= w
        touch_tb = y0 <= 0 or y0 + bh >= h
        if not (touch_lr or touch_tb):
            side_ok = (HOLE_FILL_SIDE[0] <= s_short / st['short'] <= HOLE_FILL_SIDE[1]
                       and HOLE_FILL_SIDE[0] <= s_long / st['long'] <= HOLE_FILL_SIDE[1])
        elif touch_lr and touch_tb:
            side_ok = True  # cut by the border on both axes: no whole side to test
        else:  # the border cuts one axis: the rectangle side along it is cut; test the other against either median side
            th = np.deg2rad(ang)
            d_w = np.array([np.cos(th), np.sin(th)])  # cv2.minAreaRect: the width side runs along (cos ang, sin ang)
            cut_is_w = abs(d_w[0 if touch_lr else 1]) >= 0.7071
            free = rh if cut_is_w else rw
            side_ok = any(HOLE_FILL_SIDE[0] <= free / ref <= HOLE_FILL_SIDE[1] for ref in (st['short'], st['long']))
        orig = np.unique(lab0[lab == c])
        orig = orig[orig > 0]
        oy, ox = np.nonzero(np.isin(lab0, orig))
        out.append(dict(area=area, fill=fill, side_ok=side_ok, ok=bool(fill >= HOLE_FILL_RATIO_MIN and side_ok),
                        rect=cv2.minAreaRect(_corners(ox, oy))))
    return out


def decide_holes(objs, mask, size, modality):
    cands = hole_candidates(objs, mask)
    new = []
    for cd in cands:
        if not cd['ok']:
            continue
        p = _clockwise(cv2.boxPoints(cd['rect']))
        found = mask_vertex.recover(p, mask)
        ends = {} if found is None else found[1]
        q, _, _ = mask_vertex.rebuild(p, ends, modality)
        new.append(dict(label=LABEL, points=output_ring((p if q is None else q).tolist(), size)))
    return new, cands


def hole_box_ok(objs, k, size):
    """``(keep, reason)`` for new box ``k``: no vertex within 1 px of the border, area within ``HOLE_FILL_LOCAL``."""
    w, h = size
    p = np.asarray(objs[k]['points'], float)
    if p[:, 0].min() <= 1 or p[:, 1].min() <= 1 or p[:, 0].max() >= w - 1 or p[:, 1].max() >= h - 1:
        return False, 'border'
    o2 = [dict(o, label=LABEL) if o['label'] in LABELS else o for o in objs]
    idx = [i for i, o in enumerate(o2) if o['label'] == LABEL]
    P = {i: _poly(o2[i]['points']) for i in idx}
    C = np.array([P[i].centroid.coords[0] if P[i].area > 0 else (np.inf, np.inf) for i in idx])
    A = np.array([P[i].area for i in idx])
    ref = local_module(k, idx, P, o2, C, A)
    if ref is None:
        return False, 'noref'
    rel = P[k].area / (ref[0] * ref[1])
    return (HOLE_FILL_LOCAL[0] <= rel <= HOLE_FILL_LOCAL[1]), f'rel {rel:.2f}'


def fill_hole_boxes(objs, mask, size, modality):
    new, cands = decide_holes(objs, mask, size, modality)
    if not new:
        return list(objs), dict(candidates=len(cands), proposed=0, added=0)
    full = list(objs) + new
    kept = [o for k, o in enumerate(new, start=len(objs)) if hole_box_ok(full, k, size)[0]]
    return list(objs) + kept, dict(candidates=len(cands), proposed=len(new), added=len(kept))


def _mask(view: Path, key: str):
    modality = 'EO' if '/EO/' in key else 'IR'
    return polygons.nonblack_mask(Path(view) / key, polygons.MASK_REFINEMENT_PARAMS[modality]['T'])


def merged_boxes(view: Path, built: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Remove containers that merge several modules and fragments inside a one-module container, on every image."""
    out, removed, images = {}, 0, 0
    for key, objs in built.items():
        if len(objs) < 2:
            out[key] = objs
            continue
        kept, info = remove_merged(objs, _mask(view, key))
        out[key] = kept
        if len(kept) != len(objs):
            images += 1
            removed += len(objs) - len(kept)
    return out, dict(rule='S2', boxes_removed=removed, images=images)


def row_splits(built: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Split boxes that span several modules in a row, on every image."""
    out, acted, pieces, images = {}, 0, 0, 0
    for key, objs in built.items():
        new, info = split_rows(objs)
        out[key] = new
        acted += len(info['boxes'])
        pieces += sum(b['n_kept'] for b in info['boxes'])
        images += bool(info['boxes'])
    return out, dict(rule='M', boxes_acted=acted, pieces_added=pieces, images=images)


def completions(view: Path, built: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Add boxes at the lattice positions that have none, on every image."""
    out, added, border = {}, 0, 0
    for key, objs in built.items():
        if len(objs) < 2:
            out[key] = objs
            continue
        size = polygons.image_size(str(Path(view) / key))
        new, info = complete(objs, _mask(view, key), size)
        out[key] = new
        added += len(new) - len(objs)
        border += info.get('edge', 0)
    return out, dict(rule='C', boxes_added=added, border_cut=border)


def lattice_replacements(view: Path, built: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Replace multi-module boxes by their lattice cells, on every image."""
    out, boxes, cells, images = {}, 0, 0, 0
    for key, objs in built.items():
        size = polygons.image_size(str(Path(view) / key))
        new, info = replace_multi(objs, _mask(view, key), size)
        out[key] = new
        replaced = [d for d in info if d['replace']]
        boxes += len(replaced)
        cells += sum(d['n_cells'] for d in replaced)
        images += bool(replaced)
    return out, dict(rule='R', boxes_replaced=boxes, cells=cells, images=images)


def overlap_removals(view: Path, built: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Delete one of two overlapping boxes when the lattice supports only the other, on every image."""
    out, removed, images, guarded = {}, 0, 0, 0
    for key, objs in built.items():
        size = polygons.image_size(str(Path(view) / key))
        new, info = remove_overlaps(objs, _mask(view, key), size)
        out[key] = new
        removed += len(objs) - len(new)
        images += len(new) != len(objs)
        guarded += sum(bool(d.get('guard')) for d in info)
    return out, dict(rule="L'", boxes_removed=removed, images=images, border_guarded=guarded)


def hole_fills(view: Path, built: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Add boxes for module-sized non-black regions that no object covers, on every image."""
    out, proposed, added, images = {}, 0, 0, 0
    for key, objs in built.items():
        size = polygons.image_size(str(Path(view) / key))
        new, info = fill_hole_boxes(objs, _mask(view, key), size, 'EO' if '/EO/' in key else 'IR')
        out[key] = new
        proposed += info['proposed']
        added += info['added']
        images += bool(info['added'])
    return out, dict(rule='H', boxes_proposed=proposed, boxes_added=added, images=images)


def _local_info(objs):
    idx = [i for i, o in enumerate(objs) if o['label'] == 'solar_panel']
    polys = {i: _poly(objs[i]['points']) for i in idx}
    centres = np.array([polys[i].centroid.coords[0] if polys[i].area > 0 else (np.inf, np.inf) for i in idx])
    areas = np.array([polys[i].area for i in idx])
    return idx, polys, centres, areas


def _holes(objs, mask, area, min_area):
    h, w = mask.shape
    covered = _raster([o['points'] for o in objs if len(o['points']) >= 3], (h, w))
    uncovered = (mask.astype(bool) & ~covered).astype(np.uint8)
    opened = cv2.morphologyEx(uncovered, cv2.MORPH_OPEN, np.ones((UNCOVERED_OPEN, UNCOVERED_OPEN), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    comps = {c: labels == c for c in range(1, n) if stats[c, cv2.CC_STAT_AREA] >= min_area * area}
    dilated = {c: cv2.dilate(m.astype(np.uint8), np.ones((UNCOVERED_TOUCH_DIL, UNCOVERED_TOUCH_DIL), np.uint8)) > 0
               for c, m in comps.items()}
    return comps, dilated


def _border_box(points, size) -> bool:
    W, H = size
    return bool(points[:, 0].min() <= BESIDE_HOLE_BORDER_PX or points[:, 1].min() <= BESIDE_HOLE_BORDER_PX
                or points[:, 0].max() >= W - BESIDE_HOLE_BORDER_PX or points[:, 1].max() >= H - BESIDE_HOLE_BORDER_PX)


def _groups(members, adjacent):
    parent = {i: i for i in members}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in members:
        for b in members:
            if a < b and set(adjacent[a]) & set(adjacent[b]):
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in members:
        groups.setdefault(find(i), []).append(i)
    return groups


def decide_beside_hole(objs, mask, size) -> tuple[list[dict], dict]:
    """Re-cut plans ``[{'remove': box indices, 'cells': quads}]`` for irregular boxes beside a hole, and a report."""
    info: dict[str, Any] = dict(suspects=[], clusters=[])
    q4 = [i for i, o in enumerate(objs) if o['label'] == 'solar_panel' and len(o['points']) == 4]
    if len(q4) < MIN_BOXES:
        return [], info
    idx, polys, centres, areas = _local_info(objs)
    stats = module_stats(objs)
    if stats is None:
        return [], info
    h, w = mask.shape
    comps, dilated = _holes(objs, mask, stats['area'], BESIDE_HOLE_MIN_HOLE)
    if not comps:
        return [], info
    suspects, adjacent = [], {}
    for i in q4:
        points = np.asarray(objs[i]['points'], float)
        ref = local_module(i, idx, polys, objs, centres, areas)
        if ref is None:
            continue
        a, b = sorted(cv2.minAreaRect(points.astype(np.float32))[1])
        regular = IRREG[0] <= a / ref[0] <= IRREG[1] and IRREG[0] <= b / ref[1] <= IRREG[1]
        if _border_box(points, size):  # the image border can only shorten a box: only a too-long side is irregular
            regular = not (a / ref[0] > IRREG[1] or b / ref[1] > IRREG[1])
        if regular:
            continue
        raster = _raster([points], (h, w))
        touch = [c for c in comps if int((dilated[c] & raster).sum()) >= UNCOVERED_TOUCH_PX]
        if not touch:
            continue
        suspects.append(i)
        adjacent[i] = touch
        info['suspects'].append(dict(i=i, a=round(a / ref[0], 3), b=round(b / ref[1], 3), comps=touch))
    if not suspects:
        return [], info
    groups = _groups(suspects, adjacent)
    rest = [o for k, o in enumerate(objs) if k not in set(suspects)]
    quads, _ = decide_completion(rest, mask, size)
    cell_polys = [_poly(q) for q in quads]
    in_mask = mask.astype(bool)
    plan = []
    for members in groups.values():
        comp_ids = sorted({c for i in members for c in adjacent[i]})
        old_raster = _raster([objs[i]['points'] for i in members], (h, w))
        territory = old_raster | np.logical_or.reduce([comps[c] for c in comp_ids])
        terr_mask = territory & in_mask
        terr_area = max(int(terr_mask.sum()), 1)
        old = old_raster & terr_mask
        ks = [k for k, g in enumerate(cell_polys)
              if g.area > 0 and (territory & _raster([quads[k]], (h, w))).sum()
              >= K_IN * max(int(_raster([quads[k]], (h, w)).sum()), 1)]
        rec = dict(members=members, comps=comp_ids, n_cells=len(ks), cov_old=round(float(old.sum()) / terr_area, 3),
                   ok=False, why='')
        info['clusters'].append(rec)
        if not ks:
            rec['why'] = 'nocells'
            continue
        if len(ks) > MAX_CELLS:
            rec['why'] = 'toomany'
            continue
        cells = _raster([quads[k] for k in ks], (h, w))
        cov_new = float((cells & terr_mask).sum()) / terr_area
        spill = float((cells & territory).sum()) / max(int(cells.sum()), 1)
        rec.update(cov_new=round(cov_new, 3), spill=round(spill, 3))
        if cov_new < BESIDE_HOLE_COVER_NEW:
            rec['why'] = 'cov_new'
            continue
        if cov_new - rec['cov_old'] < BESIDE_HOLE_COVER_GAIN:  # cov_old as rounded to 3 decimals in the record
            rec['why'] = 'gain'
            continue
        if spill < SPILL:
            rec['why'] = 'spill'
            continue
        rec['ok'] = True
        plan.append(dict(remove=list(members), cells=[quads[k] for k in ks]))
    return plan, info


def _adjacent_step(v, axes, sides, sign) -> bool:
    t = sign * float(v @ axes[0]) / sides[0]
    return STEP[0] <= t <= STEP[1] and abs(float(v @ axes[1])) < PERP * sides[1]


def lattice_offset(objs, i, intact):
    """Per-axis offset (box sides) of box ``i``'s centre from its ``intact`` neighbours' mean prediction, or None."""
    points = np.asarray(objs[i]['points'], float)
    axes = _axes(points)
    if axes is None:
        return None
    u0, u1, L0, L1 = axes
    own = np.array(sorted((L0, L1)))
    centre = points.mean(0)
    cand = []
    for j in intact:
        q = np.asarray(objs[j]['points'], float)
        axes_j = _axes(q)
        if axes_j is None or np.abs(np.array(sorted(axes_j[2:])) / own - 1).max() > SIZE_TOL:
            continue
        cand.append((j, q.mean(0)))
    preds = []
    for u, o, L, Lo in ((u0, u1, L0, L1), (u1, u0, L1, L0)):
        near = {s: [(j, c) for j, c in cand if _adjacent_step(c - centre, (u, o), (L, Lo), s)] for s in (1, -1)}
        for s in (1, -1):
            for j, c in near[s]:
                for j2, c2 in cand:
                    if j2 != j and _adjacent_step(c2 - c, (u, o), (L, Lo), s):
                        preds.append(c - (c2 - c))
        if near[1] and near[-1]:
            for j, c in near[1]:
                for j2, c2 in near[-1]:
                    preds.append((c + c2) / 2)
    if not preds:
        return None
    d = centre - np.mean(preds, 0)
    return np.array([d @ u0 / L0, d @ u1 / L1])


def decide_off_lattice(objs, mask, size) -> tuple[list[dict], dict]:
    """Re-cut plans, as in ``decide_beside_hole``, for boxes beside a hole that are irregular or off the lattice."""
    info: dict[str, Any] = dict(candidates=[], clusters=[])
    q4 = [i for i, o in enumerate(objs) if o['label'] == 'solar_panel' and len(o['points']) == 4]
    if len(q4) < MIN_BOXES:
        return [], info
    idx, polys, centres, areas = _local_info(objs)
    stats = module_stats(objs)
    if stats is None:
        return [], info
    h, w = mask.shape
    comps, dilated = _holes(objs, mask, stats['area'], OFF_LATTICE_MIN_HOLE)
    if not comps:
        return [], info
    candidates, adjacent, regular = [], {}, {}
    for i in q4:
        points = np.asarray(objs[i]['points'], float)
        ref = local_module(i, idx, polys, objs, centres, areas)
        if ref is None:
            continue
        a, b = sorted(cv2.minAreaRect(points.astype(np.float32))[1])
        regular[i] = IRREG[0] <= a / ref[0] <= IRREG[1] and IRREG[0] <= b / ref[1] <= IRREG[1]
        if _border_box(points, size) and not (a / ref[0] > IRREG[1] or b / ref[1] > IRREG[1]):
            continue
        raster = _raster([points], (h, w))
        touch = [c for c in comps if int((dilated[c] & raster).sum()) >= UNCOVERED_TOUCH_PX]
        if not touch:
            continue
        candidates.append(i)
        adjacent[i] = touch
        info['candidates'].append(dict(i=i, comps=touch))
    if not candidates:
        return [], info
    intact = [i for i in q4 if i not in set(candidates)]
    removable = []
    for n, i in enumerate(candidates):
        if not regular[i]:
            removable.append(i)
            continue
        off = lattice_offset(objs, i, intact)
        info['candidates'][n]['offset'] = None if off is None else [round(float(x), 3) for x in off]
        if off is not None and np.abs(off).max() > OFF:
            removable.append(i)
    info['removable'] = removable
    if not removable:
        return [], info
    groups = _groups(removable, adjacent)
    rest = [o for k, o in enumerate(objs) if k not in set(removable)]
    quads, _ = decide_completion(rest, mask, size)
    cell_polys = [_poly(q) for q in quads]
    in_mask = mask.astype(bool)
    plan = []
    for members in groups.values():
        comp_ids = sorted({c for i in members for c in adjacent[i]})
        holes = np.logical_or.reduce([comps[c] for c in comp_ids])
        territory = _raster([objs[i]['points'] for i in members], (h, w)) | holes
        ks = [k for k, g in enumerate(cell_polys)
              if g.area > 0 and (territory & _raster([quads[k]], (h, w))).sum()
              >= K_IN * max(int(_raster([quads[k]], (h, w)).sum()), 1)]
        rec = dict(members=members, comps=comp_ids, n_cells=len(ks), ok=False, why='')
        info['clusters'].append(rec)
        if not ks:
            rec['why'] = 'nocells'
            continue
        if len(ks) > MAX_CELLS:
            rec['why'] = 'toomany'
            continue
        other = _raster([o['points'] for k2, o in enumerate(objs) if len(o['points']) >= 3 and k2 not in set(members)],
                        (h, w))
        free = territory & in_mask & ~other
        free_area = max(int(free.sum()), 1)
        removed = _raster([objs[i]['points'] for i in members], (h, w))
        cells = _raster([quads[k] for k in ks], (h, w))
        cov_new = float((cells & free).sum()) / free_area
        gain = float((cells & free).sum() - (removed & free).sum()) / stats['area']
        spill = float((cells & territory).sum()) / max(int(cells.sum()), 1)
        rec.update(cov_old=round(float((removed & free).sum()) / free_area, 3), cov_new=round(cov_new, 3),
                   gain=round(gain, 3), spill=round(spill, 3))
        if cov_new < OFF_LATTICE_COVER_NEW:
            rec['why'] = 'cov_new'
            continue
        if gain < OFF_LATTICE_GAIN:
            rec['why'] = 'gain'
            continue
        if spill < SPILL:
            rec['why'] = 'spill'
            continue
        rec['ok'] = True
        plan.append(dict(remove=list(members), cells=[quads[k] for k in ks]))
    return plan, info


def finish(quad, mask, size):
    poly = np.asarray(quad, float)
    final, _, _ = mask_vertex.refine_polygon(poly, mask, 'EO')
    if final is not None:
        poly = np.asarray(final, float)
    return output_ring(poly.tolist(), size)


def apply_rule(decide, objs, mask, size) -> tuple[list[dict[str, Any]], dict]:
    """Remove the boxes a ``decide_*`` plan names and append its finished cells that are valid 4-point rings."""
    plan, info = decide(objs, mask, size)
    if not plan:
        return objs, info  # ``objs`` itself: ``lattice_recuts`` detects changes by identity
    removed = {i for pl in plan for i in pl['remove']}
    new = []
    for pl in plan:
        for quad in pl['cells']:
            points = finish(quad, mask, size)
            if len(points) == 4 and Polygon(points).is_valid and Polygon(points).area > 0:
                new.append(dict(label='solar_panel', points=points))
    info['removed'] = sorted(removed)
    info['added'] = len(new)
    return [o for k, o in enumerate(objs) if k not in removed] + new, info


def lattice_recuts(
        view, built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Re-cut the EO boxes beside uncovered non-black holes into lattice cells; returns ``(submission, report)``."""
    view = Path(view)
    out = dict(built)
    rules = (('X', decide_beside_hole), ('X2', decide_off_lattice))
    counts = {name: dict(images_changed=0, clusters=0, boxes_removed=0, boxes_added=0, rejected={})
              for name, _ in rules}
    rejected: dict[str, collections.Counter] = {name: collections.Counter() for name, _ in rules}
    for key, objects in built.items():
        if '/EO/' not in key:
            continue
        current = objects
        mask = None
        for name, decide in rules:
            if sum(1 for o in current if o['label'] == 'solar_panel' and len(o['points']) == 4) < MIN_BOXES:
                continue
            if mask is None:
                mask = _mask(view, key)
            height, width = mask.shape
            before = current
            current, info = apply_rule(decide, before, mask, (width, height))
            for cluster in info['clusters']:
                if not cluster['ok']:
                    rejected[name][cluster['why']] += 1
            if current is not before:
                row = counts[name]
                row['images_changed'] += 1
                row['clusters'] += sum(1 for c in info['clusters'] if c['ok'])
                row['boxes_removed'] += len(info['removed'])
                row['boxes_added'] += info['added']
        if current is not objects:
            out[key] = current
    for name, _ in rules:
        counts[name]['rejected'] = dict(sorted(rejected[name].items()))
    report = dict(counts, images_changed=sum(1 for k in built if out[k] is not built[k]))
    return out, report
