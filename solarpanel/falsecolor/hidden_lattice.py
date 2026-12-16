"""Moves hidden pseudo-colour IR edges by a mixed-model BLUP of table-level offsets fitted on snapped edges.

Offset ``o`` = snapped cell centre - pre-snapping coordinate; fixed effects per (side, opposite edge visible and not
snapped), random intercept per (frame, table, axis); trend model: position effects and a random slope along the edge.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.falsecolor import mask_cells
from solarpanel.geometry import mask_vertex


HIDDEN_MAX_VIS = mask_cells.HIDDEN_MAX_VIS
ICC_MIN = 0.2
MIN_GROUPS = 30        # groups with >= 2 sources
RIGIDITY_MIN = mask_cells.RIGIDITY_MIN
MIN_PAIRS = mask_cells.MIN_PAIRS
TILT_MIN = 0.10
TILT_GROUPS = 30       # groups with >= 3 sources (own slope fit)
MAX_OFFSET = 2.5       # px: a longer lattice move, hotspot offset included, is not applied
MAX_SOURCE_DISTANCE = 320.0  # px: a target farther from its nearest source gets no lattice move and no BLUP
BLACK_RUN = 6          # px: more black than this beyond an edge end puts the edge on the table outline
HOTSPOT_FACTOR = 0.2533  # norm.ppf(0.6): sd multiple of the posterior 0.6 quantile, optimal with no hotspot outside
CELL_VARIANCE = 1.0 / 12.0  # px^2: variance of an annotation coordinate within its cell, U(n, n + 1)
SD_FLOOR_VARIANCE = 0.01    # px^2
NEIGHBOUR_REACH = 8    # px: depth of the strip outside an edge that neighbour_state reads
NEIGHBOUR_TOL = 0.02   # area share of that strip from which a label counts as present
SLOPE_SCALE = 100.0    # px: unit of the position covariates
UNCHANGED_TOL = 1e-3   # px: a target must still be this close to its pre-snapping coordinate
JOINT_CAP = 3.0        # px: a longer joint move leaves the edge to the lattice plan
SIZE_TREND_MIN = 8     # modules needed for the position trend of the size model
SIZE_VARIANCE_OF_CELL_DIFFERENCE = 1.0 / 6.0   # px^2: 2 * CELL_VARIANCE
JOINT_MIN_ITEMS = 30   # items needed for the own beta of a (side, opposite class)
BRIDGE_CAP = JOINT_CAP  # px: a longer bridge move leaves the edge to the lattice plan
BRIDGE_FLAT = 0.95     # share of rows whose fill must end at one column before a 1-2 px gap (class G)
BRIDGE_NB_TOL = 4.0    # px: largest |L_B - R_A| of right neighbours A -> B (pre-snapping coordinates)
BRIDGE_NB_OVL = 0.5    # least vertical overlap of right neighbours, share of the shorter height
BRIDGE_WINS = 4.0      # px: bridge_components clips residuals to +-BRIDGE_WINS
BRIDGE_MIN_ITEMS = 30  # pseudo-targets needed for theta; items needed for the own moments of a class
BRIDGE_MAX_RUN = 40    # modules: longer runs count as unbounded
BRIDGE_REVEALED = ('S', 'V', 'G')   # left / right classes with a cell (legend: frame_census)
BRIDGE_CLASSES = ('B2', 'B3')       # bridge runs of 2 and of >= 3 modules
BRIDGE_GBAR = 0.587    # px: gap assumed at each touching seam inside a bridge run
BRIDGE_REVEALED_TB = ('S', 'V', 'N')
BRIDGE_R_GW = {0: 0.0, 1: 0.035, 2: 0.120}   # px by gap width: subtracted from psi_G, the outward offset of a G cell
# _bridge_theta parameters: side intercepts; per bound class, the outward offset (px) of the bound's cell centre from
# the run end it marks (XS: a snapped cell across the next seam); delta: width change (px per module toward +x)
BRIDGE_THETA = ('A_L', 'A_R', 'psi_V', 'psi_G', 'psi_S', 'psi_XS', 'delta')
LABELS = mask_cells.HIDDEN_LABELS
SIDES = mask_cells.SIDES
OPPOSITE = mask_cells.OPPOSITE


def table_position(mask: np.ndarray, quad, axis: str, coord: float) -> str:
    """``'outline'`` if past an end of the quad the edge line runs > ``BLACK_RUN`` px or to the border before fill."""
    height, width = mask.shape
    points = np.asarray(quad, float)
    ends = []
    for which in (0, 1):
        if axis == 'x':
            x = int(np.clip(np.floor(coord), 0, width - 1))
            along = points[:, 1].min() if which == 0 else points[:, 1].max()
            position, step, limit = ((int(np.floor(along)) - 1, -1, height) if which == 0
                                     else (int(np.floor(along)) + 1, 1, height))
            probe = [(x - 2, True), (x + 2, True)]
        else:
            y = int(np.clip(np.floor(coord), 0, height - 1))
            along = points[:, 0].min() if which == 0 else points[:, 0].max()
            position, step, limit = ((int(np.floor(along)) - 1, -1, width) if which == 0
                                     else (int(np.floor(along)) + 1, 1, width))
            probe = [(y - 2, False), (y + 2, False)]
        run, c, kind = 0, position, 'NONE'
        while 0 <= c < limit:
            if axis == 'x':
                inside = all(mask[c, other] for other, _ in probe if 0 <= other < width)
            else:
                inside = all(mask[other, c] for other, _ in probe if 0 <= other < height)
            if inside:
                break
            run += 1
            c += step
            if run > BLACK_RUN:
                break
        if not (0 <= c < limit) or run > BLACK_RUN:
            kind = 'OUTER'
        elif run >= 1:
            kind = 'INNER'
        ends.append(kind)
    return 'outline' if 'OUTER' in ends else 'inner'


def _dense(ids) -> np.ndarray:
    ordered = sorted(set(ids))
    index = {g: i for i, g in enumerate(ordered)}
    return np.array([index[g] for g in ids], int)


def _covariates(rows: dict[str, np.ndarray]) -> np.ndarray:
    is_x = (rows['axis'] == 0).astype(float)
    along = (rows['along'] - rows['t_along']) / SLOPE_SCALE
    across = (rows['across'] - rows['t_across']) / SLOPE_SCALE
    return np.column_stack([along * is_x, along * (1 - is_x), across * is_x, across * (1 - is_x)])


def _bias_keys(rows: dict[str, np.ndarray]) -> list:
    return list(zip(rows['side'], rows['opp']))


def _dummies(keys_of_rows: list, keys: list) -> np.ndarray:
    return np.array([[1.0 if k == key else 0.0 for key in keys] for k in keys_of_rows]).reshape(
        len(keys_of_rows), len(keys))


def _fit_bias(rows: dict[str, np.ndarray], fixed: bool) -> dict[str, Any]:
    kk = _bias_keys(rows)
    keys = sorted(set(kk), key=str)
    x = _dummies(kk, keys)
    if fixed:
        x = np.hstack([x, _covariates(rows)])
    beta = np.linalg.lstsq(x, rows['o'], rcond=None)[0]
    side_mean = {s: float(np.mean(rows['o'][np.array([t == s for t in rows['side']])])) for s in set(rows['side'])}
    return dict(keys=keys, beta=beta, fixed=fixed, side_mean=side_mean)


def bias_of(rows: dict[str, np.ndarray], b: dict[str, Any]) -> np.ndarray:
    """Fixed part (px) per row; a (side, opp) pair unseen in the fit takes the side mean of ``o`` as intercept."""
    kk = _bias_keys(rows)
    dummies = _dummies(kk, b['keys'])
    cov = _covariates(rows) if b['fixed'] else np.zeros((len(kk), 0))
    out = np.hstack([dummies, cov]) @ b['beta']
    missing = dummies.sum(1) == 0
    if missing.any():
        slope = cov @ b['beta'][len(b['keys']):] if b['fixed'] else np.zeros(len(kk))
        out[missing] = np.array([b['side_mean'].get(s, 0.0)
                                 for s in np.asarray(rows['side'], object)[missing]]) + slope[missing]
    return out


def variance_components(z: np.ndarray, gid: np.ndarray) -> tuple[float, float]:
    """One-way method-of-moments (between, within) variances of ``z``; ``gid`` holds dense group codes 0..k-1."""
    n_total = len(z)
    counts = np.bincount(gid).astype(float)
    k = len(counts)
    means = np.bincount(gid, weights=z) / counts
    msw = float(((z - means[gid]) ** 2).sum()) / max(n_total - k, 1)
    msb = float((counts * (means - z.mean()) ** 2).sum()) / max(k - 1, 1)
    n0 = (n_total - (counts ** 2).sum() / n_total) / max(k - 1, 1)
    return (max((msb - msw) / n0, 0.0) if n0 > 0 else 0.0), msw


def _design(rows: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([np.ones(len(rows['o'])), (rows['along'] - rows['t_along']) / SLOPE_SCALE])


def mom_trend(rows: dict[str, np.ndarray], z: np.ndarray, gid: np.ndarray, iterations: int = 6) -> dict[str, Any]:
    """Method-of-moments variances of the random intercept and slope (``tau2``) and of the residual (``s2``)."""
    x = _design(rows)
    p = x.shape[1]
    sse, dof, fits = 0.0, 0, []
    for g in np.unique(gid):
        ix = np.where(gid == g)[0]
        xg, zg = x[ix], z[ix]
        if len(ix) >= p + 1 and np.linalg.matrix_rank(xg) == p:
            beta = np.linalg.lstsq(xg, zg, rcond=None)[0]
            sse += float(((zg - xg @ beta) ** 2).sum())
            dof += len(ix) - p
            fits.append((ix, beta, np.linalg.inv(xg.T @ xg)))
    s2 = sse / dof if dof else float(np.var(z))
    tau2 = np.zeros(p)
    for j in range(1, p):
        t = max(np.mean([b[j] ** 2 - s2 * c[j, j] for _, b, c in fits]), 1e-4) if fits else 0.0
        for _ in range(iterations):
            w = np.array([1.0 / (t + s2 * c[j, j]) ** 2 for _, b, c in fits])
            t = max(float(np.sum(w * np.array([b[j] ** 2 - s2 * c[j, j] for _, b, c in fits])) / w.sum()), 0.0)
        tau2[j] = t
    ybar, count, extra = [], [], []
    for g in np.unique(gid):
        ix = np.where(gid == g)[0]
        ubar = x[ix].mean(0)
        ybar.append(z[ix].mean())
        count.append(len(ix))
        extra.append(float(np.sum(tau2[1:] * ubar[1:] ** 2)))
    ybar, count, extra = np.array(ybar), np.array(count, float), np.array(extra)
    t0 = max(float(np.mean(ybar ** 2 - extra - s2 / count)), 1e-3)
    for _ in range(iterations):
        w = 1.0 / (t0 + extra + s2 / count) ** 2
        t0 = max(float(np.sum(w * (ybar ** 2 - extra - s2 / count)) / w.sum()), 0.0)
    tau2[0] = t0
    within = [float(np.sum(np.var(x[ix][:, 1:], axis=0) * tau2[1:])) for ix, _, _ in fits]
    tilt_share = float(np.mean(within) / (np.mean(within) + s2)) if within else 0.0
    return dict(tau2=tau2, s2=s2, ngroups3=len(fits), tilt_share=tilt_share)


def fit_model(rows: dict[str, np.ndarray], trend: bool) -> dict[str, Any]:
    """Fit the mixed model on the source rows; ``trend`` adds the position effects and the random slope (``mom``)."""
    gid = _dense(list(zip(rows['key'], rows['comp'], rows['axis'])))
    b = _fit_bias(rows, fixed=trend)
    z = rows['o'] - bias_of(rows, b)
    vb, vw = variance_components(z, gid)
    sizes = np.bincount(gid)
    keep = sizes[gid] >= 2
    if keep.any():
        vb2, vw2 = variance_components(z[keep], _dense(list(gid[keep])))
        icc = vb2 / (vb2 + vw2) if vb2 + vw2 > 0 else 0.0
        ngroups2 = int((sizes >= 2).sum())
    else:
        icc, ngroups2 = 0.0, 0
    params = dict(b=b, z=z, gid=gid, k=vw / vb if vb > 0 else np.inf, icc=float(icc), ngroups2=ngroups2, trend=trend)
    if trend:
        params['mom'] = mom_trend(rows, z, gid)
    return params


def blup(xs: np.ndarray, zs: np.ndarray, xt: np.ndarray, tau2: np.ndarray, s2: float) -> float:
    """BLUP at ``xt`` of the random effects given residuals ``zs`` with design ``xs``; 0 without sources."""
    if len(zs) == 0:
        return 0.0
    keep = tau2 > 1e-9
    if not keep.any():
        return 0.0
    xk = xs[:, keep]
    a = xk.T @ xk / s2 + np.diag(1.0 / tau2[keep])
    beta = np.linalg.solve(a, xk.T @ zs / s2)
    return float(xt[keep] @ beta)


def predict(rows: dict[str, np.ndarray], sources: dict[str, np.ndarray],
            params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: offset (px), count of same-group sources on other modules, nearest-source distance (px, inf if none)."""
    bias = bias_of(rows, params['b'])
    out = bias.copy()
    count = np.zeros(len(bias), int)
    nearest = np.full(len(bias), np.inf)
    source_bias = bias_of(sources, params['b'])
    z = sources['o'] - source_bias
    by_group: dict[tuple, list[int]] = {}
    for i, g in enumerate(zip(sources['key'], sources['comp'], sources['axis'])):
        by_group.setdefault(g, []).append(i)
    xs_all, xr_all = _design(sources), _design(rows)
    for i, g in enumerate(zip(rows['key'], rows['comp'], rows['axis'])):
        candidates = np.array([j for j in by_group.get(g, ()) if sources['box'][j] != rows['box'][i]], int)
        count[i] = len(candidates)
        if not len(candidates):
            continue
        d = np.hypot(sources['mx'][candidates] - rows['mx'][i], sources['my'][candidates] - rows['my'][i])
        nearest[i] = float(d.min())
        if params['trend']:
            out[i] += blup(xs_all[candidates], z[candidates], xr_all[i], params['mom']['tau2'], params['mom']['s2'])
        elif np.isfinite(params['k']):
            out[i] += z[candidates].mean() * len(candidates) / (len(candidates) + params['k'])
    return out, count, nearest


def residual_sd(rows: dict[str, np.ndarray], params: dict[str, Any]) -> dict[str, float]:
    """Per-side sd (px) of the leave-one-module-out source residuals net of ``CELL_VARIANCE``."""
    predicted, _, _ = predict(rows, rows, params)
    residual = rows['o'] - predicted
    sides = np.asarray(rows['side'], object)
    out = {}
    for side in SIDES:
        values = residual[sides == side]
        out[side] = (float(np.sqrt(max(np.var(values) - CELL_VARIANCE, SD_FLOOR_VARIANCE))) if len(values)
                     else float(np.sqrt(SD_FLOOR_VARIANCE)))
    return out


def _rows(items: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    names = ('key', 'comp', 'axis', 'side', 'opp', 'box', 'o', 'p', 'along', 'across', 't_along', 't_across', 'mx',
             'my')
    out: dict[str, np.ndarray] = {}
    for name in names:
        values = [item[name] for item in items]
        dtype = (object if name in ('key', 'side') else bool if name == 'opp'
                 else int if name in ('comp', 'axis', 'box') else float)
        out[name] = np.array(values, dtype=dtype)
    return out


def _edge_coordinate(points: np.ndarray, sides: dict[str, tuple[int, int]], side: str) -> float:
    ia, ib = sides[side]
    axis = 0 if side in 'LR' else 1
    return float(0.5 * (points[ia, axis] + points[ib, axis]))


def _on_cell(points: np.ndarray, sides: dict[str, tuple[int, int]], side: str) -> bool:
    ia, ib = sides[side]
    axis = 0 if side in 'LR' else 1
    a, b = float(points[ia, axis]), float(points[ib, axis])
    return abs(a - b) < 1e-9 and abs(0.5 * (a + b) % 1.0 - mask_cells.CONV) < 1e-6


def _post_snap(module: dict[str, Any]) -> None:
    if 'q' in module:
        return
    q = module['points'].copy()
    for edge in module['edges']:
        ia, ib = module['sides'][edge['edge']]
        q[[ia, ib], 0 if edge['edge'] in 'LR' else 1] = edge['target']
    q = np.round(q, 3)
    sq = mask_cells.sides_idx(q)
    module['q'], module['Sq'] = (q, sq) if sq is not None else (module['points'], module['sides'])


def _narrow_cell(mask: np.ndarray, module: dict[str, Any], side: str):
    _post_snap(module)
    if 'ends' not in module:
        found = mask_vertex.recover(module['q'], mask) if mask_vertex.is_strictly_convex(module['q']) else None
        module['ends'] = {} if found is None else found[1]
    return mask_cells.read_cell_narrow(mask, module['q'], module['Sq'], side, module['ends'])[0]


def _edge_cells(mask: np.ndarray, mask_t: np.ndarray, module: dict[str, Any], m: int,
                applied: dict[tuple[int, str], dict[str, float]]) -> dict[str, tuple[str, int]]:
    if 'cells' in module:
        return module['cells']
    cells: dict[str, tuple[str, int]] = {}
    _post_snap(module)
    for side in SIDES:
        if (m, side) in applied:
            cells[side] = ('S', int(round(applied[(m, side)]['c'] - mask_cells.CONV)))
        elif module['vis'][side] >= mask_cells.VIS_HIDDEN:
            a, b = mask_cells.edge_points(module['q'], module['Sq'], side)
            if side in 'TB':
                n = mask_cells.read_cell(mask, a, b, side == 'T')
            else:
                n = mask_cells.read_cell(mask_t, a[::-1], b[::-1], side == 'L')
            if n is not None:
                cells[side] = ('V', int(n))
        elif side in 'TB':
            n = _narrow_cell(mask, module, side)
            if n is not None:
                cells[side] = ('N', int(n))
    module['cells'] = cells
    return cells


def _collect(view: Path, key: str, objects: list[dict[str, Any]], record: dict[str, Any],
             applied: dict[tuple[int, str], dict[str, float]], counts: Counter,
             joint_cells: list) -> tuple[list, list]:
    """Sources (snapped edges) and targets (hidden edges at their pre-snapping coordinate) of a frame's gated quads;
    appends their cells to ``joint_cells`` and tallies the candidates in ``counts``."""
    image = cv2.imread(str(view / key))
    height, width = image.shape[:2]
    mask = image.max(2) > mask_cells.THR_FC
    mask_t = np.ascontiguousarray(mask.T)
    _, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    pre = record['pre']
    edges_of: dict[int, list] = {}
    for edge in record['edges']:
        edges_of.setdefault(edge['m'], []).append(edge)
    modules: dict[int, dict[str, Any]] = {}
    for m, o in enumerate(objects):
        if o['label'] not in LABELS or len(o['points']) != 4 or m >= len(pre) or len(pre[m]['points']) != 4:
            continue
        points = np.asarray(pre[m]['points'], float)
        sides = mask_cells.sides_idx(points)
        if sides is None or not mask_cells.gate_module(mask, mask_t, points, sides)[0]:
            continue
        cx, cy = points.mean(0)
        ci = int(np.clip(round(cy - 0.5), 0, height - 1))
        cj = int(np.clip(round(cx - 0.5), 0, width - 1))
        modules[m] = dict(cx=float(cx), cy=float(cy), comp=int(components[ci, cj]), sides=sides, points=points,
                          edges=edges_of.get(m, []),
                          vis={s: mask_cells.edge_visible_share(mask, mask_t, points, sides, s) for s in SIDES},
                          coord={s: _edge_coordinate(points, sides, s) for s in SIDES})
    centroid: dict[int, list[float]] = {}
    for module in modules.values():
        centroid.setdefault(module['comp'], []).append((module['cx'], module['cy']))
    centroid = {c: np.mean(v, axis=0) for c, v in centroid.items()}

    def common(m, side, p):
        module = modules[m]
        tx, ty = centroid[module['comp']]
        axis = 0 if side in 'LR' else 1
        along, across = (module['cy'], p) if axis == 0 else (module['cx'], p)
        opposite_visible = (m, OPPOSITE[side]) not in applied and module['vis'][OPPOSITE[side]] >= mask_cells.VIS_HIDDEN
        return dict(key=key, comp=module['comp'], axis=axis, side=side, opp=bool(opposite_visible), box=m, p=p,
                    along=along, across=across,
                    t_along=ty if axis == 0 else tx, t_across=tx if axis == 0 else ty,
                    mx=p if axis == 0 else module['cx'], my=module['cy'] if axis == 0 else p)

    sources, targets = [], []
    for (m, side), v in sorted(applied.items()):
        if m in modules:
            sources.append(dict(common(m, side, v['p']), o=v['o']))
    for m in sorted(modules):
        module = modules[m]
        current = np.asarray(objects[m]['points'], float)
        current_sides = mask_cells.sides_idx(current)
        for side in SIDES:
            if ((m, side) in applied or (m, OPPOSITE[side]) in applied or (m, side) in record['own']
                    or module['vis'][side] >= HIDDEN_MAX_VIS):
                continue
            counts['candidates'] += 1
            if current_sides is None:
                counts['moved_before'] += 1
                continue
            if _on_cell(current, current_sides, side):
                counts['on_cell'] += 1
                continue
            if abs(_edge_coordinate(current, current_sides, side) - module['coord'][side]) >= UNCHANGED_TOL:
                counts['moved_before'] += 1
                continue
            position = table_position(mask, current, 'x' if side in 'LR' else 'y',
                                      _edge_coordinate(current, current_sides, side))
            counts[position] += 1
            if side in 'TB' and _narrow_cell(mask, module, side) is not None:
                counts['narrow_visible'] += 1
                continue
            target = dict(common(m, side, module['coord'][side]), o=0.0, position=position)
            if side in 'TB':
                cells = _edge_cells(mask, mask_t, module, m, applied)
                opposite = cells.get(OPPOSITE[side])
                target.update(cx=module['cx'], cy=module['cy'], own_cell=side in cells,
                              opp_cls=None if opposite is None else opposite[0],
                              opp_n=None if opposite is None else opposite[1])
            targets.append(target)
    for m in sorted(modules):
        module = modules[m]
        joint_cells.append(dict(key=key, m=m, comp=module['comp'], cx=module['cx'], cy=module['cy'], vis=module['vis'],
                                cells=_edge_cells(mask, mask_t, module, m, applied)))
    return sources, targets


def neighbour_state(objects: list[dict[str, Any]], m: int, current: np.ndarray, sides: dict[str, tuple[int, int]],
                    side: str, delta: float = 0.0) -> str:
    """Labels in the ``NEIGHBOUR_REACH`` px strip outside the edge moved by ``delta`` px; ``'uncertain'`` if invalid."""
    ia, ib = sides[side]
    shift = np.array([delta, 0.0]) if side in 'LR' else np.array([0.0, delta])
    a, b = current[ia] + shift, current[ib] + shift
    reach = (np.array([mask_cells.OUTWARD[side], 0.0]) if side in 'LR'
             else np.array([0.0, mask_cells.OUTWARD[side]])) * NEIGHBOUR_REACH
    strip = Polygon([a, b, b + reach, a + reach])
    if not strip.is_valid or strip.area <= 1e-9:
        return 'uncertain'
    x0, y0, x1, y1 = strip.bounds
    parts: dict[bool, list] = {True: [], False: []}
    for j, o in enumerate(objects):
        if j == m or len(o['points']) < 3:
            continue
        pts = np.asarray(o['points'], float)
        if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
            continue
        polygon = Polygon(pts)
        if not polygon.is_valid:
            return 'uncertain'
        piece = strip.intersection(polygon)
        if piece.area > 0:
            parts[o['label'] == 'hotspot'].append(piece)
    share = {k: (unary_union(v).area / strip.area if v else 0.0) for k, v in parts.items()}
    hot, other = share[True] >= NEIGHBOUR_TOL, share[False] >= NEIGHBOUR_TOL
    return 'mixed' if hot and other else 'hotspot' if hot else 'other' if other else 'none'


def _parts(rows_t: dict[str, np.ndarray], sources: dict[str, np.ndarray],
           params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per row: (fixed part, random-part BLUP, its posterior variance, source count, nearest-source distance px)."""
    tau2, s2 = params['mom']['tau2'], params['mom']['s2']
    keep = tau2 > 1e-9
    f = bias_of(rows_t, params['b'])
    z = sources['o'] - bias_of(sources, params['b'])
    xs_all, xt_all = _design(sources), _design(rows_t)
    by_group: dict[tuple, list[int]] = {}
    for i, g in enumerate(zip(sources['key'], sources['comp'], sources['axis'])):
        by_group.setdefault(g, []).append(i)
    n = len(f)
    gh, vg, count, near = np.zeros(n), np.zeros(n), np.zeros(n, int), np.full(n, np.inf)
    for i, g in enumerate(zip(rows_t['key'], rows_t['comp'], rows_t['axis'])):
        c = np.array([j for j in by_group.get(g, ()) if sources['box'][j] != rows_t['box'][i]], int)
        xt = xt_all[i][keep]
        if len(c) and keep.any():
            xk = xs_all[c][:, keep]
            a = xk.T @ xk / s2 + np.diag(1.0 / tau2[keep])
            gh[i] = float(xt @ np.linalg.solve(a, xk.T @ z[c] / s2))
            vg[i] = float(xt @ np.linalg.solve(a, xt))
        else:
            vg[i] = float((xt ** 2) @ tau2[keep])
        if len(c):
            count[i] = len(c)
            near[i] = float(np.hypot(sources['mx'][c] - rows_t['mx'][i], sources['my'][c] - rows_t['my'][i]).min())
    return f, gh, vg, count, near


def jv_combine(m1, m2, v1, v2, kappa):
    """Minimum-variance blend ``m1 + lam (m2 - m1)`` with error covariance ``kappa``: (estimate, lam, variance)."""
    m1, m2, v1, v2 = (np.asarray(x, float) for x in (m1, m2, v1, v2))
    den = v1 + v2 - 2 * kappa
    lam = np.clip(np.where(den > 1e-12, (v1 - kappa) / np.where(den > 1e-12, den, 1.0), 0.5), 0.0, 1.0)
    return m1 + lam * (m2 - m1), lam, v1 - lam * (v1 - kappa) * 2 + lam ** 2 * den


class SizeModel:
    """Module size (px, opposite-edge cell difference) by frame and axis: centre OLS plus a shrunken table effect."""

    def __init__(self, rows: list[dict[str, Any]]):
        by: dict[tuple, list] = {}
        for r in rows:
            by.setdefault((r['key'], r['axis']), []).append(r)
        self.by = {k: {name: np.array([r[name] for r in v], float if name in ('cx', 'cy', 'W') else int)
                       for name in ('comp', 'm', 'cx', 'cy', 'W')} for k, v in sorted(by.items())}

    @staticmethod
    def _x(g: dict[str, np.ndarray], p: int) -> np.ndarray:
        return np.column_stack([np.ones(len(g['W'])), g['cx'] / SLOPE_SCALE, g['cy'] / SLOPE_SCALE])[:, :p]

    def _fit(self, g: dict[str, np.ndarray]):
        p = 3 if len(g['W']) >= SIZE_TREND_MIN else 1
        return np.linalg.lstsq(self._x(g, p), g['W'], rcond=None)[0], p

    def components(self) -> tuple[float, float, int, int]:
        """Method-of-moments (table-effect variance, within-table variance, rows, (frame, table, axis) groups)."""
        res, ids = [], []
        for (key, axis), g in self.by.items():
            n = len(g['W'])
            if n < 2:
                continue
            beta, p = self._fit(g)
            res.append((g['W'] - self._x(g, p) @ beta) * np.sqrt(n / max(n - p, 1)))
            ids += [(key, int(c), axis) for c in g['comp']]
        if not res:
            return 0.0, 0.0, 0, 0
        gid = _dense(ids)
        vb, vw = variance_components(np.concatenate(res), gid)
        return vb, vw - SIZE_VARIANCE_OF_CELL_DIFFERENCE, len(gid), int(gid.max() + 1)

    def prior(self, key: str, axis: str, comp: int, cx: float, cy: float, exclude: int | None, tau_v2: float,
              s_w2: float) -> tuple[float, float]:
        """(size px at ``cx``, ``cy`` with table ``comp``'s shrunken effect, the effect's posterior variance) or NaN."""
        g = self.by.get((key, axis))
        if g is None:
            return float('nan'), float('nan')
        if exclude is not None:
            keep = g['m'] != exclude
            g = {name: v[keep] for name, v in g.items()}
        if len(g['W']) < 2:
            return float('nan'), float('nan')
        beta, p = self._fit(g)
        fit = float(np.array([1.0, cx / SLOPE_SCALE, cy / SLOPE_SCALE])[:p] @ beta)
        residual = g['W'] - self._x(g, p) @ beta
        table = g['comp'] == comp
        nk = int(table.sum())
        swq = s_w2 + SIZE_VARIANCE_OF_CELL_DIFFERENCE
        if nk and tau_v2 > 0:
            return (fit + nk * tau_v2 / (nk * tau_v2 + swq) * float(residual[table].mean()),
                    tau_v2 * swq / (nk * tau_v2 + swq))
        return fit, tau_v2


def joint_components(rows: dict[str, np.ndarray], params: dict[str, Any],
                     cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Joint-route components: size model, shared / own variance ``s_d2`` / ``s_e2`` of opposite-edge lattice residuals,
    size-route bias ``beta`` per (side, opposite class), error covariance ``kappa`` of the lattice and size routes."""
    size_rows = []
    info = {}
    for c in cells:
        info[(c['key'], c['m'])] = c
        for axis, lo, hi in (('x', 'L', 'R'), ('y', 'T', 'B')):
            if lo in c['cells'] and hi in c['cells']:
                size_rows.append(dict(key=c['key'], axis=axis, comp=c['comp'], m=c['m'], cx=c['cx'], cy=c['cy'],
                                      W=float(c['cells'][hi][1] - c['cells'][lo][1])))
    size = SizeModel(size_rows)
    tau_v2, s_w2, n_cellcell, n_tables = size.components()
    f, gh, vg, _count, _near = _parts(rows, rows, params)
    r = rows['o'] - f - gh
    index = {(k, int(b), s): i for i, (k, b, s) in enumerate(zip(rows['key'], rows['box'], rows['side']))}
    a, b, vv = [], [], []
    for (k, m, s), i in index.items():
        if s in 'TL' and (k, m, OPPOSITE[s]) in index:
            j = index[(k, m, OPPOSITE[s])]
            a.append(r[i]), b.append(r[j]), vv.append(0.5 * (vg[i] + vg[j]))
    s_d2 = s_e2 = 0.0
    if a:
        a, b, vv = np.array(a), np.array(b), np.array(vv)
        mean = np.mean(np.r_[a, b])
        a0, b0 = a - mean, b - mean
        s_d2 = max(float(np.mean(a0 * b0)) - float(vv.mean()), 0.0)
        s_e2 = max(float(np.mean(np.r_[a0, b0] ** 2)) - CELL_VARIANCE - float(vv.mean()) - s_d2, 0.0)
    items = []
    for (k, m, s), i in index.items():
        c = info.get((k, m))
        if c is None or c['vis'][s] >= HIDDEN_MAX_VIS or s not in c['cells'] or c['cells'][s][0] != 'S':
            continue
        opposite = c['cells'].get(OPPOSITE[s])
        if opposite is None or (opposite[0] == 'S' and (k, m, OPPOSITE[s]) not in index):
            continue
        axis = 'x' if s in 'LR' else 'y'
        what, _vw = size.prior(k, axis, c['comp'], c['cx'], c['cy'], m, tau_v2, s_w2)
        if not np.isfinite(what):
            continue
        sign = 1.0 if s in 'RB' else -1.0
        items.append((s, opposite[0],
                      float(rows['p'][i] + rows['o'][i]) - (opposite[1] + mask_cells.CONV + sign * what), float(r[i])))
    beta: dict[tuple[str, str], float] = {}
    kappa = 0.0
    if items:
        side = np.array([x[0] for x in items], object)
        klass = np.array([x[1] for x in items], object)
        e2raw = np.array([x[2] for x in items])
        ritem = np.array([x[3] for x in items])
        for s in SIDES:
            of_side = side == s
            for cls in ('V', 'N', 'S'):
                mask = of_side & (klass == cls)
                beta[(s, cls)] = (float(e2raw[mask].mean()) if mask.sum() >= JOINT_MIN_ITEMS
                                  else (float(e2raw[of_side].mean()) if of_side.any() else 0.0))
        e2 = e2raw - np.array([beta[(s, c)] for s, c in zip(side, klass)])
        # both residuals contain the rounding of the same snapped cell
        kappa = float(np.mean((ritem - ritem.mean()) * (e2 - e2.mean()))) - CELL_VARIANCE
    return dict(size=size, tau_v2=tau_v2, s_w2=s_w2, s_d2=s_d2, s_e2=s_e2, beta=beta, kappa=kappa, items=len(items),
                cellcell=n_cellcell, tables=n_tables, ss_pairs=len(a))


def joint_targets(targets: list[dict[str, Any]], rows: dict[str, np.ndarray], params: dict[str, Any],
                  comp: dict[str, Any]) -> dict[int, dict[str, float]]:
    """Lattice and size routes blended by ``jv_combine`` per selected top / bottom target, keyed by target index."""
    chosen = [i for i, t in enumerate(targets)
              if t['side'] in 'TB' and not t.get('own_cell', False) and t.get('opp_cls') in ('V', 'N')]
    if not chosen:
        return {}
    trows = _rows([targets[i] for i in chosen])
    f, gh, vg, count, near = _parts(trows, rows, params)
    far = (count < 1) | (near > MAX_SOURCE_DISTANCE)
    tau2 = params['mom']['tau2']
    xt = _design(trows)
    gh = np.where(far, 0.0, gh)
    vg = np.where(far, (xt ** 2) @ tau2, vg)
    out: dict[int, dict[str, float]] = {}
    v1_base = comp['s_d2'] + comp['s_e2']
    for k, i in enumerate(chosen):
        t = targets[i]
        what, vw = comp['size'].prior(t['key'], 'y', t['comp'], t['cx'], t['cy'], None, comp['tau_v2'], comp['s_w2'])
        if not np.isfinite(what):
            continue
        sign = 1.0 if t['side'] == 'B' else -1.0
        m1 = t['p'] + f[k] + gh[k]
        m2 = t['opp_n'] + mask_cells.CONV + sign * what + comp['beta'].get((t['side'], t['opp_cls']), 0.0)
        v1, v2 = vg[k] + v1_base, CELL_VARIANCE + comp['s_w2'] + vw
        j, lam, vj = jv_combine(m1, m2, v1, v2, comp['kappa'])
        out[i] = dict(J=float(j), p=float(t['p']), lam=float(lam), VJ=float(vj), M1=float(m1), M2=float(m2),
                      far=bool(far[k]))
    return out


def _read_cell_gap_lr(mask: np.ndarray, q: np.ndarray, sides: dict[str, tuple[int, int]],
                      side: str) -> tuple[int | None, int | None]:
    """(cell, gap width px) of an L / R edge whose fill ends at one column before a 1-2 px gap; else (None, None)."""
    height, width = mask.shape
    a, b = mask_cells.edge_points(q, sides, side)
    y0, y1 = min(a[1], b[1]), max(a[1], b[1])
    if y1 - y0 < 10:
        return None, None
    ys = np.arange(int(np.ceil(y0 + mask_cells.FLAT_TRIM * (y1 - y0))),
                   int(np.floor(y1 - mask_cells.FLAT_TRIM * (y1 - y0))) + 1)
    ys = ys[(ys >= 0) & (ys < height)]
    if len(ys) < 4:
        return None, None
    x = 0.5 * (a[0] + b[0])
    fx = int(np.floor(x))
    sg = 1 if side == 'R' else -1
    owns, gaps = [], []
    for y in ys:
        c, own, fb = fx - 3 * sg, None, None
        for step in range(8):
            cc = c + sg * step
            if cc < 0 or cc >= width:
                break
            if not mask[y, cc]:
                fb = cc
                break
            own = cc
        if fb is None or own is None:
            owns.append(None)
            gaps.append(None)
            continue
        g, cc = 0, fb
        while 0 <= cc < width and not mask[y, cc] and g < 4:
            g += 1
            cc += sg
        owns.append(own)
        gaps.append(g if (0 <= cc < width and mask[y, cc]) else 99)
    vals = [o for o in owns if o is not None]
    if not vals:
        return None, None
    mode = max(set(vals), key=vals.count)
    share = sum(1 for o, g in zip(owns, gaps) if o == mode and g is not None and 1 <= g <= 2) / len(ys)
    if share < BRIDGE_FLAT:
        return None, None
    widths = [g for o, g in zip(owns, gaps) if o == mode]
    return int(mode), int(max(set(widths), key=widths.count))


def frame_census(view: Path, key: str, objects: list[dict[str, Any]], record: dict[str, Any]) -> dict[str, Any]:
    """Edge classes and cells per module of one pseudo-colour frame, and right / left neighbour maps. Left / right
    classes: ``S`` snapped, ``V`` visible with a cell, ``Vu`` visible without one, ``G`` not visible with a cell read at
    a 1-2 px gap, ``H`` hidden, ``P`` partly visible; top / bottom cells (``S``, ``V``, ``N`` narrow gap) in ``tb``."""
    image = cv2.imread(str(view / key))
    height, width = image.shape[:2]
    mask = image.max(2) > mask_cells.THR_FC
    mask_t = np.ascontiguousarray(mask.T)
    _, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    applied = {(e['m'], e['edge']): e for e in record['edges']}
    edges_of: dict[int, list] = {}
    for edge in record['edges']:
        edges_of.setdefault(edge['m'], []).append(edge)
    pre = record['pre']
    mods: dict[int, dict[str, Any]] = {}
    for m, o in enumerate(objects):
        if o['label'] not in LABELS or len(o['points']) != 4 or m >= len(pre) or len(pre[m]['points']) != 4:
            continue
        points = np.asarray(pre[m]['points'], float)
        sides = mask_cells.sides_idx(points)
        if sides is None or mask_cells.sides_idx(np.asarray(o['points'], float)) is None:
            continue
        cx, cy = points.mean(0)
        ci = int(np.clip(round(cy - 0.5), 0, height - 1))
        cj = int(np.clip(round(cx - 0.5), 0, width - 1))
        module = dict(points=points, sides=sides, edges=edges_of.get(m, []))
        _post_snap(module)
        vis = {s: mask_cells.edge_visible_share(mask, mask_t, points, sides, s) for s in SIDES}
        cls: dict[str, str] = {}
        cell: dict[str, int | None] = {}
        gwid: dict[str, int | None] = {}
        for side in 'LR':
            n = None
            if (m, side) in applied:
                c, n = 'S', int(applied[(m, side)]['n'])
            elif vis[side] >= mask_cells.VIS_HIDDEN:
                a, b = mask_cells.edge_points(module['q'], module['Sq'], side)
                n = mask_cells.read_cell(mask_t, a[::-1], b[::-1], side == 'L')
                c = 'V' if n is not None else 'Vu'
                n = None if n is None else int(n)
            else:
                n, gwid[side] = _read_cell_gap_lr(mask, module['q'], module['Sq'], side)
                c = 'G' if n is not None else ('H' if vis[side] < HIDDEN_MAX_VIS else 'P')
            cls[side], cell[side] = c, n
        tb: dict[str, tuple[str, int]] = {}
        for side in 'TB':
            if (m, side) in applied:
                tb[side] = ('S', int(applied[(m, side)]['n']))
            elif vis[side] >= mask_cells.VIS_HIDDEN:
                a, b = mask_cells.edge_points(module['q'], module['Sq'], side)
                n = mask_cells.read_cell(mask, a, b, side == 'T')
                if n is not None:
                    tb[side] = ('V', int(n))
            else:
                n = _narrow_cell(mask, module, side)
                if n is not None:
                    tb[side] = ('N', int(n))
        mods[m] = dict(label=o['label'], tb=tb, gated=bool(mask_cells.gate_module(mask, mask_t, points, sides)[0]),
                       comp=int(components[ci, cj]), cx=float(cx), cy=float(cy), vis=vis, cls=cls, n=cell, gw=gwid,
                       pre={s: _edge_coordinate(points, sides, s) for s in SIDES})
    return dict(mods=mods, **_bridge_neighbours(mods))


def _bridge_neighbours(mods: dict[int, dict[str, Any]]) -> dict[str, dict[int, int]]:
    order = sorted(mods)
    right: dict[int, int] = {}
    left: dict[int, int] = {}
    if not order:
        return dict(right=right, left=left)
    lft, rgt, top, bot = (np.array([mods[m]['pre'][s] for m in order]) for s in 'LRTB')
    cand_r: dict[int, int] = {}
    for i in range(len(order)):
        d = np.abs(lft - rgt[i])
        d[i] = np.inf
        overlap = np.minimum(bot, bot[i]) - np.maximum(top, top[i])
        ok = (d <= BRIDGE_NB_TOL) & (overlap >= BRIDGE_NB_OVL * np.minimum(bot - top, bot[i] - top[i]))
        if ok.any():
            cand_r[i] = int(np.argmin(np.where(ok, d, np.inf)))
    cand_l: dict[int, int] = {}
    for i, j in cand_r.items():
        if j not in cand_l or abs(lft[j] - rgt[i]) < abs(lft[j] - rgt[cand_l[j]]):
            cand_l[j] = i
    for j, i in cand_l.items():
        if cand_r.get(i) == j:
            right[order[i]] = order[j]
            left[order[j]] = order[i]
    return dict(right=right, left=left)


def bridge_walk(frame: dict[str, Any], m: int, side: str,
                hide: frozenset = frozenset()) -> tuple[int, str | None, float, str | None, float]:
    """Walk from module ``m`` through ``side`` (L or R) across unrevealed seams to the first revealed cell; returns
    (k modules in the run, bound class, bound cell centre px, first partner class, bound gap width px)."""
    mods = frame['mods']
    nxt, back = (frame['right'], 'L') if side == 'R' else (frame['left'], 'R')
    s_e = 1 if side == 'R' else -1
    cls = lambda mm, s: 'H*' if (mm, s) in hide else mods[mm]['cls'][s]
    width = lambda mm, s: (mods[mm].get('gw') or {}).get(s)
    chain = [m]
    partner = None
    cur = m
    nan = float('nan')
    while True:
        nb = nxt.get(cur)
        if nb is None:
            return len(chain), None, nan, partner, nan
        pc = cls(nb, back)
        if cur == m:
            partner = pc
        if cur == m and pc in BRIDGE_REVEALED:
            return len(chain), 'self', nan, partner, nan
        if pc == 'V':
            return len(chain), None, nan, partner, nan
        if pc in BRIDGE_REVEALED:
            c = float(mods[nb]['n'][back]) + 0.5
            gw = 0.0
            if pc == 'G':
                w = width(nb, back)
                if w is None:
                    return len(chain), None, nan, partner, nan
                gw = float(w)
                c -= s_e * (gw + 1.0)  # G reads nb's own cell; cur's cell lies gw + 1 px back across the gap
            return len(chain), 'X' + pc, c, partner, gw
        own = cls(cur, side)
        if own in ('Vu', 'P') and pc in ('Vu', 'P'):
            return len(chain), None, nan, partner, nan
        chain.append(nb)
        cur = nb
        fc = cls(cur, side)
        if fc in BRIDGE_REVEALED:
            gw = 0.0
            if fc == 'G':
                w = width(cur, side)
                gw = nan if w is None else float(w)
            return len(chain), fc, float(mods[cur]['n'][side]) + 0.5, partner, gw
        if len(chain) > BRIDGE_MAX_RUN:
            return len(chain), None, nan, partner, nan


def _route(frame: dict[str, Any], m: int, side: str, c_o: float, hide: frozenset):
    k, far, c_far, partner, gwf = bridge_walk(frame, m, side, hide)
    if partner in BRIDGE_REVEALED or far is None or far == 'self' or not np.isfinite(c_far) or k < 2:
        return float('nan'), None, k, partner, far, gwf
    return c_o + (c_far - c_o) / k, ('B2' if k == 2 else 'B3'), k, partner, far, gwf


def _psi(comps_theta: dict[str, float], kind: str | None, gw: float) -> float:
    if kind == 'V':
        return comps_theta['psi_V']
    if kind in ('G', 'XG'):
        return comps_theta['psi_G'] - BRIDGE_R_GW.get(int(gw) if np.isfinite(gw) else 0, 0.0)
    if kind == 'S':
        return comps_theta['psi_S']
    if kind == 'XS':
        return comps_theta['psi_XS']
    return float('nan')


def _bridge_b(theta, k: int, opp: str, far: str, gwo: float, gwf: float, s_e: int) -> float:
    """Outward correction (px) from the raw bridge estimate over ``k`` modules to the hidden edge."""
    th = dict(zip(BRIDGE_THETA, theta))
    psi_o = _psi(th, 'G' if opp == 'G' else 'V', gwo)
    psi_f = _psi(th, far, gwf)
    return psi_o * (k - 1) / k - psi_f / k - BRIDGE_GBAR * (k - 1) / k - s_e * th['delta'] * (k - 1) / 2


def bridge_beta(cls: str, side: str, k: int, comps: dict[str, Any], opp: str, far: str, gwo: float = 0.0,
                gwf: float = 0.0) -> float:
    """Correction (px, image x) to add to the raw bridge estimate."""
    s_e = 1 if side == 'R' else -1
    beta0 = comps['beta0'].get(side, 0.0)
    beta0 = comps.get('beta0_T', {}).get((side, cls), beta0)
    return float(s_e * (beta0 + _bridge_b(comps['theta'], k, opp, far, gwo, gwf, s_e)))


def _gw_of(module: dict[str, Any], side: str) -> float:
    if module['cls'][side] != 'G':
        return 0.0
    w = (module.get('gw') or {}).get(side)
    return 0.0 if w is None else float(w)


def _bridge_pseudo_items(census: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Pseudo-targets for ``_bridge_theta``: both facing edges of each narrow-gap seam, hidden and re-estimated."""
    out: list[dict[str, Any]] = []
    for key in sorted(census):
        frame = census[key]
        mods = frame['mods']
        for a, b in frame['right'].items():
            ma, mb = mods[a], mods[b]
            # facing cells n_a, n_b from the G read; the other side's cell is gw + 1 px across (two G reads must agree)
            if ma['cls']['R'] == 'G':
                gw = ma['gw']['R']
                n_a = float(ma['n']['R'])
                if mb['cls']['L'] == 'G':
                    n_b = float(mb['n']['L'])
                    if n_b - n_a != gw + 1:
                        continue
                elif mb['cls']['L'] in ('Vu', 'H', 'P'):
                    n_b = n_a + gw + 1
                else:
                    continue
            elif mb['cls']['L'] == 'G':
                gw = mb['gw']['L']
                n_b = float(mb['n']['L'])
                n_a = n_b - gw - 1
            else:
                continue
            hide = frozenset({(a, 'R'), (b, 'L')})
            for side, m, n_e, o_side in (('R', a, n_a, 'L'), ('L', b, n_b, 'R')):
                mod = mods[m]
                if mod['cls'][o_side] not in ('V', 'G') or mod['n'][o_side] is None:
                    continue
                k, far, c_far, _partner, gwf = bridge_walk(frame, m, side, hide)
                if far is None or far == 'self' or not np.isfinite(c_far) or k < 2:
                    continue
                s_e = 1 if side == 'R' else -1
                c_o = float(mod['n'][o_side]) + 0.5
                raw = c_o + (c_far - c_o) / k
                out.append(dict(k=int(k), s_e=s_e, gw=int(gw), dc=float(n_b - n_a), opp=mod['cls'][o_side],
                                gwo=_gw_of(mod, o_side), far=far, gwf=float(gwf) if np.isfinite(gwf) else 0.0,
                                e=float(s_e * ((n_e + 0.5) - raw))))
    return out


def _bridge_theta(items: list[dict[str, Any]]) -> np.ndarray | None:
    if len(items) < BRIDGE_MIN_ITEMS:
        return None
    r = lambda gw: BRIDGE_R_GW.get(int(gw), 0.0)
    # e = A_side + _bridge_b + (BRIDGE_GBAR - g) / k + psi_e: the first seam's gap is g = dc + 2 psi_e, not BRIDGE_GBAR,
    # and e is measured to the edge's G cell centre, psi_e = psi_G - r_e outward of the edge; known terms move into y
    y, x = [], []
    for it in items:
        k, s_e = float(it['k']), it['s_e']
        r_e = r(it['gw'])
        r_o = r(it['gwo']) if it['opp'] == 'G' else 0.0
        f_g = it['far'] in ('G', 'XG')
        r_f = r(it['gwf']) if f_g else 0.0
        g_g = it['dc'] - 2 * r_e
        o_v, o_g = float(it['opp'] == 'V'), float(it['opp'] == 'G')
        w1, wf = (k - 1) / k, 1.0 / k
        y.append(it['e'] + g_g / k + r_e + r_o * w1 - r_f * wf + BRIDGE_GBAR * (k - 2) / k)
        x.append([float(s_e < 0), float(s_e > 0), o_v * w1 - float(it['far'] == 'V') * wf,
                  o_g * w1 - float(f_g) * wf + (k - 2) / k, -float(it['far'] == 'S') * wf,
                  -float(it['far'] == 'XS') * wf, -s_e * (k - 1) / 2])
    x_arr = np.array(x)
    if np.linalg.matrix_rank(x_arr) < len(BRIDGE_THETA):
        return None
    return np.linalg.lstsq(x_arr, np.array(y), rcond=None)[0]


def _bridge_items_rows(rows: dict[str, np.ndarray], census: dict[str, dict[str, Any]]):
    for i in range(len(rows['o'])):
        side = rows['side'][i]
        if side not in 'LR':
            continue
        frame = census.get(rows['key'][i])
        module = None if frame is None else frame['mods'].get(int(rows['box'][i]))
        if module is None or not module['gated'] or module['cls'][side] != 'S' or module['vis'][side] >= HIDDEN_MAX_VIS:
            continue
        opp = OPPOSITE[side]
        if module['cls'][opp] not in ('V', 'G') or module['n'][opp] is None:
            continue
        c_o = float(module['n'][opp]) + 0.5
        raw, klass, k, _partner, far, gwf = _route(frame, int(rows['box'][i]), side, c_o,
                                                   frozenset({(int(rows['box'][i]), side)}))
        if klass in BRIDGE_CLASSES:
            yield i, c_o, raw, klass, k, dict(opp=module['cls'][opp], far=far, gwo=_gw_of(module, opp), gwf=gwf)


def _bridge_cov(frame: dict[str, Any], m: int, side: str) -> tuple[float, float]:
    nb = frame['right' if side == 'R' else 'left'].get(m)
    if nb is None:
        return 0.0, 0.0
    a, b = frame['mods'][m].get('tb', {}), frame['mods'][nb].get('tb', {})
    ends = []
    if a.get('T', ('', 0))[0] in BRIDGE_REVEALED_TB and b.get('T', ('', 0))[0] in BRIDGE_REVEALED_TB:
        ends.append(float(b['T'][1] - a['T'][1]))
    if a.get('B', ('', 0))[0] in BRIDGE_REVEALED_TB and b.get('B', ('', 0))[0] in BRIDGE_REVEALED_TB:
        ends.append(float(a['B'][1] - b['B'][1]))
    if len(ends) == 1:
        return ends[0], 0.0
    if len(ends) == 2:
        return 0.0, ends[0] + ends[1]
    return 0.0, 0.0


def _bridge_slopes(comps: dict[str, Any], rows: dict[str, np.ndarray], census: dict[str, dict[str, Any]],
                   idx: np.ndarray, side: np.ndarray, y: np.ndarray) -> None:
    cov = np.array([_bridge_cov(census[rows['key'][i]], int(rows['box'][i]), rows['side'][i])
                    for i in idx]).reshape(-1, 2)
    comps['xbar_I'] = {s: (float(cov[side == s, 0].mean()), float(cov[side == s, 1].mean())) if (side == s).any()
                       else (0.0, 0.0) for s in 'LR'}
    design = np.column_stack([(side == 'L').astype(float), (side == 'R').astype(float), cov])
    gamma = (0.0, 0.0)
    if len(y) >= design.shape[1] and np.linalg.matrix_rank(design) == design.shape[1]:
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        gamma = (float(coef[2]), float(coef[3]))
    comps['gamma'] = gamma


def _bridge_deselect(comps: dict[str, Any], chosen_x: list[tuple[str, str, float, float]]) -> None:
    g1, g2 = comps.get('gamma', (0.0, 0.0))
    groups: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for side, klass, x1, x2 in chosen_x:
        groups.setdefault((side, klass), []).append((x1, x2))
    comps['xbar_T'], comps['beta0_T'], comps['targets_x'] = {}, {}, {}
    for (side, klass), v in sorted(groups.items()):
        xt = np.mean(np.array(v), axis=0)
        xi = comps['xbar_I'].get(side, (0.0, 0.0))
        comps['xbar_T'][(side, klass)] = (float(xt[0]), float(xt[1]))
        comps['targets_x'][(side, klass)] = len(v)
        comps['beta0_T'][(side, klass)] = float(comps['beta0'].get(side, 0.0) - g1 * (xi[0] - xt[0])
                                                - g2 * (xi[1] - xt[1]))


def bridge_components(rows: dict[str, np.ndarray], params: dict[str, Any],
                      census: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Bridge-route components: ``theta`` from narrow-gap pseudo-targets, the rest from the hidden snapped sources."""
    f, gh, vg, _count, _near = _parts(rows, rows, params)
    chosen = list(_bridge_items_rows(rows, census))
    n_items = len(chosen)
    comps: dict[str, Any] = dict(items=n_items, counts={c: 0 for c in BRIDGE_CLASSES}, beta={}, s1=0.0, mom={})
    pseudo = _bridge_pseudo_items(census)
    theta = _bridge_theta(pseudo)
    comps.update(pseudo_items=len(pseudo), theta=None if theta is None else [float(v) for v in theta], beta0={})
    if theta is None:
        return comps
    comps.update(gamma=(0.0, 0.0), xbar_I={s: (0.0, 0.0) for s in 'LR'})
    if not n_items:
        return comps
    idx = np.array([c[0] for c in chosen], int)
    raw = np.array([c[2] for c in chosen])
    klass = np.array([c[3] for c in chosen], object)
    side = np.asarray(rows['side'], object)[idx]
    c_e = rows['p'][idx] + rows['o'][idx]
    m1 = rows['p'][idx] + f[idx] + gh[idx]
    r = c_e - m1
    comps['counts'] = {c: int((klass == c).sum()) for c in BRIDGE_CLASSES}

    def w(x):
        return np.clip(x, -BRIDGE_WINS, BRIDGE_WINS)
    info = [c[5] for c in chosen]
    kk = np.array([c[4] for c in chosen], int)
    b = np.array([_bridge_b(comps['theta'], int(k), d['opp'], d['far'], d['gwo'], d['gwf'], 1 if s == 'R' else -1)
                  for k, d, s in zip(kk, info, side)])
    s_e = np.where(side == 'R', 1.0, -1.0)
    for s in 'LR':
        g = side == s
        comps['beta0'][s] = float(w(s_e[g] * (c_e[g] - raw[g]) - b[g]).mean()) if g.any() else 0.0
    m2 = raw + np.array([bridge_beta(c, s, int(k), comps, d['opp'], d['far'], d['gwo'], d['gwf'])
                         for c, s, k, d in zip(klass, side, kk, info)])
    _bridge_slopes(comps, rows, census, idx, side, w(s_e * (c_e - raw) - b))
    e2 = c_e - m2
    comps['s1'] = float(np.mean(w(r) ** 2 - vg[idx]))
    for c in BRIDGE_CLASSES:
        g = klass == c
        if g.sum() < BRIDGE_MIN_ITEMS:
            g = np.ones(len(klass), bool)
        rr, ee = w(r[g] - r[g].mean()), w(e2[g] - e2[g].mean())
        comps['mom'][c] = dict(V2=float(np.mean(ee ** 2)), kap=float(np.mean(rr * ee)), n=int(g.sum()))
    return comps


def bridge_targets(targets: list[dict[str, Any]], rows: dict[str, np.ndarray], params: dict[str, Any],
                   comps: dict[str, Any], census: dict[str, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Lattice and bridge routes blended at minimum variance per selected left / right target, keyed by target index;
    sets ``beta0_T``, ``xbar_T`` and ``targets_x`` in ``comps``."""
    chosen, info = [], []
    for i, t in enumerate(targets):
        if t['side'] not in 'LR':
            continue
        frame = census.get(t['key'])
        module = None if frame is None else frame['mods'].get(int(t['box']))
        if module is None or module['cls'][t['side']] != 'H':
            continue
        opp = OPPOSITE[t['side']]
        if module['cls'][opp] not in ('V', 'G') or module['n'][opp] is None:
            continue
        c_o = float(module['n'][opp]) + 0.5
        raw, klass, k, _partner, far_class, gwf = _route(frame, int(t['box']), t['side'], c_o, frozenset())
        if klass is None or k != 2:
            continue
        chosen.append(i)
        info.append((raw, klass, k, module['cls'][opp], far_class, _gw_of(module, opp), gwf))
    if not chosen or not comps['mom']:
        return {}
    _bridge_deselect(comps, [(targets[i]['side'], info[n][1],
                              *_bridge_cov(census[targets[i]['key']], int(targets[i]['box']), targets[i]['side']))
                             for n, i in enumerate(chosen)])
    trows = _rows([targets[i] for i in chosen])
    f, gh, vg, count, near = _parts(trows, rows, params)
    far = (count < 1) | (near > MAX_SOURCE_DISTANCE)
    xt = _design(trows)
    gh = np.where(far, 0.0, gh)
    vg = np.where(far, (xt ** 2) @ params['mom']['tau2'], vg)
    out: dict[int, dict[str, Any]] = {}
    for n, i in enumerate(chosen):
        raw, klass, k, opp_class, far_class, gwo, gwf = info[n]
        t = targets[i]
        m1 = t['p'] + f[n] + gh[n]
        m2 = raw + bridge_beta(klass, t['side'], k, comps, opp_class, far_class, gwo, gwf)
        v1c = vg[n] + comps['s1']
        v2, kap = comps['mom'][klass]['V2'], comps['mom'][klass]['kap']
        den = v1c + v2 - 2 * kap
        # unlike jv_combine, den < -1e-12 keeps the clipped ratio instead of lam = 0.5
        lam = float(np.clip((v1c - kap) / den, 0.0, 1.0)) if abs(den) > 1e-12 else 0.5
        out[i] = dict(J=float(m1 + lam * (m2 - m1)), p=float(t['p']), lam=lam,
                      VJ=float(v1c - lam * (v1c - kap) + CELL_VARIANCE), M1=float(m1), M2=float(m2), cls=klass,
                      k=int(k), far=bool(far[n]))
    return out


def _bridge_plan(view: Path, built: dict[str, list[dict[str, Any]]], records: dict[str, dict[str, Any]],
                 targets_list: list[dict[str, Any]], rows: dict[str, np.ndarray],
                 params: dict[str, Any], lattice: dict[int, float], sd: dict[str, float],
                 report: dict[str, Any]) -> dict[int, tuple[float, str]]:
    """Bridge plan {target index: (move px, ``'b'`` or ``'bh'``)}; fills ``report['bridge_lr']``."""
    census: dict[str, dict[str, Any]] = {}
    for key in sorted(records):
        if key not in built or not built[key] or '/IR/' not in key or not is_pseudo_colour(view / key):
            continue
        census[key] = frame_census(view, key, built[key], records[key])
    comps = bridge_components(rows, params, census)
    br = report['bridge_lr']
    br.update(applied=True, items=comps['items'], counts=comps['counts'], s1=round(comps['s1'], 6),
              beta={f'{c}{s}': round(v, 6) for (c, s), v in sorted(comps['beta'].items())},
              V2={c: round(m['V2'], 6) for c, m in sorted(comps['mom'].items())},
              kap={c: round(m['kap'], 6) for c, m in sorted(comps['mom'].items())})
    br.update(pseudo_items=comps['pseudo_items'],
              theta=None if comps['theta'] is None else {n: round(v, 6) for n, v in zip(BRIDGE_THETA, comps['theta'])},
              beta0={s: round(v, 6) for s, v in sorted(comps['beta0'].items())})
    j = bridge_targets(targets_list, rows, params, comps, census)
    if comps.get('theta') is not None:
        br.update(gamma={n: round(v, 6) for n, v in zip(('g1', 'g2'), comps['gamma'])},
                  xbar_I={s: [round(a, 6) for a in v] for s, v in sorted(comps['xbar_I'].items())},
                  xbar_T={f'{s}{c}': [round(a, 6) for a in v] for (s, c), v in sorted(comps.get('xbar_T', {}).items())},
                  beta0_T={f'{s}{c}': round(v, 6) for (s, c), v in sorted(comps.get('beta0_T', {}).items())},
                  targets_x={f'{s}{c}': n for (s, c), n in sorted(comps.get('targets_x', {}).items())})
    capped = {i: v for i, v in j.items() if abs(v['J'] - v['p']) > BRIDGE_CAP}
    ok = {i: v for i, v in j.items() if i not in capped}
    by_class = {c: sum(1 for v in j.values() if v['cls'] == c) for c in BRIDGE_CLASSES}
    br.update(targets=len(j), targets_by_class=by_class, over_cap=len(capped),
              far_or_no_source=sum(1 for v in ok.values() if v['far']),
              lam_mean=round(float(np.mean([v['lam'] for v in j.values()])), 4) if j else None,
              hotspot_offset_edges=0, over_cap_hotspot=0, hotspot_neighbour={}, edges_moved=0,
              edges_moved_by_position={'outline': 0, 'inner': 0}, planned=0)
    if not ok:
        return {}
    # neighbour states are read with the lattice plan applied; that trial move counts into scratch, not the report
    scratch = _move_counters()
    lattice_out = dict(built)
    lattice_out.update(_move_edges(view, built, _plan(targets_list, lattice, {}), sd, scratch))
    plan: dict[int, tuple[float, str]] = {}
    for i, v in sorted(ok.items()):
        t = targets_list[i]
        key, m, side = t['key'], t['box'], t['side']
        total, kind = v['J'] - v['p'], 'b'
        if built[key][m]['label'] == 'hotspot':
            current = np.asarray(lattice_out[key][m]['points'], float)
            sides = mask_cells.sides_idx(current)
            neighbour = (neighbour_state(lattice_out[key], m, current, sides, side, 0.0)
                         if sides is not None else 'uncertain')
            br['hotspot_neighbour'][neighbour] = br['hotspot_neighbour'].get(neighbour, 0) + 1
            if neighbour in ('none', 'other'):
                total, kind = (total + mask_cells.OUTWARD[side] * HOTSPOT_FACTOR
                               * float(np.sqrt(max(v['VJ'], 0.0))), 'bh')
                if abs(total) > BRIDGE_CAP:
                    br['over_cap_hotspot'] += 1
                    continue
        plan[i] = (total, kind)
    br['planned'] = len(plan)
    br['hotspot_offset_edges'] = sum(1 for _, kind in plan.values() if kind == 'bh')
    return plan


def _move_counters() -> dict[str, Any]:
    return dict(skipped_invalid=0, over_cap_hotspot=0, hotspot_neighbour={}, modules_moved=0, edges_moved=0,
                hotspot_offset_edges=0, images_changed=0, edges_moved_by_position={'outline': 0, 'inner': 0})


def _move_edges(view: Path, built: dict[str, list[dict[str, Any]]], per_image: dict[str, dict[int, list]],
                sd: dict[str, float], report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Apply the ``per_image`` moves; returns the changed frames and adds to the counters in ``report``."""
    changed_images: dict[str, list[dict[str, Any]]] = {}
    for key in sorted(per_image):
        objects = built[key]
        image = cv2.imread(str(view / key))
        height, width = image.shape[:2]
        sides_all = [np.hypot(*(np.roll(np.asarray(o['points'], float), -1, 0) - np.asarray(o['points'], float)).T)
                     for o in objects if len(o['points']) == 4]
        median_side = float(np.median(np.concatenate(sides_all))) if sides_all else 0.0
        new_objects = list(objects)
        changed = False
        for m in sorted(per_image[key]):
            current = np.asarray(objects[m]['points'], float)
            sides = mask_cells.sides_idx(current)
            if sides is None:
                report['skipped_invalid'] += len(per_image[key][m])
                continue
            q = current.copy()
            accepted = []
            for side, delta, position, mode in per_image[key][m]:
                total, added = delta, mode in ('jh', 'bh')
                if mode == 'l' and objects[m]['label'] == 'hotspot':
                    neighbour = neighbour_state(objects, m, current, sides, side, delta)
                    report['hotspot_neighbour'][neighbour] = report['hotspot_neighbour'].get(neighbour, 0) + 1
                    if neighbour in ('none', 'other'):
                        total, added = delta + mask_cells.OUTWARD[side] * HOTSPOT_FACTOR * sd[side], True
                        if abs(total) > MAX_OFFSET:
                            report['over_cap_hotspot'] += 1
                            continue
                ia, ib = sides[side]
                axis = 0 if side in 'LR' else 1
                q[[ia, ib], axis] += total
                accepted.append((ia, ib, axis, added, position, mode))
            if not accepted:
                continue
            if not mask_cells.valid_quad(q, current, width, height, median_side):
                report['skipped_invalid'] += len(accepted)
                continue
            new = current.copy()
            edges = extra = 0
            for ia, ib, axis, added, position, mode in accepted:
                rounded = np.round(q[[ia, ib], axis], 3)
                if np.any(rounded != current[[ia, ib], axis]):
                    new[[ia, ib], axis] = rounded
                    edges += 1
                    extra += int(added)
                    report['edges_moved_by_position'][position] += 1
                    if mode in ('j', 'jh') and 'joint' in report:
                        report['joint']['edges_moved'] += 1
                        report['joint']['edges_moved_by_position'][position] += 1
                    elif mode in ('b', 'bh') and 'bridge_lr' in report:
                        report['bridge_lr']['edges_moved'] += 1
                        report['bridge_lr']['edges_moved_by_position'][position] += 1
            if not edges:
                continue
            new_objects[m] = dict(objects[m], points=new.tolist())
            changed = True
            report['modules_moved'] += 1
            report['edges_moved'] += edges
            report['hotspot_offset_edges'] += extra
        if changed:
            changed_images[key] = new_objects
            report['images_changed'] += 1
    return changed_images


def _plan(targets_list: list[dict[str, Any]], lattice: dict[int, float],
          joint: dict[int, tuple[float, str]]) -> dict[str, dict[int, list]]:
    """{frame: {module: [(side, move px, position, mode)]}} with ``joint`` entries over ``lattice`` ones; mode ``l``
    lattice, ``j`` / ``jh`` joint, ``b`` / ``bh`` bridge (``h``: hotspot offset included)."""
    per_image: dict[str, dict[int, list]] = {}
    for i, target in enumerate(targets_list):
        if i in joint:
            entry = (target['side'], joint[i][0], target['position'], joint[i][1])
        elif i in lattice:
            entry = (target['side'], lattice[i], target['position'], 'l')
        else:
            continue
        per_image.setdefault(target['key'], {}).setdefault(target['box'], []).append(entry)
    return per_image


def apply(view, built: dict[str, list[dict[str, Any]]],
          records: dict[str, dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    """Move hidden edges by the fitted predictions; returns (objects, report, state).

    ``records`` are the junction records of ``mask_cells.snap_junctions``; ``state`` gets ``params`` and ``model``
    when the ICC and rigidity gates pass and targets exist, and ``joint_components`` when the tilt gate passes too."""
    view = Path(view)
    out = dict(built)
    state: dict[str, Any] = {}
    applied_all = mask_cells.snapped_edges(built, records)
    by_key: dict[str, dict[tuple[int, str], dict[str, float]]] = {}
    for (key, m, side), v in applied_all.items():
        by_key.setdefault(key, {})[(m, side)] = v
    counts: Counter = Counter()
    sources: list[dict[str, Any]] = []
    targets_list: list[dict[str, Any]] = []
    joint_cells: list[dict[str, Any]] = []
    for key in sorted(records):
        if key not in built or not built[key] or '/IR/' not in key or not is_pseudo_colour(view / key):
            continue
        s, t = _collect(view, key, built[key], records[key], by_key.get(key, {}), counts, joint_cells)
        sources += s
        targets_list += t
    report: dict[str, Any] = dict(sources=len(sources), candidates=counts['candidates'], on_cell=counts['on_cell'],
                                  moved_before=counts['moved_before'], inner=counts['inner'],
                                  outline=counts['outline'], gate_icc=False, gate_rigid=False, gate_tilt=False,
                                  model='off', icc=None, icc_groups=0, rigidity=None, pairs=0,
                                  tilt_share=None, tilt_groups=0, no_source=0, far_source=0, over_cap=0,
                                  over_cap_hotspot=0, skipped_invalid=0, modules_moved=0, edges_moved=0,
                                  images_changed=0, hotspot_offset_edges=0, hotspot_neighbour={},
                                  targets_by_position={'outline': 0, 'inner': 0},
                                  edges_moved_by_position={'outline': 0, 'inner': 0})
    report['narrow_visible'] = counts['narrow_visible']
    report['joint'] = dict(applied=False)
    report['bridge_lr'] = dict(applied=False)
    if not sources:
        return out, report, state
    rows = _rows(sources)
    full = fit_model(rows, trend=True)
    report.update(icc=round(full['icc'], 4), icc_groups=full['ngroups2'],
                  tilt_share=round(full['mom']['tilt_share'], 4), tilt_groups=full['mom']['ngroups3'])
    gate_icc = bool(full['icc'] >= ICC_MIN and full['ngroups2'] >= MIN_GROUPS)
    rigid, pairs = mask_cells.rigidity({(r['key'], r['box'], r['side']): dict(o=r['o']) for r in sources})
    gate_rigid = bool(pairs >= MIN_PAIRS and rigid >= RIGIDITY_MIN)
    gate_tilt = bool(full['mom']['tilt_share'] >= TILT_MIN and full['mom']['ngroups3'] >= TILT_GROUPS)
    report.update(gate_icc=gate_icc, gate_rigid=gate_rigid, gate_tilt=gate_tilt,
                  rigidity=None if np.isnan(rigid) else round(rigid, 4), pairs=pairs)
    if not (gate_icc and gate_rigid and targets_list):
        return out, report, state
    params = full if gate_tilt else fit_model(rows, trend=False)
    # M3t: trend model (position effects, random intercept and slope); M2: random intercept only
    report['model'] = 'M3t' if gate_tilt else 'M2'
    state['params'] = params
    state['model'] = report['model']
    target_rows = _rows(targets_list)
    offset, count, nearest = predict(target_rows, rows, params)
    sd = residual_sd(rows, params)
    report['sd_c'] = {s: round(v, 4) for s, v in sd.items()}
    lattice: dict[int, float] = {}
    for i, target in enumerate(targets_list):
        if count[i] < 1:
            report['no_source'] += 1
            continue
        if nearest[i] > MAX_SOURCE_DISTANCE:
            report['far_source'] += 1
            continue
        if abs(offset[i]) > MAX_OFFSET:
            report['over_cap'] += 1
            continue
        report['targets_by_position'][target['position']] += 1
        lattice[i] = float(offset[i])
    override: dict[int, tuple[float, str]] = {}
    if not gate_tilt:
        report['joint'].update(skipped='model_M2')
        report['bridge_lr'].update(skipped='model_M2')
    else:
        override = _joint_plan(view, built, targets_list, rows, params, joint_cells, lattice, sd, report, state)
        override.update(_bridge_plan(view, built, records, targets_list, rows, params, lattice, sd, report))
    changed = _move_edges(view, built, _plan(targets_list, lattice, override), sd, report)
    out.update(changed)
    return out, report, state


def _joint_plan(view: Path, built: dict[str, list[dict[str, Any]]], targets_list: list[dict[str, Any]],
                rows: dict[str, np.ndarray], params: dict[str, Any], cells: list[dict[str, Any]],
                lattice: dict[int, float], sd: dict[str, float], report: dict[str, Any],
                state: dict[str, Any]) -> dict[int, tuple[float, str]]:
    """Joint plan {target index: (move px, mode)}; fills ``state['joint_components']`` and ``report['joint']``."""
    comp = joint_components(rows, params, cells)
    state['joint_components'] = {k: float(comp[k]) for k in ('tau_v2', 's_w2', 's_d2', 's_e2', 'kappa')}
    jr = report['joint']
    jr.update(applied=True, kappa=round(comp['kappa'], 6), s_d2=round(comp['s_d2'], 6), s_e2=round(comp['s_e2'], 6),
              s_w2=round(comp['s_w2'], 6), tau_v2=round(comp['tau_v2'], 6),
              items=comp['items'], cellcell_modules=comp['cellcell'], size_tables=comp['tables'],
              ss_pairs=comp['ss_pairs'],
              beta={f'{s}{c}': round(v, 6) for (s, c), v in sorted(comp['beta'].items())})
    j = joint_targets(targets_list, rows, params, comp)
    capped = {i: v for i, v in j.items() if abs(v['J'] - v['p']) > JOINT_CAP}
    ok = {i: v for i, v in j.items() if i not in capped}
    jr.update(targets=len(j), over_cap=len(capped), far_or_no_source=sum(1 for v in ok.values() if v['far']),
              lam_mean=round(float(np.mean([v['lam'] for v in j.values()])), 4) if j else None,
              hotspot_offset_edges=0, over_cap_hotspot=0, hotspot_neighbour={}, edges_moved=0,
              edges_moved_by_position={'outline': 0, 'inner': 0})
    if not ok:
        return {}
    # neighbour states are read with the lattice plan applied; that trial move counts into scratch, not the report
    scratch = _move_counters()
    lattice_out = dict(built)
    lattice_out.update(_move_edges(view, built, _plan(targets_list, lattice, {}), sd, scratch))
    jr['lattice_edges_moved'] = scratch['edges_moved']
    plan: dict[int, tuple[float, str]] = {}
    for i, v in sorted(ok.items()):
        t = targets_list[i]
        key, m, side = t['key'], t['box'], t['side']
        total, mode = v['J'] - v['p'], 'j'
        if built[key][m]['label'] == 'hotspot':
            current = np.asarray(lattice_out[key][m]['points'], float)
            sides = mask_cells.sides_idx(current)
            neighbour = (neighbour_state(lattice_out[key], m, current, sides, side, 0.0)
                         if sides is not None else 'uncertain')
            jr['hotspot_neighbour'][neighbour] = jr['hotspot_neighbour'].get(neighbour, 0) + 1
            if neighbour in ('none', 'other'):
                total, mode = (total + mask_cells.OUTWARD[side] * HOTSPOT_FACTOR
                               * float(np.sqrt(max(v['VJ'], 0.0))), 'jh')
                if abs(total) > JOINT_CAP:
                    jr['over_cap_hotspot'] += 1
                    continue
        plan[i] = (total, mode)
    jr['planned'] = len(plan)
    jr['hotspot_offset_edges'] = sum(1 for _, mode in plan.values() if mode == 'jh')
    return plan
