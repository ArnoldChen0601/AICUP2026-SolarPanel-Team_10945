"""Adds missed gray IR modules and splits merged ones, from the paired EO frame and from the module lattice.

``fill_rows`` fills the prediction rows; ``gray_repair`` repeats the fill on the assembled objects, after duplicate
suppression, and adds a guarded lattice repair. Registration: mask-IoU search around ``PRIOR``, then centroid ICP.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import Polygon

from solarpanel.common.classifier import relative_scores
from solarpanel.common.data import image_path
from solarpanel.geometry import inner_edges, mask_vertex, polygons as geometry_polygons, refine
from solarpanel.ir import state as ir_state
from solarpanel.ir.cotrain import acquisition_encoding


IR_SIZE = (640, 512)  # (width, height) of the IR frames, px
# EO -> IR similarity: median scale, rotation, EO position of the IR centre over 251 Training annotation registrations
PRIOR = np.array([[0.5104985447259891, 0.0013753984173284224, -170.52189525934614],
                  [-0.0013753984173284224, 0.5104985447259891, -32.23152553490513],
                  [0.0, 0.0, 1.0]])
MIN_MATCHES = 8
MAX_RESIDUAL = 0.12  # x the median IR module short side: largest median residual of an accepted registration
ANCHOR_K = 8
MIN_ANCHORS = 3
MASK_INSIDE = 0.85
CANDIDATE_AREA = (0.7, 1.4)  # x the median area of the IR polygons that match a candidate
HOMOGRAPHY_MATCHES = 25
ICP_ROUNDS = 8
NEW_ID = 'eo_ir_fill'
SECOND_PASS_MAX_AREA_RATIO = 1.5  # second fill: largest area ratio of an IR polygon to a candidate it explains
MIN_POLYGONS = 3
MIN_LATTICE_POLYGONS = 8
HOTSPOT_OVERLAP = 0.2
MASK_SHARE = 0.85  # least share of every finished cell of a repair unit inside both non-black masks
GUARD_ROUNDS = 4

REG_LO, REG_HI = 0.7, 1.35  # regular polygon: area in this band x the median of its LOCAL_K nearest, itself included
LOCAL_K = 10
PITCH_R = 2.5  # pitch: median offset of the neighbour pairs centred within this many module widths
EMPTY_COVER = 0.25
MASK_IN = 0.85
BIG = 1.6  # big polygon: area >= this x the median area of its LOCAL_K nearest regular polygons, itself excluded
CELL_OVERLAP = 0.4
ROUNDS = 3
FREE_COVER = 0.5
SUM_THRESHOLD = 30


def area(p) -> float:
    p = np.asarray(p, float)
    if len(p) < 3:
        return 0.0
    return 0.5 * abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))


def _raster_intersection(a, b, scale: int = 8) -> float:
    lo = np.floor(np.minimum(a.min(0), b.min(0))) - 1
    hi = np.ceil(np.maximum(a.max(0), b.max(0))) + 1
    w, h = ((hi - lo) * scale).astype(int)
    masks = []
    for p in (a, b):
        canvas = Image.new('1', (int(w), int(h)), 0)
        # Pillow floors fractional vertices, so the -0.5 shifts both rasters by 1/16 px alike: no overlap bias
        ImageDraw.Draw(canvas).polygon([tuple(v) for v in ((p - lo) * scale - 0.5)], fill=1)
        masks.append(np.asarray(canvas))
    return float((masks[0] & masks[1]).sum()) / scale ** 2


def intersection(a, b) -> float:
    if (np.minimum(a.max(0), b.max(0)) <= np.maximum(a.min(0), b.min(0))).any():
        return 0.0
    if geometry_polygons.is_convex(b):
        return area(geometry_polygons.clip_convex(a, b))
    if geometry_polygons.is_convex(a):
        return area(geometry_polygons.clip_convex(b, a))
    return _raster_intersection(a, b)


def centroid(p) -> np.ndarray:
    p = np.asarray(p, float)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2
    if abs(a) < 1e-9:
        return p.mean(0)
    return np.array([((x + x1) * cross).sum() / (6 * a), ((y + y1) * cross).sum() / (6 * a)])


def centroids(polygons) -> np.ndarray:
    return np.array([centroid(p) for p in polygons]) if len(polygons) else np.zeros((0, 2))


def overlaps(left, right) -> dict[tuple[int, int], float]:
    table = {}
    if not left or not right:
        return table
    llo = np.array([p.min(0) for p in left])
    lhi = np.array([p.max(0) for p in left])
    rlo = np.array([p.min(0) for p in right])
    rhi = np.array([p.max(0) for p in right])
    for i in range(len(left)):
        for j in np.flatnonzero(np.all(rhi > llo[i], 1) & np.all(rlo < lhi[i], 1)):
            x = intersection(left[i], right[j])
            if x > 0:
                table[i, int(j)] = x
    return table


def match(left, right, threshold: float = 0.5) -> list[tuple[int, int, float]]:
    table = overlaps(left, right)
    la = [area(p) for p in left]
    ra = [area(p) for p in right]
    ranked = sorted(((x / (la[i] + ra[j] - x), i, j) for (i, j), x in table.items()), reverse=True)
    used_l, used_r, out = set(), set(), []
    for iou, i, j in ranked:
        if iou < threshold:
            break
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        out.append((i, j, iou))
    return out


def to_quad(points) -> np.ndarray:
    p = np.asarray(points, float)
    if len(p) == 4 and geometry_polygons.is_convex(p):
        return p
    q = geometry_polygons.quad_fit(p)
    if q is None:
        q = cv2.boxPoints(cv2.minAreaRect(p.astype(np.float32))).astype(float)
    return np.asarray(q, float)


def warp(h: np.ndarray, points) -> np.ndarray:
    p = np.asarray(points, float).reshape(-1, 2)
    q = np.hstack([p, np.ones((len(p), 1))]) @ h.T
    return q[:, :2] / q[:, 2:3]


def mask_fraction(q: np.ndarray, mask: np.ndarray) -> float:
    """Share of polygon ``q`` on True pixels of ``mask``, rasterised at 4 x 4 per pixel and clipped to the image."""
    ss = 4
    lo = np.floor(q.min(0)).astype(int)
    hi = np.ceil(q.max(0)).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [mask.shape[1], mask.shape[0]])
    if (hi <= lo).any():
        return 0.0
    w, h = hi - lo
    canvas = np.zeros((h * ss, w * ss), np.uint8)
    # 1/16 fixed point (shift=4); -8 = -0.5 canvas pixel (1/8 px): cv2 puts integer coordinates at pixel centres
    cv2.fillPoly(canvas, [np.round((q - lo) * ss * 16 - 8).astype(np.int32)], 1, shift=4)
    inside = np.kron(mask[lo[1]:hi[1], lo[0]:hi[0]].astype(np.uint8), np.ones((ss, ss), np.uint8))
    total = canvas.sum()
    return float((canvas & inside).sum() / total) if total else 0.0


def mask_iou(h: np.ndarray, eo_mask: np.ndarray, ir_mask: np.ndarray) -> float:
    warped = cv2.warpPerspective(eo_mask.astype(np.uint8), h, IR_SIZE, flags=cv2.INTER_NEAREST).astype(bool)
    union = (warped | ir_mask).sum()
    return float((warped & ir_mask).sum() / union) if union else 0.0


def coarse(h0, eo_mask, ir_mask, scales, rotations, pad: int = 64, ds: int = 2,
           top: int = 1) -> list[tuple[float, np.ndarray]]:
    """The ``top`` best ``(mask IoU, H)``: ``h0`` scaled and rotated about the IR centre, then shifted <= ``pad`` px."""
    w, h = IR_SIZE[0] // ds, IR_SIZE[1] // ds
    down = np.diag([1 / ds, 1 / ds, 1.0])
    ir_small = cv2.resize(ir_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    n_ir = ir_small.sum()
    if n_ir < 20:
        return [(0.0, h0)]
    eo = eo_mask.astype(np.float32)
    ranked = []
    c = np.array([IR_SIZE[0] / 2, IR_SIZE[1] / 2])
    P = pad // ds
    for s in scales:
        for r in rotations:
            a = np.deg2rad(r)
            R = np.array([[s * np.cos(a), -s * np.sin(a)], [s * np.sin(a), s * np.cos(a)]])
            S = np.eye(3)
            S[:2, :2] = R
            S[:2, 2] = c - R @ c
            H = S @ h0
            T = np.array([[1, 0, P], [0, 1, P], [0, 0, 1.0]])
            canvas = cv2.warpPerspective(eo, T @ down @ H, (w + 2 * P, h + 2 * P), flags=cv2.INTER_LINEAR)
            inter = cv2.matchTemplate(canvas, ir_small, cv2.TM_CCORR)
            ii = cv2.integral(canvas)  # gives the EO mask area under the IR frame at every shift
            eo_window = (ii[h:h + 2 * P + 1, w:w + 2 * P + 1] - ii[0:2 * P + 1, w:w + 2 * P + 1]
                         - ii[h:h + 2 * P + 1, 0:2 * P + 1] + ii[0:2 * P + 1, 0:2 * P + 1])
            iou = inter / np.maximum(n_ir + eo_window - inter, 1e-6)
            k = np.unravel_index(np.argmax(iou), iou.shape)
            dy, dx = k[0] - P, k[1] - P
            shift = np.array([[1, 0, -dx * ds], [0, 1, -dy * ds], [0, 0, 1.0]])
            ranked.append((float(iou[k]), shift @ H))
    ranked.sort(key=lambda t: -t[0])
    return ranked[:top]


def _pairs(h, ce, ci, tree, module, tolerance):
    pe = warp(h, ce)
    d1, j1 = tree.query(pe)
    _, i2 = cKDTree(pe).query(ci)
    ok = np.array([i2[j] == i for i, j in enumerate(j1)]) & (d1 < tolerance * module)
    return ok, j1, d1


def icp(h, eo_polygons, ir_polygons, rounds: int = ICP_ROUNDS):
    """``(h, matches, median residual px, median IR module short side px)`` after centroid ICP."""
    if len(eo_polygons) < 3 or len(ir_polygons) < 3:
        return h, 0, float('nan'), float('nan')
    ce, ci = centroids(eo_polygons), centroids(ir_polygons)
    module = float(np.median([geometry_polygons.rect_short_side(p) for p in ir_polygons]))
    tree = cKDTree(ci)
    for it in range(rounds):
        ok, j1, _ = _pairs(h, ce, ci, tree, module, 0.5 if it < 2 else 0.35)
        n = int(ok.sum())
        if n < 3:
            break
        src, dst = ce[ok].astype(np.float32), ci[j1[ok]].astype(np.float32)
        threshold = max(1.0, 0.12 * module)
        if it < 2 or n < 10:
            A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
            new = None if A is None else np.vstack([A, [0, 0, 1]])
        elif n < HOMOGRAPHY_MATCHES:
            A, _ = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=threshold)
            new = None if A is None else np.vstack([A, [0, 0, 1]])
        else:
            new, _ = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
        if new is None:
            break
        h = new
    ok, _, d1 = _pairs(h, ce, ci, tree, module, 0.35)
    n = int(ok.sum())
    return h, n, (float(np.median(d1[ok])) if n else float('nan')), module


def register(eo_polygons, ir_polygons, eo_mask, ir_mask) -> dict[str, Any]:
    """EO->IR registration of one frame pair, ``dict(H, matches, residual, module)`` as returned by ``icp``."""
    m0 = mask_iou(PRIOR, eo_mask, ir_mask)
    starts = coarse(PRIOR, eo_mask, ir_mask, np.linspace(0.9, 1.1, 11), np.arange(-1.5, 1.51, 0.5), pad=64, top=3)
    best = None
    for _, start in starts + [(m0, PRIOR)]:
        h, n, residual, module = icp(start, eo_polygons, ir_polygons)
        key = (n, -residual if np.isfinite(residual) else -1e9)
        if best is None or key > best[0]:
            best = (key, h, n, residual, module)
    _, h, n, residual, module = best
    return dict(H=h, matches=n, residual=residual, module=module)


def project(h, eo_polygons) -> list[np.ndarray | None]:
    frame = np.array([[0, 0], [IR_SIZE[0], 0], [IR_SIZE[0], IR_SIZE[1]], [0, IR_SIZE[1]]], float)
    out = []
    for p in eo_polygons:
        q = warp(h, to_quad(p))
        if area(q) < 4:
            out.append(None)
            continue
        inside = geometry_polygons.clip_convex(q, frame)
        out.append(None if len(inside) < 3 or area(inside) < 0.98 * area(q) else q)
    return out


def _union_iou(polygons, component, lo, shape, ss, transform) -> float:
    canvas = np.zeros(shape, np.uint8)
    for p in polygons:  # fixed point and pixel-centre shift as in ``mask_fraction``
        cv2.fillPoly(canvas, [np.round((transform(p) - lo) * ss * 16 - 8).astype(np.int32)], 1, shift=4)
    inter = int((canvas & component).sum())
    union = int((canvas | component).sum())
    return inter / union if union else 0.0


def place(projected, mask, module, ss: int = 2) -> list[np.ndarray | None]:
    """Fit the projections on each IR mask component by one shift, scaling and shrink maximising their union's IoU."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    out = list(projected)
    groups: dict[int, list[int]] = {}
    for i, q in enumerate(projected):
        if q is None:
            continue
        c = np.round(centroid(q)).astype(int)
        if not (0 <= c[0] < mask.shape[1] and 0 <= c[1] < mask.shape[0]):
            continue
        k = labels[c[1], c[0]]
        if k == 0:
            window = labels[max(c[1] - 3, 0):c[1] + 4, max(c[0] - 3, 0):c[0] + 4]
            values = window[window > 0]
            if not len(values):
                continue
            k = int(np.bincount(values).argmax())
        groups.setdefault(int(k), []).append(i)
    for k, members in groups.items():
        polygons = [projected[i] for i in members]
        ys, xs = np.nonzero(labels == k)
        lo = np.array([xs.min(), ys.min()], float) - module
        hi = np.array([xs.max(), ys.max()], float) + module + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [mask.shape[1], mask.shape[0]])
        component = np.kron((labels[int(lo[1]):int(hi[1]), int(lo[0]):int(hi[0])] == k).astype(np.uint8),
                            np.ones((ss, ss), np.uint8))
        centre = np.array([xs.mean(), ys.mean()])

        def transform_of(dx, dy, sx, sy, r):
            def transform(p):
                q = (p - centre) * [sx, sy] + centre + [dx, dy]
                if r != 1:
                    cq = centroid(q)
                    q = (q - cq) * r + cq
                return q
            return transform

        best = [0.0, 0.0, 1.0, 1.0, 1.0]
        score = _union_iou(polygons, component, lo, component.shape, ss, transform_of(*best))
        for kind, span, step in (('shift', 0.5, 0.05), ('scale', 0.1, 0.02), ('shift', 0.1, 0.02),
                                 ('shrink', None, None)):
            if kind == 'shift':
                grid = [(best[0] + a * module, best[1] + b * module, best[2], best[3], best[4])
                        for a in np.arange(-span, span + 1e-9, step) for b in np.arange(-span, span + 1e-9, step)]
            elif kind == 'scale':
                grid = [(best[0], best[1], a, b, best[4])
                        for a in np.arange(1 - span, 1 + span + 1e-9, step)
                        for b in np.arange(1 - span, 1 + span + 1e-9, step)]
            else:
                grid = [(best[0], best[1], best[2], best[3], r) for r in np.arange(0.8, 1.051, 0.025)]
            for g in grid:
                s = _union_iou(polygons, component, lo, component.shape, ss, transform_of(*g))
                if s > score + 1e-9:
                    score, best = s, list(g)
        transform = transform_of(*best)
        for i in members:
            out[i] = transform(projected[i])
    return out


def correct(projected, ir_polygons) -> tuple[list[np.ndarray | None], int]:
    """``(projections, anchor count)``: each projection takes the median offset and scale of its nearest anchors."""
    members = [i for i, q in enumerate(projected) if q is not None]
    qs = [projected[i] for i in members]
    anchors = []
    for a, b, _ in match(qs, ir_polygons, 0.5):
        ratio = area(ir_polygons[b]) / area(qs[a])
        if 0.6 <= ratio <= 1.6:
            anchors.append((centroid(qs[a]), centroid(ir_polygons[b]) - centroid(qs[a]), np.sqrt(ratio)))
    if len(anchors) < MIN_ANCHORS:
        return projected, len(anchors)
    at = np.array([a[0] for a in anchors])
    offsets = np.array([a[1] for a in anchors])
    ratios = np.array([a[2] for a in anchors])
    out = list(projected)
    for i in members:
        c = centroid(projected[i])
        nearest = np.argsort(np.linalg.norm(at - c, axis=1))[:ANCHOR_K]
        out[i] = (projected[i] - c) * np.median(ratios[nearest]) + c + np.median(offsets[nearest], 0)
    return out, len(anchors)


def _snap(q, mask):
    new, _, _ = mask_vertex.refine_polygon(q, mask, 'IR')
    return q if new is None else np.asarray(new, float)


def fill_frame(eo_polygons: Sequence, ir_polygons: Sequence, eo_mask: np.ndarray, ir_mask: np.ndarray,
               explain_max_area_ratio: float | None = None) -> tuple[list[int], list[np.ndarray], dict[str, Any]]:
    """EO->IR fill of one frame pair: ``(indices of IR polygons to remove, new polygons, report)``."""
    ir_polygons = [np.asarray(p, float) for p in ir_polygons]
    reg = register(eo_polygons, ir_polygons, eo_mask, ir_mask)
    report = dict(matches=reg['matches'], residual=reg['residual'], module=reg['module'], gated=False,
                  anchors=0, candidates=0)
    if not (reg['matches'] >= MIN_MATCHES and np.isfinite(reg['residual'])
            and reg['residual'] <= MAX_RESIDUAL * reg['module']):
        return [], [], report
    report['gated'] = True  # the registration passed the gate
    projected = place(project(reg['H'], eo_polygons), ir_mask, reg['module'])
    projected, report['anchors'] = correct(projected, ir_polygons)
    if report['anchors'] < MIN_ANCHORS:
        return [], [], report
    candidates = []
    for q in projected:
        if q is None:
            continue
        q = _snap(q, ir_mask)
        if mask_fraction(q, ir_mask) >= MASK_INSIDE:
            candidates.append(q)
    if candidates:
        reference = [area(ir_polygons[j]) for _, j, _ in match(candidates, ir_polygons, 0.5)]
        if len(reference) < 3:
            return [], [], report
        typical = float(np.median(reference))
        candidates = [q for q in candidates if CANDIDATE_AREA[0] * typical <= area(q) <= CANDIDATE_AREA[1] * typical]
    report['candidates'] = len(candidates)
    if not candidates:
        return [], [], report
    inter = overlaps(candidates, ir_polygons)
    qa = [area(q) for q in candidates]
    pa = [area(p) for p in ir_polygons]
    iou = {k: x / (qa[k[0]] + pa[k[1]] - x) for k, x in inter.items()}
    explains = lambda i, j, v: v >= 0.5 and (explain_max_area_ratio is None or pa[j] / qa[i] <= explain_max_area_ratio)
    explained = {i for (i, j), v in iou.items() if explains(i, j, v)}
    matched = {j for (i, j), v in iou.items() if explains(i, j, v)}
    contained: dict[int, list[int]] = {}
    for (i, j), x in inter.items():
        if x / qa[i] >= 0.6:
            contained.setdefault(j, []).append(i)
    containers = {j for j, held in contained.items() if len(held) >= 2 and j not in matched}
    fragments = {}
    for j in range(len(ir_polygons)):
        if j in matched or j in containers:
            continue
        best = max(((x, i) for (i, jj), x in inter.items() if jj == j), default=None)
        if best is None:
            continue
        x, i = best
        if i not in explained and x / pa[j] >= 0.7 and pa[j] < 0.6 * qa[i]:
            fragments[j] = i
    add = set()
    for i in range(len(candidates)):
        if i in explained:
            continue
        if not any(x > 0.2 * qa[i] for (ii, j), x in inter.items()
                   if ii == i and j not in containers and j not in fragments):
            add.add(i)
    remove = set()
    for j in containers:
        if all(i in explained or i in add for i in contained[j]):
            remove.add(j)
        else:
            add -= set(contained[j])
    for j, i in fragments.items():
        if i in add:
            remove.add(j)
    for i in list(add):
        if any(j in containers and j not in remove for (ii, j), x in inter.items() if ii == i and x > 0.2 * qa[i]):
            add.discard(i)
    report.update(added=len(add), removed=len(remove))
    return sorted(remove), [candidates[i] for i in sorted(add)], report


def fill_rows(view: Path, work: Path, predictions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply ``fill_frame`` to every gray IR Testing frame that has EO rows; returns ``(rows, report)``.

    The IR rows must already carry ``state_probabilities`` (the new rows' relative scores pool them).
    """
    view = Path(view)
    eo_rows: dict[str, list[int]] = {}
    ir_rows: dict[str, list[int]] = {}
    for n, row in enumerate(predictions):
        (eo_rows if row['modality'] == 'EO' else ir_rows).setdefault(str(row['image_id']), []).append(n)
    removed_rows: set[int] = set()
    new_rows: list[dict[str, Any]] = []
    report: dict[str, Any] = dict(frames=0, gray_frames=0, gated=0, fired=0, added=0, removed=0,
                                  removed_labels={}, images={})
    # the teacher forks DataLoader workers, and OpenCV's thread pool does not survive fork()
    with inner_edges.single_threaded_opencv():
        for image_id in sorted(ir_rows):
            report['frames'] += 1
            ir_path = image_path(view / 'test' / 'IR/image', image_id)
            if acquisition_encoding(ir_path) != 'gray' or image_id not in eo_rows:
                continue
            report['gray_frames'] += 1
            eo_path = image_path(view / 'test' / 'EO/image', image_id)
            ir_mask = geometry_polygons.nonblack_mask(ir_path, geometry_polygons.MASK_REFINEMENT_PARAMS['IR']['T'])
            eo_mask = geometry_polygons.nonblack_mask(eo_path, geometry_polygons.MASK_REFINEMENT_PARAMS['EO']['T'])
            members = ir_rows[image_id]
            remove, polygons, frame = fill_frame([np.asarray(predictions[n]['points'], float)
                                                  for n in eo_rows[image_id]],
                                                 [to_quad(predictions[n]['points']) for n in members],
                                                 eo_mask, ir_mask)
            report['gated'] += int(frame['gated'])
            if not remove and not polygons:
                continue
            report['fired'] += 1
            gone = {members[j] for j in remove}
            removed_rows |= gone
            kept = [n for n in members if n not in gone]
            scores = [float(predictions[n]['score']) for n in kept] or [float(predictions[n]['score']) for n in members]
            new = [{'image_id': predictions[members[0]]['image_id'], 'modality': 'IR',
                    'instance_id': f'{image_id}:IR:{NEW_ID}:{k}',
                    'score': float(np.median(scores)), 'points': q.tolist(), 'image_path': ir_path, 'state_target': 0}
                   for k, q in enumerate(polygons)]
            if new:
                probabilities = ir_state.teacher_probabilities(Path(work) / 'ir_state', new)
                selection = ir_state.load_selection(Path(work) / 'ir_state')
                pooled = [tuple(predictions[n]['state_probabilities']) for n in kept] + list(probabilities)
                relative = relative_scores([image_id] * len(pooled), pooled, ir_state.RELATIVE_MIN_MODULES)[len(kept):]
                for row, p, s in zip(new, probabilities, relative):
                    label = 'hotspot' if ir_state.decision_margin(selection['threshold'], p, s) >= 0 else 'solar_panel'
                    del row['image_path'], row['state_target']  # teacher inputs, not prediction-row keys
                    row.update(reason=None, label=label, state_probabilities=list(p), relative_score=float(s),
                               contour=row['points'])  # no detector contour: the ridge edge features read the polygon
                    new_rows.append(row)
            for n in gone:
                label = predictions[n]['label']
                report['removed_labels'][label] = report['removed_labels'].get(label, 0) + 1
            report['added'] += len(new)
            report['removed'] += len(gone)
            report['images'][image_id] = dict(added=len(new), removed=len(gone), new_labels=[r['label'] for r in new],
                                              matches=frame['matches'], anchors=frame['anchors'])
    return [row for n, row in enumerate(predictions) if n not in removed_rows] + new_rows, report


def canon(q):
    """Vertices clockwise on screen (y down) from the smallest x + y, so that shapes average vertex by vertex."""
    q = np.asarray(q, float)
    c = q.mean(0)
    a = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(a)]
    k = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -k, 0)


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def shapely_centroid(p):
    return Polygon(p).centroid.coords[0] if Polygon(p).is_valid and Polygon(p).area > 1e-6 else p.mean(0)


def seg_inside(a, b, mask, n=15):
    t = np.linspace(0, 1, n)[:, None]
    p = np.round(a + t * (b - a)).astype(int)
    p[:, 0] = np.clip(p[:, 0], 0, mask.shape[1] - 1)
    p[:, 1] = np.clip(p[:, 1], 0, mask.shape[0] - 1)
    return mask[p[:, 1], p[:, 0]].mean()


def analyse(polys, mask, shape=(512, 640)):
    """Lattice of one frame's polygons: ``dict(n, regular, big, missing)``; ``shape`` is (height, width).

    ``big``: polygons of >= ``BIG`` local areas, with their ``cells``; ``missing``: cells at empty lattice positions.
    """
    P = [np.asarray(p, float) for p in polys]
    n = len(P)
    out = dict(n=n, regular=0, big=[], missing=[])
    if n < MIN_LATTICE_POLYGONS:
        return out
    # closing bridges the black seams between modules for the ``seg_inside`` test of neighbour pairs
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    C = np.array([shapely_centroid(p) for p in P])
    A = np.array([poly_area(p) for p in P])
    D = np.linalg.norm(C[:, None] - C[None], axis=2)
    nn = np.argsort(D, 1)[:, :min(LOCAL_K, n)]
    loc_med = np.array([np.median(A[nn[i]]) for i in range(n)])
    reg = (A >= REG_LO * loc_med) & (A <= REG_HI * loc_med)
    ridx = np.flatnonzero(reg)
    out['regular'] = int(len(ridx))
    if len(ridx) < 6:
        return out
    ang = []
    for p in P:
        e = np.roll(p, -1, 0) - p
        ang.append(np.arctan2(e[:, 1], e[:, 0]))

    def axes_at(x):
        d = np.linalg.norm(C[ridx] - x, axis=1)
        sel = ridx[np.argsort(d)[:LOCAL_K]]
        th = np.concatenate([ang[i] for i in sel])
        m = np.angle(np.mean(np.exp(4j * th))) / 4  # edge direction modulo 90 degrees: circular mean of 4 x the angles
        e1 = np.array([np.cos(m), np.sin(m)])
        e2 = np.array([-e1[1], e1[0]])
        w1 = np.median([np.ptp(P[i] @ e1) for i in sel])
        w2 = np.median([np.ptp(P[i] @ e2) for i in sel])
        return e1, e2, w1, w2

    AX = {int(i): axes_at(C[i]) for i in ridx}
    samples = {0: [], 1: []}
    for i in ridx:
        e = AX[int(i)]
        ev = (e[0], e[1])
        w = (e[2], e[3])
        for a in (0, 1):
            b = 1 - a
            best = {1: None, -1: None}
            for j in ridx:
                if j == i:
                    continue
                d = C[j] - C[i]
                da, db = d @ ev[a], d @ ev[b]
                if abs(db) > 0.4 * w[b] or not (0.6 * w[a] <= abs(da) <= 1.6 * w[a]):
                    continue
                s = 1 if da > 0 else -1
                if best[s] is None or abs(da) < best[s][0]:
                    best[s] = (abs(da), j)
            for s, v in best.items():
                if v is not None and seg_inside(C[i], C[v[1]], closed) >= 0.95:
                    samples[a].append(((C[i] + C[v[1]]) / 2, C[v[1]] - C[i]))
    SM = {}
    for a in (0, 1):
        if len(samples[a]) < 3:
            return out
        mids = np.array([s[0] for s in samples[a]])
        vecs = np.array([s[1] for s in samples[a]])
        sign = np.sign(vecs @ vecs[0])  # pair offsets point either way: flip them to the direction of the first
        sign[sign == 0] = 1
        SM[a] = (mids, vecs * sign[:, None])

    def pitch(x, a, w):
        mids, vecs = SM[a]
        d = np.linalg.norm(mids - x, axis=1)
        sel = np.flatnonzero(d <= PITCH_R * w)
        if len(sel) < 3:
            sel = np.argsort(d)[:3]
        return np.median(vecs[sel], 0)

    sh = [Polygon(p).buffer(0) for p in P]
    tree = STRtree(sh)

    def cover(cell):
        g = Polygon(cell).buffer(0)
        ar = g.area
        if ar <= 0:
            return 1.0
        tot = 0.0
        for k in tree.query(g):
            tot += g.intersection(sh[int(k)]).area
        return tot / ar

    virt_C, virt_P, cells = [], [], []
    H, W = shape
    for rnd in range(ROUNDS):
        newc = []
        srcC = [C[i] for i in ridx] + virt_C
        srcP = [P[i] for i in ridx] + virt_P
        axs = [AX[int(i)] for i in ridx] + [axes_at(c) for c in virt_C]
        for si, (c0, p0) in enumerate(zip(srcC, srcP)):
            e = axs[si]
            for a in (0, 1):
                for s in (1, -1):
                    v = s * pitch(c0, a, e[2 + a])
                    cc = c0 + v
                    if any(np.linalg.norm(cc - np.asarray(k['centre'])) < 0.5 * k['pitch'] for k in cells + newc):
                        continue
                    if (np.linalg.norm(C - cc, axis=1) < 0.5 * np.linalg.norm(v)).any():
                        continue
                    # cell shape: mean of the source and of the regular polygons about one pitch from the new centre
                    shapes = [canon(p0 - np.array(c0))]
                    for j in ridx:
                        if j in (si,):
                            continue
                        dj = C[j] - cc
                        if np.linalg.norm(dj) <= 1.3 * np.linalg.norm(pitch(cc, a, e[2 + a])):
                            ok = False
                            for aa in (0, 1):
                                pv = pitch(cc, aa, e[2 + aa])
                                if min(np.linalg.norm(dj - pv), np.linalg.norm(dj + pv)) < 0.3 * np.linalg.norm(pv):
                                    ok = True
                            if ok:
                                shapes.append(canon(P[j] - C[j]))
                    shp = np.mean([s_ for s_ in shapes], 0)
                    q = np.asarray(cc + shp, float)
                    if q.min() < 0 or q[:, 0].max() > W or q[:, 1].max() > H:
                        continue
                    if mask_fraction(q, mask) < MASK_IN:
                        continue
                    if cover(q) > EMPTY_COVER:
                        continue
                    newc.append(dict(centre=cc.tolist(), poly=q.tolist(), round=rnd, n_src=len(shapes),
                                     pitch=float(np.linalg.norm(v))))
        if not newc:
            break
        kept = []
        for k in newc:
            if all(np.linalg.norm(np.array(k['centre']) - np.array(o['centre'])) > 0.5 * k['pitch'] for o in kept):
                kept.append(k)
        cells += kept
        virt_C = [np.array(k['centre']) for k in cells]
        virt_P = [np.array(k['poly']) for k in cells]
    out['missing'] = cells
    for j in range(n):
        d = np.linalg.norm(C[ridx] - C[j], axis=1)
        sel = ridx[np.argsort(d)[:LOCAL_K]]
        sel = [i for i in sel if i != j]
        if len(sel) < 3:
            continue
        local = float(np.median(A[sel]))
        if A[j] < BIG * local:
            continue
        ref = int(sel[0])
        e = axes_at(C[ref])
        p1 = pitch(C[ref], 0, e[2])
        p2 = pitch(C[ref], 1, e[3])
        gj = sh[j]
        cellsj = []
        for a in range(-4, 5):
            for b in range(-4, 5):
                cell = P[ref] + a * p1 + b * p2
                g = Polygon(cell).buffer(0)
                if g.area <= 0:
                    continue
                if g.intersection(gj).area >= CELL_OVERLAP * g.area:
                    cellsj.append(cell.tolist())
        out['big'].append(dict(j=j, ratio=float(A[j] / local), centroid=C[j].tolist(), k=len(cellsj),
                               kind='multi' if len(cellsj) >= 2 else 'single', cells=cellsj))
    return out


def propose(polys, labels, mask):
    """Repair units of one frame: ``remove`` (big polygons to split) and ``add`` (cells with their ``unit``)."""
    P = [np.asarray(p, float) for p in polys]
    r = analyse(P, mask)
    sh = [Polygon(p).buffer(0) for p in P]
    out = dict(remove=[], add=[], hot_skipped=0)
    for b in r['big']:
        if b['kind'] != 'multi':
            continue
        j = b['j']
        kept = []
        for c in b['cells']:
            g = Polygon(c).buffer(0)
            other = sum(g.intersection(sh[i]).area
                        for i in range(len(P)) if i != j and sh[i].intersects(g)) / max(g.area, 1e-9)
            if other <= FREE_COVER:
                kept.append(c)
        if len(kept) < 2:
            continue
        if labels[j] == 'hotspot':
            out['hot_skipped'] += 1
            continue
        out['remove'].append(j)
        out['add'] += [dict(points=np.asarray(c, float), tag='split', unit=('s', j)) for c in kept]
    for k, m in enumerate(r['missing']):
        out['add'].append(dict(points=np.asarray(m['poly'], float), tag='missing', unit=('m', k)))
    return out


# The edge CNNs of ``gray_repair``: their work directory and whether they are loaded on the CPU.
_NETWORKS: dict[str, Any] = dict(work=None, on=False)


def _ensure_cpu_networks() -> None:
    """Load the edge CNNs on the CPU, once per ``gray_repair``, so that the step's output does not depend on the GPU."""
    work = _NETWORKS['work']
    if work is not None and not _NETWORKS['on']:
        inner_edges.activate(inner_edges.weight_files(work), device='cpu')
        _NETWORKS['on'] = True


def _restore_networks() -> None:
    work, on = _NETWORKS['work'], _NETWORKS['on']
    _NETWORKS.update(work=None, on=False)
    if on:
        inner_edges.activate(inner_edges.weight_files(work))


def process_new(view: Path, key: str, existing: list[dict[str, Any]], new_polygons, rule_report: dict | None = None):
    """``(points, indices into new_polygons)`` of the new IR polygons that survive ``refine.image_objects``.

    ``existing`` objects (score 1.0) are context and outrank the new ones (0.5) in class-aware duplicate suppression.
    """
    _ensure_cpu_networks()
    path = Path(view) / key
    size = geometry_polygons.image_size(str(path))
    rows = []
    for k, o in enumerate(existing):
        pts = np.asarray(o['points'], float).tolist()
        # 'x': a placeholder that passes the reason check of ``refine._object``; this object's output is discarded
        rows.append(dict(label=o['label'], reason=o.get('reason') or ('x' if o['label'] == 'hotspot' else None),
                         points=pts, contour=pts, score=1.0,
                         instance_id=f'ex:{k}', image_id=path.stem, modality='IR'))
    for k, q in enumerate(new_polygons):
        pts = np.asarray(q, float).tolist()
        rows.append(dict(label='solar_panel', reason=None, points=pts, contour=pts, score=0.5,
                         instance_id=f'new:{k}', image_id=path.stem, modality='IR'))
    ids: list[str | None] = []
    objects = refine.image_objects(path, 'IR', rows, size, {}, rule_report=rule_report, instance_ids=ids)
    keep = [(i, o) for i, o in zip(ids, objects) if i is not None and i.startswith('new:')]
    if not keep:
        return [], []
    built, _ = mask_vertex.apply(view, {key: [o for _, o in keep]})
    out = built[key]
    return [o['points'] for o in out], [int(i.split(':')[1]) for i, _ in keep]


def hotspot_guard(remove, new, labels, quads):
    keep = [j for j in remove if labels[j] != 'hotspot']
    skipped = [j for j in remove if labels[j] == 'hotspot']
    if skipped:
        hot = [Polygon(quads[j]).buffer(0) for j in skipped]
        new = [q for q in new
               if not any(Polygon(q).buffer(0).intersection(h).area > HOTSPOT_OVERLAP * Polygon(q).buffer(0).area
                          for h in hot)]
    return keep, new, len(skipped)


def second_fill(view: Path, key: str, objects: list[dict[str, Any]], eo_objects: list[dict[str, Any]],
                tally: dict[str, int], rule_report: dict | None = None):
    """``fill_frame`` on one gray IR frame's objects: the new object list or None; adds its counts to ``tally``."""
    if len(objects) < MIN_POLYGONS or len(eo_objects) < MIN_POLYGONS:
        tally['skipped_few_polygons'] += 1
        return None
    ir_path = Path(view) / key
    eo_path = Path(view) / key.replace('/IR/', '/EO/')
    ir_mask = geometry_polygons.nonblack_mask(ir_path, geometry_polygons.MASK_REFINEMENT_PARAMS['IR']['T'])
    eo_mask = geometry_polygons.nonblack_mask(eo_path, geometry_polygons.MASK_REFINEMENT_PARAMS['EO']['T'])
    quads = [to_quad(o['points']) for o in objects]
    labels = [o['label'] for o in objects]
    remove, new, frame = fill_frame([np.asarray(o['points'], float) for o in eo_objects], quads, eo_mask, ir_mask,
                                    explain_max_area_ratio=SECOND_PASS_MAX_AREA_RATIO)
    tally['gated'] += int(frame['gated'])
    remove, new, skipped = hotspot_guard(remove, new, labels, quads)
    tally['hotspot_removals_skipped'] += skipped
    tally['candidates_added_raw'] += len(new)
    if not remove and not new:
        return None
    exist = [o for j, o in enumerate(objects) if j not in set(remove)]
    points = []
    if new:
        points, kept = process_new(view, key, exist, [np.asarray(q, float) for q in new], rule_report)
        tally['dropped_in_post_processing'] += len(new) - len(kept)
    tally['frames_changed'] += 1
    tally['removed'] += len(remove)
    tally['added'] += len(points)
    return exist + [dict(label='solar_panel', points=p) for p in points]


def guarded_lattice(view: Path, key: str, objects: list[dict[str, Any]], tally: dict[str, int],
                    rule_report: dict | None = None):
    """Lattice repair (``propose``) of one gray IR frame: the new object list; adds its counts to ``tally``."""
    if len(objects) < MIN_LATTICE_POLYGONS:
        return objects
    path = Path(view) / key
    rgb = np.asarray(Image.open(path).convert('RGB')).astype(int)
    m8 = rgb.max(2) > geometry_polygons.MASK_REFINEMENT_PARAMS['IR']['T']
    m30 = rgb.sum(2) > SUM_THRESHOLD
    quads = [to_quad(o['points']) for o in objects]
    labels = [o['label'] for o in objects]
    proposal = propose(quads, labels, m8)
    tally['hotspot_splits_skipped'] += proposal['hot_skipped']
    units: dict[Any, dict[str, Any]] = {}
    for a in proposal['add']:
        units.setdefault(a['unit'], dict(removed=[], cells=[]))['cells'].append(a['points'])
    for j in proposal['remove']:
        units[('s', j)]['removed'].append(int(j))
    active = list(units)
    for _ in range(GUARD_ROUNDS):  # dropping a unit changes the post-processing context of the others: check again
        removed = {j for u in active for j in units[u]['removed']}
        existing = [o for j, o in enumerate(objects) if j not in removed]
        cells = [(u, c) for u in active for c in units[u]['cells']]
        if not cells:
            break
        final_points, kept = process_new(view, key, existing, [c for _, c in cells], rule_report)
        final = dict(zip(kept, final_points))
        share: dict[Any, list[float]] = {}
        for i, (u, _c) in enumerate(cells):
            if i not in final:
                share.setdefault(u, []).append(0.0)
                continue
            p = np.asarray(final[i], float)
            share.setdefault(u, []).append(min(mask_fraction(p, m8), mask_fraction(p, m30)))
        bad = [u for u in active if min(share.get(u, [0])) < MASK_SHARE]
        if not bad:
            break
        active = [u for u in active if u not in bad]
    tally['units'] += len(units)
    tally['units_applied'] += len(active)
    tally['units_skipped'] += len(units) - len(active)
    removed = {j for u in active for j in units[u]['removed']}
    existing = [o for j, o in enumerate(objects) if j not in removed]
    cells = [c for u in active for c in units[u]['cells']]
    if not cells:
        return existing
    points, _kept = process_new(view, key, existing, cells, rule_report)
    tally['frames_changed'] += 1
    tally['removed'] += len(removed)
    tally['added'] += len(points)
    return existing + [dict(label='solar_panel', points=p) for p in points]


def gray_repair(view: Path, work: Path,
                built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Second fill and lattice repair of the gray IR frames of the built submission; returns ``(submission, report)``.

    Edge CNNs that the step loads on the CPU are reloaded on the default device afterwards.
    """
    view = Path(view)
    out = dict(built)
    fill = dict(gated=0, skipped_few_polygons=0, hotspot_removals_skipped=0, candidates_added_raw=0,
                dropped_in_post_processing=0, frames_changed=0, removed=0, added=0)
    repair = dict(units=0, units_applied=0, units_skipped=0, hotspot_splits_skipped=0, frames_changed=0,
                  removed=0, added=0)
    report: dict[str, Any] = dict(explain_max_area_ratio=SECOND_PASS_MAX_AREA_RATIO, gray_frames=0, images={})
    rule_report: dict[str, Any] = {}
    _NETWORKS.update(work=Path(work), on=False)
    try:
        for key in sorted(k for k in built if '/IR/' in k and built[k]):
            if acquisition_encoding(view / key) != 'gray':
                continue
            report['gray_frames'] += 1
            objects = built[key]
            before = objects
            eo_key = key.replace('/IR/', '/EO/')
            if eo_key in built:
                changed = second_fill(view, key, objects, built[eo_key], fill, rule_report)
                if changed is not None:
                    objects = changed
            objects = guarded_lattice(view, key, objects, repair, rule_report)
            if objects is not before and objects != before:
                out[key] = objects
                report['images'][key.rsplit('/', 1)[-1]] = dict(objects_before=len(before), objects_after=len(objects))
    finally:
        _restore_networks()
    report.update(second_fill=fill, lattice=repair, images_changed=len(report['images']))
    return out, report
