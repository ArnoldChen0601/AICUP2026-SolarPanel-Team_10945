"""Repairs of built submission polygons: broken rings, EO half-cut module pairs, EO polygons filling a component.
``repair_broken_polygons``, ``merge_halfcut_pairs`` and ``rebuild_from_mask_contours`` each map a submission to a new
one and a report."""
from __future__ import annotations

import collections
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPoint, MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from solarpanel.geometry import mask_vertex, polygons
from solarpanel.geometry.polygons import output_ring


R_MIN = 0.90  # ring area / convex-hull area below which a valid ring needs repair
OPEN_FRAC = 0.05  # closing and opening radius = OPEN_FRAC x sqrt(area of the ring's valid part)
GUARD_IOU = 0.75
LABELS = ('solar_panel', 'hotspot')


def polygonal_parts(geom) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for part in geom.geoms:
            out += polygonal_parts(part)
        return out
    return []


def needs_fix(points) -> bool:
    array = np.asarray(points, float)
    if len(array) < 3:
        return False
    ring = Polygon(array)
    valid = bool(ring.is_valid)
    scorer = ring if valid else ring.buffer(0)
    hull = ring.convex_hull.area
    ratio = float(scorer.area / hull) if hull > 0 else 1.0
    return (not valid) or ratio < R_MIN


def core_of(points) -> Polygon | None:
    ring = Polygon(np.asarray(points, float))
    body = shapely.make_valid(ring) if not ring.is_valid else ring
    parts = polygonal_parts(body)
    if not parts:
        return None
    body = shapely.unary_union(parts)
    radius = OPEN_FRAC * np.sqrt(body.area)
    body = body.buffer(radius).buffer(-radius)
    opened = body.buffer(-radius).buffer(radius)
    parts = polygonal_parts(opened)
    if not parts:
        return None
    return max(parts, key=lambda piece: piece.area)


def repair(points, modality: str, size: tuple[int, int], mask: np.ndarray) -> tuple[list[list[float]] | None, str]:
    """(quadrilateral fitted to the core of ``points`` and refined on ``mask``, or None to leave the object, status)."""
    core = core_of(points)
    if core is None or core.area < 4:
        return None, 'no_core'
    ring = np.asarray(core.exterior.coords, float)[:-1]
    quad = polygons.quad_fit(ring, size)
    if quad is None:
        return None, 'no_quad'
    quad_polygon = Polygon(quad)
    if not quad_polygon.is_valid or quad_polygon.area <= 0:
        return None, 'bad_quad'
    if quad_polygon.intersection(core).area / quad_polygon.union(core).area < GUARD_IOU:
        return None, 'guard'
    poly = np.asarray(polygons.pixel_edge(quad.tolist(), polygons.PIXEL_EDGE_OFFSET), float)
    params = polygons.MASK_REFINEMENT_PARAMS[modality]
    refined = polygons.mask_refine(poly, mask, **{k: v for k, v in params.items() if k != 'T'})
    if refined is not None:
        poly = np.asarray(refined, float)
    final, _, _ = mask_vertex.refine_polygon(poly, mask, modality)
    if final is not None:
        poly = np.asarray(final, float)
    out = output_ring(poly.tolist(), size)
    if len(out) != 4 or not Polygon(out).is_valid:
        return None, 'bad_out'
    return out, 'quad_fit'


def repair_broken_polygons(
        view, built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """(new submission with broken ``LABELS`` rings replaced by ``repair``, report); other images keep their lists."""
    view = Path(view)
    out = dict(built)
    status: collections.Counter = collections.Counter()
    counts = dict(images_changed=0, triggered=0, repaired=0)
    by_modality: collections.Counter = collections.Counter()
    by_label: collections.Counter = collections.Counter()
    for key, objects in built.items():
        todo = [i for i, o in enumerate(objects) if o['label'] in LABELS and needs_fix(o['points'])]
        if not todo:
            continue
        modality = 'EO' if '/EO/' in key else 'IR'
        path = view / key
        size = polygons.image_size(str(path))
        mask = polygons.nonblack_mask(path, polygons.MASK_REFINEMENT_PARAMS[modality]['T'])
        new = list(objects)
        for i in todo:
            counts['triggered'] += 1
            points, info = repair(objects[i]['points'], modality, size, mask)
            status[info if points is None else 'repaired'] += 1
            if points is not None:
                new[i] = dict(objects[i], points=points)
                counts['repaired'] += 1
                by_modality[modality] += 1
                by_label[objects[i]['label']] += 1
        if any(a is not b for a, b in zip(new, objects)):
            out[key] = new
            counts['images_changed'] += 1
    report = dict(counts, status=dict(sorted(status.items())), repaired_by_modality=dict(sorted(by_modality.items())),
                  repaired_by_label=dict(sorted(by_label.items())))
    return out, report


BORDER = 3.0  # px; a box nearer the image border is not merged
TOUCH = 2.0  # px; largest gap between the boxes, and the distance within which their boundaries count as shared
SHARE = 0.8  # least shared-boundary length, as a share of the smaller box's long side
SEAM_BLACK = 0.15  # black share of the sampled shared boundary from which the pair is rejected
K = 6  # nearest other boxes that define the reference module
MIN_REF = 4
ASPECT = 0.20  # largest relative difference of the union's aspect ratio from the reference
ANGLE = 12.0  # degrees; largest difference of the union's long-side direction from the reference
FILL_MIN_AREA = 1.0  # px^2
SEAM_PARALLEL = 15.0  # degrees; facing edges are antiparallel within this
THRESHOLD = polygons.MASK_REFINEMENT_PARAMS['EO']['T']


def _poly(points):
    polygon = Polygon(points)
    return polygon if polygon.is_valid else polygon.buffer(0)


def _rect(polygon):
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    long_v = e1 if l1 >= l2 else e2
    return max(l1, l2), min(l1, l2), float(np.degrees(np.arctan2(long_v[1], long_v[0])) % 180.0)


def _angle_difference(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _seg_distance(p, a, b):
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _facing_edges(points_i, points_j):
    pi, pj = np.asarray(points_i, float), np.asarray(points_j, float)
    ci, cj = pi.mean(axis=0), pj.mean(axis=0)
    best = None
    for a in range(len(pi)):
        a0, a1 = pi[a], pi[(a + 1) % len(pi)]
        for b in range(len(pj)):
            b0, b1 = pj[b], pj[(b + 1) % len(pj)]
            ea, eb = a1 - a0, b1 - b0
            la, lb = np.linalg.norm(ea), np.linalg.norm(eb)
            if la < 1e-9 or lb < 1e-9:
                continue
            cos = float(np.dot(ea, eb) / (la * lb))
            if cos > -np.cos(np.radians(SEAM_PARALLEL)):
                continue
            # Facing: the vertex means of the two rings lie on opposite sides of the line of edge a.
            na = np.array([-ea[1], ea[0]]) / la
            if np.dot(cj - a0, na) * np.dot(ci - a0, na) > 0:
                continue
            gap = max(_seg_distance(a0, b0, b1), _seg_distance(a1, b0, b1), _seg_distance(b0, a0, a1),
                      _seg_distance(b1, a0, a1))
            if best is None or gap < best[0]:
                best = (gap, np.array([a0, a1, b0, b1]))
    return None if best is None else best[1]


def _filled_union(points_i, points_j, plain):
    # The same winding for both rings makes their facing edges antiparallel.
    ring_i = list(orient(_poly(points_i), sign=1.0).exterior.coords)[:-1]
    ring_j = list(orient(_poly(points_j), sign=1.0).exterior.coords)[:-1]
    ends = _facing_edges(ring_i, ring_j)
    if ends is None:
        return None
    hull = MultiPoint([tuple(p) for p in ends]).convex_hull
    if hull.geom_type != 'Polygon':
        return None
    filled = unary_union([_poly(points_i), _poly(points_j), hull])
    if filled.geom_type != 'Polygon' or not filled.is_valid or filled.interiors:
        return None
    if filled.area - plain.area <= FILL_MIN_AREA:
        return None
    return filled


def candidates(objects: list[dict[str, Any]], nonblack: np.ndarray) -> list[tuple[int, int, Any]]:
    """Merges chosen in one frame as (i, j, union polygon), i < j, each box in at most one pair."""
    height, width = nonblack.shape
    idx = [i for i, o in enumerate(objects) if o['label'] == 'solar_panel' and len(o['points']) == 4]
    if len(idx) < MIN_REF + 2:
        return []
    poly = {i: _poly(objects[i]['points']) for i in idx}
    inner = [i for i in idx
             if not (poly[i].bounds[0] < BORDER or poly[i].bounds[1] < BORDER or poly[i].bounds[2] > width - BORDER
                     or poly[i].bounds[3] > height - BORDER)]
    centre = {i: np.array([poly[i].centroid.x, poly[i].centroid.y]) for i in idx}
    rect = {i: _rect(poly[i]) for i in idx}
    found = []
    for a, i in enumerate(inner):
        for j in inner[a + 1:]:
            if poly[i].distance(poly[j]) > TOUCH:
                continue
            others = [q for q in idx if q not in (i, j)]
            middle = (centre[i] + centre[j]) / 2
            near = sorted(others, key=lambda q: float(np.hypot(*(centre[q] - middle))))[:K]
            if len(near) < MIN_REF:
                continue
            ref_area = float(np.median([poly[q].area for q in near]))
            ref_aspect = float(np.median([rect[q][0] / max(rect[q][1], 1e-6) for q in near]))
            ref_angle = float(np.median([rect[q][2] for q in near]))
            if ref_area <= 0:
                continue
            ri, rj = poly[i].area / ref_area, poly[j].area / ref_area
            if not (0.35 <= ri <= 0.65 and 0.35 <= rj <= 0.65):
                continue
            union = unary_union([poly[i], poly[j]])
            u = union.area / ref_area
            if not 0.80 <= u <= 1.25:
                continue
            long_u, short_u, angle_u = _rect(union)
            if (abs(long_u / max(short_u, 1e-6) / ref_aspect - 1) > ASPECT
                    or _angle_difference(angle_u, ref_angle) > ANGLE):
                continue
            near_edge = poly[i].exterior.intersection(poly[j].buffer(TOUCH))
            smaller = i if poly[i].area <= poly[j].area else j
            if near_edge.length < SHARE * rect[smaller][0]:
                continue
            samples = []
            for g in getattr(near_edge, 'geoms', [near_edge]):
                if g.length < 2:
                    continue
                for t in np.linspace(0.05, 0.95, 30):
                    p = g.interpolate(t, normalized=True)
                    samples.append((p.x, p.y))
            if not samples:
                continue
            black = float(np.mean([not nonblack[min(height - 1, max(0, int(y))), min(width - 1, max(0, int(x)))]
                                   for x, y in samples]))
            if black >= SEAM_BLACK:
                continue
            found.append((abs(u - 1), i, j, union))
    found.sort(key=lambda t: t[0])
    used, chosen = set(), []
    for _, i, j, union in found:
        if i in used or j in used:
            continue
        used |= {i, j}
        chosen.append((i, j, union))
    return chosen


def merge(objects: list[dict[str, Any]], nonblack: np.ndarray,
          stats: dict[str, int] | None = None) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    replacement, drop, done = {}, set(), []
    for i, j, union in candidates(objects, nonblack):
        if union.geom_type != 'Polygon' or not union.is_valid or union.interiors:
            continue
        filled = _filled_union(objects[i]['points'], objects[j]['points'], union)
        if filled is not None:
            union = filled
            if stats is not None:
                stats['seam_filled'] = stats.get('seam_filled', 0) + 1
        replacement[i] = [[round(float(x), 3), round(float(y), 3)] for x, y in list(union.exterior.coords)[:-1]]
        drop.add(j)
        done.append((i, j))
    out = [dict(o, points=replacement[k]) if k in replacement else o for k, o in enumerate(objects) if k not in drop]
    return out, sorted(done)


def merge_halfcut_pairs(
        view, built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """(new submission with the half-cut pairs of the EO frames merged, report)."""
    view = Path(view)
    out = dict(built)
    report = dict(eo_images=0, merges=0, images_changed=0, seam_filled=0)
    for key in sorted(k for k in built if '/EO/' in k):
        objects = built[key]
        if not any(o['label'] == 'solar_panel' for o in objects):
            continue
        report['eo_images'] += 1
        new, done = merge(objects, polygons.nonblack_mask(view / key, THRESHOLD), report)
        if done:
            out[key] = new
            report['merges'] += len(done)
            report['images_changed'] += 1
    return out, report


COMPONENT_IOU = 0.98  # least raster IoU of a polygon with its non-black component for a rebuild
MIN_IOU_NEW = 0.998
MIN_GAIN = 0.001
MIN_CONTAINMENT = 0.95  # least polygon IoU between the input and the rebuilt polygon
MIN_COMPONENT = 100  # px; least component area
MAX_VERTICES = 100  # most vertices of a rebuilt polygon (the official limit)
OTHER_SHARE = 0.05  # another object with at least this share of its raster in the component blocks the rebuild
# Douglas-Peucker tolerances (px), coarsest first; 0: the full contour.
EPSILONS = (2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25, 0.0)
UPPER = 0.9995  # raster IoU from which the polygon counts as equal to its component and is kept


def raster(points, shape: tuple[int, int]) -> np.ndarray:
    """Boolean raster of a polygon: polygon coordinates put pixel centres at n + 0.5, ``cv2.fillPoly`` at n."""
    image = np.zeros(shape, np.uint8)
    cv2.fillPoly(image, [np.round(np.asarray(points, float) - 0.5).astype(np.int32)], 1)
    return image.astype(bool)


def _contour_polygon(points) -> Polygon:
    polygon = Polygon(np.asarray(points, float))
    return polygon if polygon.is_valid else polygon.buffer(0)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum()) / max(int(union), 1)


def repair_image(objects: list[dict[str, Any]], mask: np.ndarray, size: tuple[int, int]) -> tuple[list[dict[str, Any]],
        list[dict[str, Any]]]:
    """(objects with each qualifying polygon of 5+ vertices rebuilt from its component's contour, info rows)."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    shape = mask.shape
    rasters = [raster(o['points'], shape) for o in objects]
    out, info = [], []
    for i, o in enumerate(objects):
        points = np.asarray(o['points'], float)
        if len(points) < 5:
            out.append(o)
            continue
        own = rasters[i]
        overlap = np.bincount(labels[own], minlength=count)
        overlap[0] = 0
        component_id = int(np.argmax(overlap))
        if component_id == 0 or overlap[component_id] == 0:
            out.append(o)
            continue
        component = labels == component_id
        iou_old = _iou(own, component)
        row: dict[str, Any] = dict(idx=i, label=o['label'], nv_before=len(points), iou_before=iou_old,
                                   comp_px=int(component.sum()), changed=False, reason='')
        if iou_old < COMPONENT_IOU:
            out.append(o)
            continue
        others = [j for j in range(len(objects)) if j != i and rasters[j].sum() > 0
                  and (rasters[j] & component).sum() >= OTHER_SHARE * rasters[j].sum()]
        if others:
            row.update(reason='not isolated', others=others)
            info.append(row)
            out.append(o)
            continue
        contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if component.sum() < MIN_COMPONENT or len(contours) != 1:
            row['reason'] = 'small or holes'
            info.append(row)
            out.append(o)
            continue
        if iou_old >= UPPER:
            row['reason'] = 'already equal'
            info.append(row)
            out.append(o)
            continue
        chain = contours[0].reshape(-1, 2).astype(np.float32) + 0.5  # pixel indices to polygon coordinates of centres
        new = None
        for epsilon in EPSILONS:
            candidate = chain if epsilon == 0 else cv2.approxPolyDP(chain.reshape(-1, 1, 2), epsilon, True).reshape(-1,
                2)
            if len(candidate) < 5 or len(candidate) > MAX_VERTICES:
                continue
            if not Polygon(candidate).is_valid:
                continue
            try:
                rounded = polygons.output_ring(candidate.astype(float).tolist(), size)
            except ValueError:
                continue
            if len(rounded) < 5:
                continue
            iou_new = _iou(raster(rounded, shape), component)
            if iou_new >= MIN_IOU_NEW:
                new = (rounded, iou_new, epsilon)
                break
        if new is None:
            row['reason'] = 'no epsilon'
            info.append(row)
            out.append(o)
            continue
        rounded, iou_new, epsilon = new
        old_polygon, new_polygon = _contour_polygon(points), _contour_polygon(rounded)
        containment = old_polygon.intersection(new_polygon).area / max(old_polygon.union(new_polygon).area, 1e-9)
        row.update(iou_after=iou_new, nv_after=len(rounded), eps=epsilon, cont_iou=containment)
        if iou_new < iou_old + MIN_GAIN or containment < MIN_CONTAINMENT:
            row['reason'] = 'guard'
            info.append(row)
            out.append(o)
            continue
        row.update(changed=True, reason='changed', points_after=rounded)
        info.append(row)
        out.append(dict(o, points=rounded))
    return out, info


def rebuild_from_mask_contours(
        view, built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """(new submission in which EO polygons of 5+ vertices that alone fill a non-black component are rebuilt from its
    contour, report)."""
    view = Path(view)
    out = dict(built)
    reasons: Counter = Counter()
    report: dict[str, Any] = dict(eo_images=0, polygons_checked=0, changed=0, images_changed=0)
    for key in sorted(k for k in built if '/EO/' in k):
        objects = built[key]
        if not any(len(o['points']) >= 5 for o in objects):
            continue
        report['eo_images'] += 1
        path = view / key
        new, info = repair_image(objects, polygons.nonblack_mask(path, THRESHOLD), polygons.image_size(path))
        report['polygons_checked'] += len(info)
        reasons.update(row['reason'] for row in info)
        done = sum(row['changed'] for row in info)
        if done:
            out[key] = new
            report['changed'] += done
            report['images_changed'] += 1
    report['kept'] = {reason: n for reason, n in sorted(reasons.items()) if reason != 'changed'}
    return out, report
