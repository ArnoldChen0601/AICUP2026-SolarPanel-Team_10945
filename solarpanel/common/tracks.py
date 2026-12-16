"""Tracks of physical modules across overlapping frames, and per-view decisions made constant along each track.

Frame pairs are registered by SIFT matches and a RANSAC homography; a view links to the view of the other frame that
its warped polygon overlaps best, when that IoU is at least ``MATCH_IOU``.
"""
from __future__ import annotations

import collections
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from solarpanel.common import palette
from solarpanel.common.data import luma, polygon_iou


CANDIDATES = 8  # frames each frame is matched with: those whose thumbnails correlate best
MIN_INLIERS = 30  # minimum ratio-test matches and RANSAC inliers of a registered frame pair
MATCH_IOU = 0.5
# module_tracks uses a frame pair with at least MIN_MATCHED mutual matches covering MIN_FRACTION of its landed polygons.
MIN_MATCHED, MIN_FRACTION = 3, 0.6
# fc_tracks uses a frame pair with at least GOOD_PAIR_MIN landed polygons of median best IoU >= GOOD_PAIR_IOU.
GOOD_PAIR_MIN, GOOD_PAIR_IOU = 3, 0.7


def image_luma(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return luma(np.asarray(image.convert('RGB')))


def register(images: dict[str, np.ndarray]) -> dict[tuple[str, str], np.ndarray]:
    """Homographies ``{(a, b): H}`` from pixel coordinates of frame ``a`` to frame ``b``; ``images`` are 2-D uint8."""
    sift, clahe = cv2.SIFT_create(nfeatures=2000), cv2.createCLAHE(2.0, (8, 8))
    keys = sorted(images)
    features = {k: sift.detectAndCompute(clahe.apply(images[k]), None) for k in keys}
    thumbs = np.stack([cv2.resize(images[k], (32, 26), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                       for k in keys])
    thumbs = (thumbs - thumbs.mean(1, keepdims=True)) / (thumbs.std(1, keepdims=True) + 1e-6)
    similarity = thumbs @ thumbs.T / thumbs.shape[1]
    np.fill_diagonal(similarity, -np.inf)
    matcher, pairs = cv2.BFMatcher(), {}
    for i, a in enumerate(keys):
        points_a, descriptors_a = features[a]
        for j in np.argsort(-similarity[i])[:CANDIDATES]:
            b = keys[j]
            points_b, descriptors_b = features[b]
            if descriptors_a is None or descriptors_b is None or len(points_a) < 10 or len(points_b) < 10:
                continue
            good = [m for m, n in (p for p in matcher.knnMatch(descriptors_a, descriptors_b, k=2) if len(p) == 2)
                    if m.distance < 0.75 * n.distance]
            if len(good) < MIN_INLIERS:
                continue
            source = np.float32([points_a[m.queryIdx].pt for m in good])
            target = np.float32([points_b[m.trainIdx].pt for m in good])
            homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
            if homography is not None and int(inliers.sum()) >= MIN_INLIERS:
                pairs[(a, b)] = homography
    return pairs


def _landed_matches(polygons_a, polygons_b, homography, shape) -> dict[int, tuple[float, int]]:
    height, width = shape
    boxes_b = [(p.min(0), p.max(0)) for p in polygons_b]
    best = {}
    for i, polygon in enumerate(polygons_a):
        warped = cv2.perspectiveTransform(polygon[None], homography)[0]
        if warped.min() < 2 or warped[:, 0].max() > width - 3 or warped[:, 1].max() > height - 3:
            continue
        low, high = warped.min(0), warped.max(0)
        best[i] = max(((polygon_iou(warped, polygons_b[j]), j) for j, (bl, bh) in enumerate(boxes_b)
                       if (np.minimum(high, bh) > np.maximum(low, bl)).all()), default=(0.0, -1))
    return best


def module_tracks(rows: Sequence[dict[str, Any]]) -> list[list[int]]:
    """Tracks as lists of row indices: two or more views, each in a different frame."""
    by_image: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_image[row['image_id']].append(index)
    images = {k: image_luma(rows[v[0]]['image_path']) for k, v in by_image.items()}
    polygons = [np.asarray(row['points'], np.float64) for row in rows]
    pairs = register(images)
    parent = list(range(len(rows)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), homography in pairs.items():
        if a > b and (b, a) in pairs:
            continue
        try:
            inverse = np.linalg.inv(homography)
        except np.linalg.LinAlgError:
            continue
        rows_a, rows_b = by_image[a], by_image[b]
        forward = _landed_matches([polygons[i] for i in rows_a], [polygons[j] for j in rows_b], homography,
                                  images[b].shape)
        backward = _landed_matches([polygons[j] for j in rows_b], [polygons[i] for i in rows_a], inverse,
                                   images[a].shape)
        mutual = [(i, j) for i, (iou, j) in forward.items()
                  if iou >= MATCH_IOU and j >= 0 and backward.get(j, (0, -1))[1] == i]
        if len(mutual) < MIN_MATCHED or len(mutual) < MIN_FRACTION * len(forward):
            continue
        for i, j in mutual:
            parent[root(rows_a[i])] = root(rows_b[j])
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    return [g for g in groups.values() if 1 < len(g) == len({rows[i]['image_id'] for i in g})]


def project_tracks(margins: Sequence[float], tracks: Sequence[Sequence[int]], *,
                   budget_exact: bool) -> tuple[list[bool], dict[str, Any]]:
    """Flag whole tracks by decreasing median margin until the budget (in-track margins >= 0) is reached."""
    exact = bool(budget_exact)
    flags = [m >= 0 for m in margins]
    budget = int(sum(flags[i] for track in tracks for i in track))
    ranked = sorted(((float(np.median([margins[i] for i in track])), track) for track in tracks), key=lambda x: -x[0])
    for track in tracks:
        for i in track:
            flags[i] = False
    used, cutoff, skipped = 0, np.inf, 0
    for median, track in ranked:
        if exact:
            if used >= budget:
                break
            if used + len(track) > budget:
                skipped += 1
                continue
        elif used >= budget and median < cutoff:
            break
        for i in track:
            flags[i] = True
        used, cutoff = used + len(track), median
    report = dict(rule='budget_exact' if exact else 'whole_track', tracks=len(tracks), budget=budget, flagged=used,
                  shortfall=max(budget - used, 0), overshoot=max(used - budget, 0), skipped_tracks=skipped)
    return flags, report


def consistent_flags(margins: Sequence[float], tracks: Sequence[Sequence[int]]) -> list[bool]:
    flags, _ = project_tracks(margins, tracks, budget_exact=False)
    return flags


def ir_frames(built: dict[str, list[dict[str, Any]]]) -> list[tuple[str, str]]:
    return [(Path(k).stem.split('_')[-1], k) for k in built if '/IR/' in k]


def fc_tracks(view: Path, built: dict[str, list[dict[str, Any]]]
              ) -> tuple[list[list[tuple[str, int]]], list[list[tuple[str, int]]]]:
    """``(clean, ambiguous)`` object tracks of the pseudo-colour IR frames, as sorted ``(frame id, index)`` views."""
    frames = [(f, k) for f, k in ir_frames(built) if palette.is_pseudo_colour(Path(view) / k)]
    images = {f: image_luma(str(Path(view) / k)) for f, k in sorted(frames)}
    objs = {f: built[k] for f, k in frames}
    if len(images) < 2:
        return [], []
    pairs = register(images)
    rows = []
    for (a, b), H in pairs.items():
        h, w = images[b].shape
        pb = [np.asarray(o['points'], float) for o in objs[b]]
        boxes = [(p.min(0), p.max(0)) for p in pb]
        for i, o in enumerate(objs[a]):
            p = np.asarray(o['points'], np.float64)
            q = cv2.perspectiveTransform(p[None], H)[0]
            if q.min() < 2 or q[:, 0].max() > w - 3 or q[:, 1].max() > h - 3:
                continue
            lo, hi = q.min(0), q.max(0)
            cand = [(polygon_iou(q, pb[j]), j) for j, (bl, bh) in enumerate(boxes)
                    if (np.minimum(hi, bh) > np.maximum(lo, bl)).all()]
            iou, j = max(cand, default=(0.0, -1))
            rows.append(dict(a=a, b=b, i=i, j=int(j), iou=float(iou)))
    by_pair = collections.defaultdict(list)
    for r in rows:
        by_pair[(r['a'], r['b'])].append(r)
    good = {k for k, v in by_pair.items()
            if len(v) >= GOOD_PAIR_MIN and np.median([x['iou'] for x in v]) >= GOOD_PAIR_IOU}
    fwd = {(r['a'], r['b'], r['i']): (r['j'], r['iou']) for r in rows if (r['a'], r['b']) in good}
    parent: dict = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b, i), (j, iou) in fwd.items():
        if iou < MATCH_IOU or j < 0:
            continue
        back = fwd.get((b, a, j))
        if back is None or back[0] != i:  # a one-way match links only when the reverse pair does not qualify
            if (b, a) in good:
                continue
        parent[root((a, i))] = root((b, j))
    groups = collections.defaultdict(list)
    for k in list(parent):
        groups[root(k)].append(k)
    tracks = [g for g in groups.values() if len(g) > 1]
    clean = [sorted(g) for g in tracks if len({f for f, _ in g}) == len(g)]
    ambiguous = [sorted(g) for g in tracks if len({f for f, _ in g}) < len(g)]
    return clean, ambiguous
