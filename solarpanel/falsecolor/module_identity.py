"""Groups pseudo-colour IR views into physical modules by all-pairs frame registration and a content test.

Frame pairs registered by SIFT and RANSAC are kept after round-trip and cycle checks (``component_identity``);
``site_identity`` also needs a two-hop path and a content test on student logits and peak contrasts (``door_pairs``).
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from solarpanel.common import palette, tracks as common_tracks
from solarpanel.common.data import polygon_iou
from solarpanel.falsecolor import heat_patterns
from solarpanel.geometry import yolo


NFEATURES, RATIO, RANSAC_PX, MIN_INLIERS = 3000, 0.75, 3.0, 30
ROUND_TRIP_PX = 3.0
CYCLE_PX = 6.0
MATCH_IOU = 0.5
MIN_GROUP = 3
EO_SCALE = 0.5
MAX_WINDOW_FACTOR = 4                 # largest polygon_iou raster window of a match, in frame areas
MIN_LINKED = 20
R_LOGIT, R_CONTRAST = 0.80, 0.70
RELATIVE_DOOR_MARGIN = 0.30
BLOCK, ROW, COLUMN = 179.5, 61.5, 37.5   # px: lattice periods of the site: a block of four columns, a row, a column
# planted slips (wrong-module readings): the registration, then this shift (px) in frame b
SLIPS = {'block+': (BLOCK, 0.0), 'block-': (-BLOCK, 0.0), 'row+': (0.0, ROW), 'row-': (0.0, -ROW),
         'row2+': (0.0, 2 * ROW), 'row2-': (0.0, -2 * ROW), 'col+': (COLUMN, 0.0), 'col-': (-COLUMN, 0.0)}
DETECTOR_IOU = 0.5
PROB_CLIP = 1e-6

View = tuple[str, int]                # (frame id, object index)
Pair = tuple[str, str]                # two frame ids; as a key of homographies, (a, b) maps frame a to frame b


def register_all(images: dict[str, np.ndarray]) -> dict[Pair, np.ndarray]:
    """Homographies a -> b of every ordered frame pair with at least ``MIN_INLIERS`` RANSAC inliers."""
    sift, clahe, matcher = cv2.SIFT_create(nfeatures=NFEATURES), cv2.createCLAHE(2.0, (8, 8)), cv2.BFMatcher()
    frames = sorted(images)
    feats = {f: sift.detectAndCompute(clahe.apply(images[f]), None) for f in frames}
    out: dict[Pair, np.ndarray] = {}
    for a, b in itertools.permutations(frames, 2):
        (pa, da), (pb, db) = feats[a], feats[b]
        if da is None or db is None or len(pa) < 2 or len(pb) < 2:
            continue
        good = [m for m, n in (p for p in matcher.knnMatch(da, db, k=2) if len(p) == 2)
                if m.distance < RATIO * n.distance]
        if len(good) < MIN_INLIERS:
            continue
        s = np.float32([pa[m.queryIdx].pt for m in good])
        t = np.float32([pb[m.trainIdx].pt for m in good])
        h, inl = cv2.findHomography(s, t, cv2.RANSAC, RANSAC_PX)
        if h is not None and int(inl.sum()) >= MIN_INLIERS:
            out[(a, b)] = h
    return out


def transform_points(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float64)[None], h)[0]


def centres(polys: list[np.ndarray]) -> np.ndarray:
    return np.array([p.mean(0) for p in polys]).reshape(-1, 2)


def round_trip_pairs(H: dict[Pair, np.ndarray], cen: dict[str, np.ndarray]) -> set[Pair]:
    good: set[Pair] = set()
    for (a, b), h in H.items():
        if (b, a) not in H or len(cen[a]) == 0:
            continue
        q = transform_points(H[(b, a)], transform_points(h, cen[a]))
        if float(np.median(np.linalg.norm(q - cen[a], axis=1))) < ROUND_TRIP_PX:
            good.add((a, b))
    return good


def cycle_check(
    good: set[Pair], H: dict[Pair, np.ndarray], cen: dict[str, np.ndarray], frames: Iterable[str]
) -> set[Pair]:
    """Pairs of ``good`` to drop: under half of their two-hop paths a -> c -> b agree with the direct mapping a -> b."""
    frames = sorted(frames)
    nb: dict[str, set[str]] = collections.defaultdict(set)
    for a, b in good:
        nb[a].add(b)
    bad: set[Pair] = set()
    for a, b in sorted(good):
        d = []
        for c in nb[a] & {x for x in frames if (x, b) in good}:
            if c in (a, b):
                continue
            d.append(float(np.median(np.linalg.norm(
                transform_points(H[(c, b)], transform_points(H[(a, c)], cen[a])) - transform_points(H[(a, b)], cen[a]),
                axis=1))))
        if d and sum(x < CYCLE_PX for x in d) * 2 < len(d):
            bad.add((a, b))
    return bad


def keep_pairs(good: set[Pair], bad: set[Pair]) -> set[Pair]:
    return {(a, b) for a, b in good if (a, b) not in bad and (b, a) not in bad}


def identity_groups(
    frames: Iterable[str], keep: set[Pair], H: dict[Pair, np.ndarray], polys: dict[str, list[np.ndarray]],
    shapes: dict[str, tuple[int, int]]
) -> list[list[View]]:
    """Groups of all views of ``frames`` (singletons included), joined by the matches of the kept pairs a < b."""
    frames = sorted(frames)
    cen = {a: centres(polys[a]) for a in frames}
    parent: dict[View, View] = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in keep:
        if a > b or len(cen[b]) == 0:
            continue
        h_img, w_img = shapes[b]
        for i, p in enumerate(polys[a]):
            q = transform_points(H[(a, b)], p)
            c = q.mean(0)
            if not (0 <= c[0] <= w_img and 0 <= c[1] <= h_img):
                continue
            j = int(np.argmin(np.linalg.norm(cen[b] - c, axis=1)))
            if window_ok(q, polys[b][j], shapes[b]) and polygon_iou(q, polys[b][j]) >= MATCH_IOU:
                parent[root((a, i))] = root((b, j))
    groups: dict[View, list[View]] = collections.defaultdict(list)
    for a in frames:
        for i in range(len(polys[a])):
            groups[root((a, i))].append((a, i))
    return list(groups.values())


def window_ok(q: np.ndarray, p: np.ndarray, shape: tuple[int, int]) -> bool:
    """Whether to run ``polygon_iou``: bounds its cost for a polygon thrown far by a near-degenerate homography."""
    q, p = np.asarray(q, float), np.asarray(p, float)
    if not (np.isfinite(q).all() and np.isfinite(p).all()):
        return False
    lo = np.floor(np.minimum(q.min(0), p.min(0)))
    hi = np.ceil(np.maximum(q.max(0), p.max(0)))
    return float((hi - lo + 3).prod()) <= MAX_WINDOW_FACTOR * shape[0] * shape[1]


def conflicting(group: list[View]) -> bool:
    return len(group) != len({f for f, _ in group})


def usable(group: list[View]) -> bool:
    return not conflicting(group) and len(group) >= MIN_GROUP


def component_identity(
    view: Path, state: dict[str, list[dict[str, Any]]], frames: list[str], key_of: dict[str, str]
) -> list[list[View]]:
    """Identity groups of the views of ``frames`` from the geometric checks alone (no content test)."""
    frames = sorted(frames)
    images = {f: common_tracks.image_luma(str(Path(view) / key_of[f])) for f in frames}
    polys = {f: [np.asarray(o['points'], float).reshape(-1, 2) for o in state[key_of[f]]] for f in frames}
    cen = {f: centres(polys[f]) for f in frames}
    H = register_all(images)
    good = round_trip_pairs(H, cen)
    keep = keep_pairs(good, cycle_check(good, H, cen, frames))
    return identity_groups(frames, keep, H, polys, {f: images[f].shape for f in frames})


def stratum_groups(
    pairs: dict[Pair, np.ndarray], polys: dict[str, list[np.ndarray]], shapes: dict[str, tuple[int, int]]
) -> list[list[View]]:
    """Track groups (>= 2 views, conflicting ones kept) of one stratum by the rules of ``common_tracks.fc_tracks``."""
    rows = []
    for (a, b), H in pairs.items():
        h, w = shapes[b]
        pb = polys[b]
        boxes = [(p.min(0), p.max(0)) for p in pb]
        for i, pa in enumerate(polys[a]):
            q = transform_points(H, pa)
            if q.min() < 2 or q[:, 0].max() > w - 3 or q[:, 1].max() > h - 3:
                continue
            lo, hi = q.min(0), q.max(0)
            cand = [(polygon_iou(q, pb[j]), j) for j, (bl, bh) in enumerate(boxes)
                    if (np.minimum(hi, bh) > np.maximum(lo, bl)).all()]
            iou, j = max(cand, default=(0.0, -1))
            rows.append((a, b, i, int(j), float(iou)))
    by_pair: dict[Pair, list[float]] = collections.defaultdict(list)
    for a, b, _, _, iou in rows:
        by_pair[(a, b)].append(iou)
    good = {k for k, v in by_pair.items()
            if len(v) >= common_tracks.GOOD_PAIR_MIN and np.median(v) >= common_tracks.GOOD_PAIR_IOU}
    fwd = {(a, b, i): (j, iou) for a, b, i, j, iou in rows if (a, b) in good}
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
        if (back is None or back[0] != i) and (b, a) in good:
            continue
        parent[root((a, i))] = root((b, j))
    groups: dict = collections.defaultdict(list)
    for k in list(parent):
        groups[root(k)].append(k)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def join_frames(group_lists: Iterable[list[list[View]]]) -> list[set[str]]:
    """Connected components of the frame ids linked by the groups of all strata."""
    parent: dict[str, str] = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for groups in group_lists:
        for g in groups:
            frames = sorted({f for f, _ in g})
            for f in frames[1:]:
                parent[root(frames[0])] = root(f)
            root(frames[0])
    out: dict[str, set[str]] = collections.defaultdict(set)
    for f in list(parent):
        out[root(f)].add(f)
    return sorted(out.values(), key=lambda c: (-len(c), min(c)))


def site_components(
    view: Path, state: dict[str, list[dict[str, Any]]], fc_groups: list[list[View]]
) -> list[set[str]]:
    """Sets of >= 2 pseudo-colour frame ids linked by ``fc_groups``, EO and gray IR tracks (one frame id per scene)."""
    view = Path(view)
    fc = {Path(k).stem.split('_')[-1] for k in state if '/IR/' in k and palette.is_pseudo_colour(view / k)}
    if len(fc) < 2:
        return []
    lists = [fc_groups]
    for modality in ('EO', 'IR'):
        keys = {Path(k).stem.split('_')[-1]: k for k in state if f'/{modality}/' in k}
        if modality == 'IR':
            keys = {f: k for f, k in keys.items() if f not in fc}
        images = {f: common_tracks.image_luma(str(view / k)) for f, k in sorted(keys.items())}
        if len(images) < 2:
            continue
        shapes = {f: im.shape for f, im in images.items()}
        if modality == 'EO':
            small = {f: cv2.resize(im, None, fx=EO_SCALE, fy=EO_SCALE, interpolation=cv2.INTER_AREA)
                     for f, im in images.items()}
            S, Si = np.diag([1 / EO_SCALE, 1 / EO_SCALE, 1.0]), np.diag([EO_SCALE, EO_SCALE, 1.0])
            pairs = {k: S @ h @ Si for k, h in common_tracks.register(small).items()}  # in full-resolution pixels
        else:
            pairs = common_tracks.register(images)
        polys = {f: [np.asarray(o['points'], np.float64) for o in state[keys[f]]] for f in images}
        lists.append(stratum_groups(pairs, polys, shapes))
    return [c & fc for c in join_frames(lists) if len(c & fc) >= 2]


def student_logits(
    polys: dict[str, list[np.ndarray]], image_ids: dict[str, str], instances: list[dict[str, Any]],
    probabilities: np.ndarray
) -> dict[str, np.ndarray]:
    """Per frame, each view's logit of the seed-mean student probability of its highest-IoU detector instance."""
    p = np.clip(np.asarray(probabilities, float).mean(1), PROB_CLIP, 1 - PROB_CLIP)
    logit = np.log(p / (1 - p))
    by_image: dict[str, list[tuple[int, Polygon]]] = collections.defaultdict(list)
    for n, row in enumerate(instances):
        by_image[row['image_id']].append((n, Polygon(row['points']).buffer(0)))
    out: dict[str, np.ndarray] = {}
    for frame, objs in polys.items():
        cand = by_image[image_ids[frame]]
        values = np.full(len(objs), np.nan)
        for i, pts in enumerate(objs):
            q = Polygon(pts).buffer(0)
            qb = q.bounds
            best = (0.0, -1)
            for n, c in cand:
                cb = c.bounds
                if cb[0] >= qb[2] or qb[0] >= cb[2] or cb[1] >= qb[3] or qb[1] >= cb[3]:
                    continue
                u = q.union(c).area
                best = max(best, (q.intersection(c).area / u if u > 0 else 0.0, n))
            if best[0] >= DETECTOR_IOU:
                values[i] = logit[best[1]]
        if np.isnan(values).any() and not np.isnan(values).all():
            values = np.where(np.isnan(values), np.median(values[~np.isnan(values)]), values)
        out[frame] = values
    return out


def peak_contrast(idx: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """Per module, the 99th percentile minus the median of its canonical patch, each rounded to 0.1 palette index."""
    pad, w, h = heat_patterns.PATCH_PAD, heat_patterns.PATCH_W, heat_patterns.PATCH_H
    out = np.zeros(len(polys))
    for k, p in enumerate(polys):
        patch, _ = heat_patterns.canonical_patch(idx, p)
        body = round(float(np.median(patch[pad + 4:pad + h - 4, pad + 4:pad + w - 4])), 1)
        p99 = round(float(np.percentile(patch[pad + 3:pad + h - 3, pad + 3:pad + w - 3], 99)), 1)
        out[k] = p99 - body
    return out


def two_hop_support(good: set[Pair]) -> dict[Pair, int]:
    out_n: dict[str, set[str]] = collections.defaultdict(set)
    in_n: dict[str, set[str]] = collections.defaultdict(set)
    for a, b in good:
        out_n[a].add(b)
        in_n[b].add(a)
    return {(a, b): len((out_n[a] & in_n[b]) - {a, b}) for a, b in good}


def two_hop_filter(keep: set[Pair], good: set[Pair]) -> set[Pair]:
    support = two_hop_support(good)
    return {p for p in keep if support.get(p, 0) > 0}


def linked_modules(
    polys_a: list[np.ndarray], polys_b: list[np.ndarray], h: np.ndarray, shape_b: tuple[int, int]
) -> list[tuple[int, int]]:
    """Module pairs (i, j) of frames a and b matched under ``h``: the ``identity_groups`` rule without ``window_ok``."""
    height, width = shape_b
    cen_b = centres(polys_b)
    out = []
    for i, p in enumerate(polys_a):
        q = transform_points(h, p)
        c = q.mean(0)
        if not (0 <= c[0] <= width and 0 <= c[1] <= height):
            continue
        j = int(np.argmin(np.linalg.norm(cen_b - c, axis=1)))
        if polygon_iou(q, polys_b[j]) >= MATCH_IOU:
            out.append((i, j))
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def content_stats(
    links: list[tuple[int, int]], logit_a: np.ndarray, logit_b: np.ndarray, contrast_a: np.ndarray,
    contrast_b: np.ndarray
) -> tuple[int, float, float]:
    n = len(links)
    if n < 2:
        return n, float('nan'), float('nan')
    i, j = np.array(links).T
    return n, pearson(logit_a[i], logit_b[j]), pearson(contrast_a[i], contrast_b[j])


def _max_or_floor(x: np.ndarray) -> float:
    return float(np.nanmax(x)) if np.isfinite(x).any() else -1.0


def pair_row(
    a: str, b: str, h: np.ndarray, polys: dict[str, list[np.ndarray]], shapes: dict[str, tuple[int, int]],
    logit: dict[str, np.ndarray], contrast: dict[str, np.ndarray], slips: dict[str, tuple[float, float]] = SLIPS
) -> dict[str, Any]:
    """Content test of the registration ``h`` (a -> b) against the planted slips, as a row for ``door_pairs``."""
    def stats(m):
        return content_stats(linked_modules(polys[a], polys[b], m, shapes[b]), logit[a], logit[b], contrast[a],
                             contrast[b])

    n, r_logit, r_contrast = stats(h)
    slip_logit = np.array([stats(np.array([[1, 0, sx], [0, 1, sy], [0, 0, 1.0]]) @ h)[1] for sx, sy in slips.values()])
    margin = r_logit - _max_or_floor(slip_logit)
    status = 'untestable' if n < MIN_LINKED else 'pass' if (r_logit >= R_LOGIT and r_contrast >= R_CONTRAST) else 'fail'
    return dict(a=a, b=b, n=n, r_logit=r_logit, r_contrast=r_contrast, slip_max_logit=_max_or_floor(slip_logit),
                margin_logit=margin, status=status, relative=status == 'fail' and margin >= RELATIVE_DOOR_MARGIN)


def door_pairs(rows: list[dict[str, Any]]) -> tuple[set[Pair], set[Pair], set[Pair]]:
    """Passing pairs, untestable pairs with a third frame passing with both, and failed pairs admitted as relative."""
    ok = {(r['a'], r['b']) for r in rows if r['status'] == 'pass'}
    nbr: dict[str, set[str]] = collections.defaultdict(set)
    for a, b in ok:
        nbr[a].add(b)
        nbr[b].add(a)
    sup = {(r['a'], r['b']) for r in rows
           if r['status'] == 'untestable' and (nbr[r['a']] & nbr[r['b']]) - {r['a'], r['b']}}
    rel = {(r['a'], r['b']) for r in rows if r['relative']}
    return ok, sup, rel


def identity_from_state(
    frames: list[str], polys: dict[str, list[np.ndarray]], shapes: dict[str, tuple[int, int]],
    H: dict[Pair, np.ndarray], logit: dict[str, np.ndarray], contrast: dict[str, np.ndarray]
) -> tuple[list[list[View]], dict[str, Any], list[dict[str, Any]]]:
    """(groups, report, ``pair_row`` rows) over the pairs kept by the geometric, two-hop and ``door_pairs`` filters."""
    cen = {f: centres(polys[f]) for f in frames}
    good = round_trip_pairs(H, cen)
    bad = cycle_check(good, H, cen, frames)
    keep1 = keep_pairs(good, bad)
    keep2 = two_hop_filter(keep1, good)
    rows = [pair_row(a, b, H[(a, b)], polys, shapes, logit, contrast)
            for a, b in sorted(p for p in keep2 if p[0] < p[1])]
    ok, sup, rel = door_pairs(rows)
    allowed = ok | sup | rel
    keep = {p for p in keep2 if p[0] < p[1] and p in allowed} | {(b, a) for a, b in allowed}
    keep &= keep2
    groups = identity_groups(frames, keep, H, polys, shapes)
    report = dict(
        frames=len(frames), pairs_registered=len(H), round_trip_good=len(good), cycle_dropped=len(bad),
        kept_geometry=len(keep1), kept_two_hop=len(keep2), pairs_tested=len(rows),
        testable=sum(r['status'] != 'untestable' for r in rows),
        untestable=sum(r['status'] == 'untestable' for r in rows), absolute_pass=len(ok),
        untestable_supported=len(sup), relative_door=len(rel), kept_pairs=len(ok) + len(sup) + len(rel),
        groups=len(groups), views=sum(map(len, groups)), usable_groups=sum(usable(g) for g in groups),
        conflicting_groups=sum(conflicting(g) for g in groups))
    return groups, report, rows


_REGISTERED: dict[Any, dict[Pair, np.ndarray]] = {}


def registered_pairs(images: dict[str, np.ndarray]) -> dict[Pair, np.ndarray]:
    """``register_all(images)``, cached for the last set of frames; the result is shared: do not modify it."""
    reg = register_all
    key = tuple((f, images[f].shape,
                 hashlib.blake2b(np.ascontiguousarray(images[f]).tobytes(), digest_size=16).hexdigest())
                for f in sorted(images))
    if key not in _REGISTERED:
        _REGISTERED.clear()
        _REGISTERED[key] = reg(images)
    return _REGISTERED[key]


def site_identity(
    view: Path, state: dict[str, list[dict[str, Any]]], student_testing: Path, ir_geometry: Path
) -> tuple[list[list[View]], dict[str, Any]]:
    """Sorted identity groups of all views of the pseudo-colour IR frames of ``state``, and a report."""
    started = time.time()
    view = Path(view)
    key_of = dict(common_tracks.ir_frames(state))
    frames = sorted(f for f, k in key_of.items() if palette.is_pseudo_colour(view / k))
    if len(frames) < 2:
        return [], dict(frames=len(frames), groups=0, seconds=0.0)
    images = {f: common_tracks.image_luma(str(view / key_of[f])) for f in frames}
    shapes = {f: images[f].shape for f in frames}
    polys = {f: [np.asarray(o['points'], float).reshape(-1, 2) for o in state[key_of[f]]] for f in frames}
    if not Path(student_testing).is_file():
        raise ValueError(f'The site identity reads the stored probabilities of the students ({student_testing}), '
                         'which the IR test-time co-training of the same run writes')
    stored = json.loads(Path(student_testing).read_text(encoding='utf-8'))
    instances = yolo.instances(Path(ir_geometry), 'IR')
    if stored.get('instance_ids') != [r['instance_id'] for r in instances]:
        raise ValueError(f'The students of {student_testing} did not score the instances of {ir_geometry}')
    logit = student_logits(polys, {f: Path(key_of[f]).stem for f in frames}, instances,
                           np.asarray(stored['probabilities'], float))
    fitted = palette.Palette.fit(palette.frame_paths((view / key_of[frames[0]]).parent))
    contrast = {}
    for f in frames:
        with Image.open(view / key_of[f]) as image:
            idx = fitted.index(np.asarray(image.convert('RGB'))).astype(np.float32)
        contrast[f] = peak_contrast(idx, polys[f])
    t = time.time()
    H = registered_pairs(images)
    registered = time.time() - t
    groups, report, _ = identity_from_state(frames, polys, shapes, H, logit, contrast)
    groups = sorted((sorted(g) for g in groups), key=lambda g: g[0])
    report.update(registration_seconds=round(registered, 1), seconds=round(time.time() - started, 1))
    return groups, report
