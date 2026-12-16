"""Crack site mosaic: recalls and withdraws cracks by registering the frames at each crack cluster's scale.
Frames are registered pairwise (SIFT, RANSAC homographies) and refined jointly; the views of one physical module share a
mosaic slot. Output: the submission with recalled and withdrawn cracks, and a report."""
from __future__ import annotations

import collections
import copy
import heapq
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from solarpanel.common.classifier import relative_scores
from solarpanel.common.data import ANOMALY, image_path, polygon_iou
from solarpanel.eo import crack_recall
from solarpanel.geometry import polygons
from solarpanel.geometry.polygons import Ring


MIN_INLIERS = 30
STRONG_INLIERS = 50
FEATURES = 3000
RATIO = 0.75
RANSAC_PIXELS = 4.0
# a warped module is valid when it is convex and its short side over the target frame's scale lies in this range
VALID_SCALE = (0.7, 1.4)
FRAME_WINDOW = (0.85, 1.245)  # a cluster registers the frames whose scale is in this range times its median short side
SOURCE_SCALE = crack_recall.SCALE_TOLERANCE
LAND_IOU = 0.5
VOTES_MIN = 2
VOTE_SHARE = 2 / 3
PITCH_LIMIT = 0.5  # a pair whose median residual exceeds this many module short sides contradicts the mosaic
SLOT_RADIUS = 0.35  # a view joins the nearest slot within this many short sides of the slot's first view
EDGE_SAMPLE = 60
FIT_SEED = 0
FIT_SCALE_PX = 4.0
FIT_MAX_EVALUATIONS = 200
# withdrawal candidates: flagged views whose pbar and relative score are both below these per-view crack thresholds
WITHDRAW_PBAR = 0.5
WITHDRAW_RELATIVE = 12.0
RELATIVE_MIN_MODULES = 8  # as state.RELATIVE_MIN_MODULES
SAME_SCALE = 0.3
WORKERS = 8  # forked processes for SIFT and registration; the results do not depend on their number
REPORT = 'crack_site_mosaic.json'

# frame -> (keypoint coordinates, descriptors), read by the forked ``_register_pair`` workers
_FEATURES: dict[str, Any] = {}


def parameters() -> dict[str, Any]:
    return dict(min_inliers=MIN_INLIERS, strong_inliers=STRONG_INLIERS, features=FEATURES, ratio=RATIO,
                ransac_pixels=RANSAC_PIXELS, valid_scale=list(VALID_SCALE), frame_window=list(FRAME_WINDOW),
                source_scale=SOURCE_SCALE, land_iou=LAND_IOU, votes_min=VOTES_MIN, vote_share=VOTE_SHARE,
                pitch_limit=PITCH_LIMIT, slot_radius=SLOT_RADIUS, edge_sample=EDGE_SAMPLE, fit_seed=FIT_SEED,
                fit_scale_px=FIT_SCALE_PX, withdraw_pbar=WITHDRAW_PBAR, withdraw_relative=WITHDRAW_RELATIVE,
                same_scale=SAME_SCALE)


def module_evidence(view: Path, sub: dict, predictions: list[dict]) -> list[dict]:
    """``crack_recall.module_table`` of ``sub`` with ``pbar`` (mean crack probability) and ``rel`` (relative score)
    from the EO prediction row of largest IoU; without an overlapping row ``pbar`` is 0.0 and ``rel`` None."""
    modules = crack_recall.module_table(view, sub)
    rows = [r for r in predictions if r['modality'] == 'EO']
    relative = relative_scores([str(r['image_id']) for r in rows], [r['state_probabilities'] for r in rows],
                               RELATIVE_MIN_MODULES)
    by_image: dict[str, list[tuple[dict, float, tuple]]] = {}
    for row, score in zip(rows, relative):
        stem = Path(image_path(Path(view) / 'test' / 'EO/image', str(row['image_id']))).stem
        p = np.asarray(row['points'], float)
        by_image.setdefault(stem, []).append((row, score, (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())))
    for m in modules:
        a = np.asarray(m['points'], float)
        box = (a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max())
        ring = Ring(m['points'])
        best, hit = 0.0, None
        for row, score, c in by_image.get(m['image'], []):
            if min(box[2], c[2]) <= max(box[0], c[0]) or min(box[3], c[3]) <= max(box[1], c[1]):
                continue
            iou = crack_recall.ring_iou(ring, Ring(row['points']))
            if iou > best:
                best, hit = iou, (row, score)
        probabilities = hit[0]['state_probabilities'] if hit else [0.0, 0.0, 0.0]
        m['pbar'] = float(np.mean(probabilities))
        m['rel'] = float(hit[1]) if hit else None
    return modules


def _luma(path: str) -> np.ndarray:
    return cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY))


def _features(path: str):
    keypoints, descriptors = cv2.SIFT_create(nfeatures=FEATURES).detectAndCompute(_luma(path), None)
    return np.float32([k.pt for k in keypoints]), descriptors


def _register_pair(job):
    a, b = job
    pa, da = _FEATURES[a]
    pb, db = _FEATURES[b]
    if da is None or db is None or len(pa) < 10 or len(pb) < 10:
        return None
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x for x, y in (p for p in matches if len(p) == 2) if x.distance < RATIO * y.distance]
    if len(good) < MIN_INLIERS:
        return None
    s = pa[[g.queryIdx for g in good]]
    t = pb[[g.trainIdx for g in good]]
    H, inlier = cv2.findHomography(s, t, cv2.RANSAC, RANSAC_PIXELS)
    if H is None or int(inlier.sum()) < MIN_INLIERS:
        return None
    inlier = inlier.ravel().astype(bool)
    return a, b, H, int(inlier.sum()), s[inlier], t[inlier]


def register_all(paths: dict[str, str]) -> dict[tuple[str, str], dict]:
    """{(a, b): dict(H, inliers, src, dst)} for every registered pair of frames a < b; ``H`` maps a to b."""
    keys = sorted(paths)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the forked workers must not use OpenCV's thread pool: after a fork it can deadlock
    try:
        with Pool(WORKERS) as pool:
            features = pool.map(_features, [paths[k] for k in keys], chunksize=2)
        _FEATURES.clear()
        _FEATURES.update(zip(keys, features))
        jobs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
        out = {}
        with Pool(WORKERS) as pool:  # forked after _FEATURES is filled, so the workers inherit it
            for r in pool.imap_unordered(_register_pair, jobs, chunksize=16):
                if r is not None:
                    a, b, H, n, s, t = r
                    out[(a, b)] = dict(H=H, inliers=n, src=s, dst=t)
    finally:
        _FEATURES.clear()
        cv2.setNumThreads(threads)
    return dict(sorted(out.items()))  # imap_unordered yields in completion order


class Site:
    """EO modules grouped by frame, each frame's scale (median module short side, px) and the frame registrations."""

    def __init__(self, view: Path, modules: list[dict], pairs: dict[tuple[str, str], dict]):
        self.view, self.M, self.pairs = Path(view), modules, pairs
        self.by_image: dict[str, list[dict]] = collections.defaultdict(list)
        for m in modules:
            self.by_image[m['image']].append(m)
        self.scale = {f: float(np.median([m['short'] for m in v])) for f, v in self.by_image.items()}
        self.directed: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        for (a, b), v in pairs.items():
            if abs(np.linalg.det(v['H'])) < 1e-6:
                continue
            self.directed[(a, b)] = (v['H'], v['inliers'])
            self.directed[(b, a)] = (np.linalg.inv(v['H']), v['inliers'])
        self.inliers: dict[str, dict[str, int]] = collections.defaultdict(dict)
        for (a, b), v in pairs.items():
            self.inliers[a][b] = self.inliers[b][a] = v['inliers']
        self._size: dict[str, tuple[int, int]] = {}

    def image_size(self, frame: str) -> tuple[int, int]:
        if frame not in self._size:
            with Image.open(self.by_image[frame][0]['image_path']) as im:
                self._size[frame] = im.size
        return self._size[frame]

    def land(self, points, H, frame: str):
        """(kind, ``mid`` of the best-overlapping module, IoU) of ``points`` warped by ``H`` into ``frame``; kind is
        ``invalid`` (not convex or off ``VALID_SCALE``), ``outside`` (centre off the frame), ``module`` or ``none``."""
        w = cv2.perspectiveTransform(np.asarray(points, np.float64)[None], H)[0]
        convex = cv2.isContourConvex(np.round(w).astype(np.int32)) if len(w) == 4 else True
        ratio = polygons.module_short_side(w.tolist()) / self.scale[frame]
        if not convex or not VALID_SCALE[0] <= ratio <= VALID_SCALE[1]:
            return 'invalid', None, 0.0
        centre = w.mean(0)
        width, height = self.image_size(frame)
        if not (0 <= centre[0] < width and 0 <= centre[1] < height):
            return 'outside', None, 0.0
        best = max(((polygon_iou(w, np.asarray(m['points'])), m['mid']) for m in self.by_image[frame]),
                   default=(0.0, None))
        return ('module' if best[0] >= LAND_IOU else 'none'), best[1], best[0]

    def votes(self, sources: list[dict]) -> dict[str, dict]:
        """Per frame registered with a source frame: dict(votes, mapped); ``votes`` counts the valid landings of
        ``sources`` by ``mid``, ``outside`` or ``none``, and ``mapped`` is the winning ``mid`` or None."""
        source_frames = {m['image'] for m in sources}
        frames = sorted({f for (a, f) in self.directed if a in source_frames})
        out = {}
        for f in frames:
            votes = collections.Counter()
            for m in sources:
                if (m['image'], f) not in self.directed or m['image'] == f:
                    continue
                kind, mid, _ = self.land(m['points'], self.directed[(m['image'], f)][0], f)
                if kind != 'invalid':
                    votes[mid if kind == 'module' else kind] += 1
            mapped = None
            if votes:
                top, count = votes.most_common(1)[0]
                if top not in ('outside', 'none') and count >= VOTES_MIN and count >= VOTE_SHARE * sum(votes.values()):
                    mapped = top
            out[f] = dict(votes=dict(votes), mapped=mapped)
        return out

    def mosaic(self, window: tuple[float, float], seed_module: dict) -> dict:
        """Mosaic of the frames in ``window`` connected to ``seed_module``'s frame, as a dict whose ``slot``
        lists the ``mid`` of the views in the seed's mosaic slot."""
        scale = self.scale
        frames = {f for f in self.by_image if window[0] <= scale[f] <= window[1]}

        def median_polygon(f):
            return np.asarray(sorted(self.by_image[f], key=lambda m: abs(m['short'] - scale[f]))[0]['points'],
                              np.float64)

        edges = {}
        for (a, b), v in sorted(self.pairs.items()):
            if a not in frames or b not in frames or v['inliers'] < MIN_INLIERS or abs(np.linalg.det(v['H'])) < 1e-6:
                continue
            w = cv2.perspectiveTransform(median_polygon(a)[None], v['H'])[0]
            if (not cv2.isContourConvex(np.round(w).astype(np.int32))
                or not VALID_SCALE[0] <= polygons.module_short_side(w.tolist()) / scale[b] <= VALID_SCALE[1]):
                continue
            edges[(a, b)] = v
        adjacent = collections.defaultdict(set)
        for a, b in edges:
            adjacent[a].add(b)
            adjacent[b].add(a)
        seed = seed_module['image']
        comp, stack = {seed}, [seed]
        while stack:
            x = stack.pop()
            for y in adjacent[x]:
                if y not in comp:
                    comp.add(y)
                    stack.append(y)
        comp = sorted(comp)
        E = {k: v for k, v in edges.items() if k[0] in comp and k[1] in comp}
        ref = max(comp, key=lambda f: len(adjacent[f]))
        G = {ref: np.eye(3)}  # G[f] maps frame f to ref; grown along a maximum-inlier spanning tree
        heap = [(-v['inliers'], a, b) for (a, b), v in E.items() if ref in (a, b)]
        heapq.heapify(heap)
        while heap and len(G) < len(comp):
            _, a, b = heapq.heappop(heap)
            if (a in G) == (b in G):
                continue
            Hab = E[(a, b)]['H']
            if a in G:
                G[b] = G[a] @ np.linalg.inv(Hab)
                new = b
            else:
                G[a] = G[b] @ Hab
                new = a
            for (p, q), v in E.items():
                if new in (p, q) and ((p in G) != (q in G)):
                    heapq.heappush(heap, (-v['inliers'], p, q))
        comp = sorted(G)
        index = {f: i for i, f in enumerate(comp)}
        rng = np.random.default_rng(FIT_SEED)
        obs = []
        for (a, b), v in E.items():
            k = len(v['src'])
            chosen = rng.choice(k, min(k, EDGE_SAMPLE), replace=False)
            for s, t in zip(v['src'][chosen], v['dst'][chosen]):
                obs.append((index[a], index[b], s, t))
        ia = np.array([o[0] for o in obs])
        ib = np.array([o[1] for o in obs])
        S = np.array([o[2] for o in obs], float)
        T = np.array([o[3] for o in obs], float)
        free = [f for f in comp if f != ref]
        fpos = {f: k for k, f in enumerate(free)}

        def unpack(x):
            Hs = np.zeros((len(comp), 3, 3))
            for f in comp:
                Hs[index[f]] = np.eye(3) if f == ref else np.append(x[8 * fpos[f]:8 * fpos[f] + 8], 1).reshape(3, 3)
            return Hs

        def project(Hs, i, pts):
            h = np.einsum('nij,nj->ni', Hs[i], np.c_[pts, np.ones(len(pts))])
            return h[:, :2] / h[:, 2:3]

        x0 = np.concatenate([(G[f] / G[f][2, 2]).ravel()[:8] for f in free]) if free else np.zeros(0)
        Gm = {ref: np.eye(3)}
        if free:
            def residual(x):
                Hs = unpack(x)
                return (project(Hs, ia, S) - project(Hs, ib, T)).ravel()

            J = lil_matrix((2 * len(obs), len(x0)), dtype=int)
            for r, (a, b) in enumerate(zip(ia, ib)):
                for fr in (a, b):
                    f = comp[fr]
                    if f != ref:
                        J[2 * r:2 * r + 2, 8 * fpos[f]:8 * fpos[f] + 8] = 1
            # expected size of the change of each free entry: linear (unitless), translation (px), perspective (1/px)
            x_scale = np.tile([1e-2, 1e-2, 10, 1e-2, 1e-2, 10, 1e-6, 1e-6], len(free))
            fit = least_squares(residual, x0, jac_sparsity=J, loss='soft_l1', f_scale=FIT_SCALE_PX, x_scale=x_scale,
                                max_nfev=FIT_MAX_EVALUATIONS)
            Hs = unpack(fit.x)
            Gm = {f: Hs[index[f]] for f in comp}
        residuals = []
        for (a, b), v in E.items():
            Hab = np.linalg.inv(Gm[b]) @ Gm[a]
            w = cv2.perspectiveTransform(v['src'][None].astype(np.float64), Hab)[0]
            pixels = float(np.median(np.linalg.norm(w - v['dst'], axis=1)))
            residuals.append(dict(a=a, b=b, inliers=v['inliers'], pitch=pixels / scale[b]))
        points = []
        for f in comp:
            for m in self.by_image[f]:
                c = cv2.perspectiveTransform(np.asarray(m['points'], np.float64)[None], Gm[f])[0]
                points.append((m, c.mean(0), polygons.module_short_side(c.tolist())))
        centres, radii, slot_of = [], [], {}
        for i in sorted(range(len(points)), key=lambda i: -points[i][0]['pbar']):
            m, c, s = points[i]
            k = None
            if centres:
                d = np.linalg.norm(np.array(centres) - c, axis=1)
                j = int(np.argmin(d))
                if d[j] < SLOT_RADIUS * radii[j]:
                    k = j
            if k is None:
                centres.append(c)
                radii.append(s)
                k = len(centres) - 1
            slot_of[m['mid']] = k
        slot = slot_of[seed_module['mid']]
        return dict(frames=len(frames), component=comp, edges=len(E), residuals=residuals,
                    edges_over_limit=[e for e in residuals if e['pitch'] > PITCH_LIMIT],
                    slot=[m['mid'] for m, _, _ in points if slot_of[m['mid']] == slot])


def _clusters(modules: list[dict]) -> list[dict]:
    flagged = {m['mid']: m['pbar'] for m in modules if m['label'] == ANOMALY['EO']}
    rule = crack_recall.Rule(modules, flagged)
    anchors = rule.anchors()
    clusters = rule.clusters(anchors)[0] if anchors else []
    out = []
    for cluster in clusters:
        if len(cluster) < crack_recall.N_TEMPLATE + 1:
            continue
        info = rule.analyse(cluster)
        if not info.get('texture_gate'):
            continue
        index = {m['mid']: i for i, m in enumerate(modules)}
        template = [index[mid] for mid in info['template']]
        support = rule.support(list(range(len(modules))), template)
        out.append(dict(median=info['median_short'], null_max=info['null_max'], template=info['template'],
                        support=support))
    return out


def decide(view: Path, modules: list[dict], clusters: list[dict]) -> dict:
    """Recalled and withdrawn views of the texture-gated ``clusters``, with their evidence, as a report dict."""
    M = modules
    index = {m['mid']: i for i, m in enumerate(M)}
    shorts = collections.defaultdict(list)
    paths = {}
    for m in M:
        shorts[m['image']].append(m['short'])
        paths.setdefault(m['image'], m['image_path'])
    scales = {f: float(np.median(v)) for f, v in sorted(shorts.items())}
    for c in clusters:
        c['window'] = (FRAME_WINDOW[0] * c['median'], FRAME_WINDOW[1] * c['median'])
    frames = sorted(f for f, s in scales.items() if any(c['window'][0] <= s <= c['window'][1] for c in clusters))
    pairs = register_all({f: paths[f] for f in frames}) if frames else {}
    site = Site(view, M, pairs)
    recalled, withdrawn, considered, info = [], [], [], []
    for c in clusters:
        sup = c['support']
        near = [m for m in M if m['label'] == ANOMALY['EO']
                and abs(m['short'] - c['median']) <= SOURCE_SCALE * c['median']]
        sources = [m for m in near if sup[index[m['mid']]] > c['null_max']]
        entry = dict(median_short=c['median'], null_max=c['null_max'], template=c['template'],
                     sources=[m['mid'] for m in sources],
                     frames_registered=sum(c['window'][0] <= scales[f] <= c['window'][1] for f in scales))
        info.append(entry)
        if not sources:
            continue
        seed = max(sources, key=lambda m: (m['pbar'], m['mid']))
        voting = site.votes(sources)
        mosaic = site.mosaic(c['window'], seed)
        entry.update(seed=seed['mid'],
                     mosaic=dict(frames=len(mosaic['component']), edges=mosaic['edges'],
                                 edges_over_limit=len(mosaic['edges_over_limit']),
                                 max_pitch=max((e['pitch'] for e in mosaic['residuals']), default=None),
                                 slot=mosaic['slot']),
                     mapped=sorted(v['mapped'] for v in voting.values() if v['mapped']))
        if mosaic['edges_over_limit']:
            entry['recall'] = 'mosaic contradicted by its own edges: no recall'
        else:
            for mid in mosaic['slot']:
                m = M[index[mid]]
                if m['label'] != ANOMALY['EO'] and voting.get(m['image'], {}).get('mapped') == mid:
                    recalled.append(dict(mid=mid, cluster=c['median'], votes=voting[m['image']]['votes'],
                                         support=float(sup[index[mid]]), pbar=m['pbar']))
    registered = set(frames)
    for m in M:
        if (m['label'] != ANOMALY['EO'] or m['rel'] is None or m['pbar'] >= WITHDRAW_PBAR
            or m['rel'] >= WITHDRAW_RELATIVE):
            continue
        own = [c for c in clusters if c['window'][0] <= m['short'] <= c['window'][1]]
        if not own:
            continue
        c = min(own, key=lambda k: abs(k['median'] - m['short']))
        sup = c['support']
        if m['image'] not in registered:
            considered.append(dict(mid=m['mid'], cluster=c['median'], withdraw=False, note='frame not registered'))
            continue
        marked = {o['image'] for o in M if o['label'] == ANOMALY['EO'] and o['mid'] != m['mid']
                  and abs(o['short'] - m['short']) < SAME_SCALE * m['short']
                  and sup[index[o['mid']]] > c['null_max']}
        links = {b: n for b, n in site.inliers[m['image']].items() if b in marked and n >= STRONG_INLIERS}
        row = dict(mid=m['mid'], cluster=c['median'], pbar=m['pbar'], rel=m['rel'], support=float(sup[index[m['mid']]]),
                   null_max=c['null_max'],
                   strong_links=links, withdraw=bool(not links and sup[index[m['mid']]] < c['null_max']))
        considered.append(row)
        if row['withdraw']:
            withdrawn.append(row)
    return dict(clusters=info, recalled=recalled, withdrawn=withdrawn, considered=considered,
                registered_frames=len(frames), registered_pairs=len(pairs))


def write_report(work: Path, report: dict) -> Path:
    path = Path(work) / REPORT
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return path


def apply(view: Path, work: Path, sub: dict, predictions: list[dict]) -> tuple[dict, dict]:
    """(copy of ``sub`` with the recalled views made ``crack`` and the withdrawn ones ``solar_panel``, report).
    Recalled views get a sentence, withdrawn ones lose theirs. Raises ValueError when any other object changes."""
    modules = module_evidence(view, sub, predictions)
    clusters = _clusters(modules)
    result = decide(view, modules, clusters)
    index = {m['mid']: m for m in modules}
    out = copy.deepcopy(sub)
    added, removed = [], []
    model = crack_recall.reason_model(view, work) if result['recalled'] else None
    for r in sorted(result['recalled'], key=lambda r: r['mid']):
        m = index[r['mid']]
        flag = crack_recall.partner_flag(sub, m['key'])
        reason = model.predict([dict(modality='EO', partner_flag=flag, descriptor=None)])[0]
        obj = out[m['key']][m['k']]
        obj['label'] = ANOMALY['EO']
        obj['reason'] = reason
        added.append(dict(mid=m['mid'], key=m['key'], index=m['k'], support=r['support'], votes=r['votes'],
                          partner_ir_anomaly=flag, reason=reason))
    for r in sorted(result['withdrawn'], key=lambda r: r['mid']):
        m = index[r['mid']]
        obj = out[m['key']][m['k']]
        obj['label'] = 'solar_panel'
        obj.pop('reason', None)
        removed.append(dict(mid=m['mid'], key=m['key'], index=m['k'], support=r['support'], null_max=r['null_max'],
                            pbar=r['pbar'], rel=r['rel']))
    diff, unexpected = crack_recall.unexpected_changes(sub, out, {x['mid'] for x in added + removed})
    report = dict(parameters=parameters(), eo_modules=len(modules),
                  flagged_cracks=sum(m['label'] == ANOMALY['EO'] for m in modules), clusters=result['clusters'],
                  registered_frames=result['registered_frames'],
                  registered_pairs=result['registered_pairs'], added=added, withdrawn=removed,
                  withdrawal_candidates=result['considered'],
                  diff=dict(changed_objects=len(diff), items=diff, unexpected=unexpected))
    if unexpected:
        raise ValueError(f'Crack site mosaic changed more than the recalled and withdrawn objects: {unexpected}')
    return out, report
