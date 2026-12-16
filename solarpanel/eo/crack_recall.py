"""Crack identity recall: flags unflagged EO views whose surface marks match a cluster of anchor crack views.
Model: mark maps (rectified, high-passed module images without the cell grid) compared by normalised cross-correlation,
with the views of other modules in the same frames as the null."""
from __future__ import annotations

import collections
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

import cv2
import numpy as np

from solarpanel import reasons
from solarpanel.common.data import ANOMALY, PARTNER, image_path
from solarpanel.common.paths import make_bert_scorer
from solarpanel.geometry import polygons
from solarpanel.geometry.polygons import Ring, intersection_area


W, H = 120, 200  # rectified module size (px): W along the short side, H along the long side
BACKGROUND = 2.5  # sigma (px) of the Gaussian background subtracted from the rectified module
POLISH = 3
PEAK = 1.0  # log1p-magnitude above the 5 x 5 spectral median that marks a periodic peak (zeroed)
SHIFT = 4  # px: templates lose this margin per side and are matched at every shift up to it
BORDER = (0.08, 0.06)  # fraction of W and of H cut from each side (module rim and edge shadows)
ANCHOR_PBAR = 0.5
N_TEMPLATE = 5
SCALE_TOLERANCE = 0.15  # a view (frame) is at a scale when its (median) short side is within this fraction of it
FWER = 0.05
PAIR_FRAMES = 60
PAIR_SEED = 1
SCALE_GAP = 1.5
WORKERS = 20
MATCH_IOU = 0.5
REPORT = 'crack_identity_recall.json'


@lru_cache(maxsize=64)
def _luma(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def corners(points) -> np.ndarray:
    """(4, 2) corners, clockwise in image coordinates, starting with the short side nearer the image top."""
    q = polygons.quad_fit(points)
    if q is None:
        q = cv2.boxPoints(cv2.minAreaRect(np.asarray(points, np.float32)))
    q = np.asarray(q, float)
    x, y = q[:, 0], q[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        q = q[::-1]
    edges = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    if edges[0] + edges[2] > edges[1] + edges[3]:
        q = np.roll(q, -1, 0)
    if (q[0, 1] + q[1, 1]) > (q[2, 1] + q[3, 1]):
        q = np.roll(q, 2, 0)
    return q


def rectify(path: str, points) -> np.ndarray:
    """(H, W) float32 gray image of the module warped so that ``corners`` meet the image corners (2x supersampled)."""
    g = _luma(path)
    q = corners(points).astype(np.float32)
    dst = np.float32([[0, 0], [2 * W - 1, 0], [2 * W - 1, 2 * H - 1], [0, 2 * H - 1]])
    big = cv2.warpPerspective(g, cv2.getPerspectiveTransform(q, dst), (2 * W, 2 * H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)


def _remove_periodic(m: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(m)
    log_mag = np.fft.fftshift(np.log1p(np.abs(f)))
    peaks = np.fft.ifftshift(log_mag - cv2.medianBlur(log_mag.astype(np.float32), 5) > PEAK)
    peaks[0, 0] = False
    f[peaks] = 0
    return np.real(np.fft.ifft2(f)).astype(np.float32)


def marks(path: str, points) -> np.ndarray:
    """Mark map of one view: robust z-scores (float32, clipped to +-10) of the high-passed rectified module."""
    r = rectify(path, points)
    hp = r - cv2.GaussianBlur(r, (0, 0), BACKGROUND)
    bx, by = int(BORDER[0] * W), int(BORDER[1] * H)
    m = hp[by:H - by, bx:W - bx].copy()
    for _ in range(POLISH):  # median polish: the cell grid is a row profile plus a column profile
        m -= np.median(m, axis=1, keepdims=True)
        m -= np.median(m, axis=0, keepdims=True)
    m = cv2.medianBlur(_remove_periodic(m), 3)
    med = float(np.median(m))
    mad = float(np.median(np.abs(m - med))) * 1.4826 + 1e-3
    return np.clip((m - med) / mad, -10, 10).astype(np.float32)


def _frame_marks(job):
    path, items = job
    return [(k, marks(path, points).astype(np.float16)) for k, points in items]


def mark_maps(records: Sequence[dict[str, Any]], *, workers: int = 16) -> np.ndarray:
    jobs: dict[str, list] = {}
    for k, r in enumerate(records):
        jobs.setdefault(str(r['image_path']), []).append((k, r['points']))
    out = np.zeros((len(records), H - 2 * int(BORDER[1] * H), W - 2 * int(BORDER[0] * W)), np.float16)
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(_frame_marks, jobs.items(), chunksize=4):
            for k, m in result:
                out[k] = m
    return out


def scores(candidates: np.ndarray, templates: np.ndarray, chunk: int = 256, device: str | None = None) -> np.ndarray:
    """(N, K) normalised cross-correlation of candidates with templates, best over shifts and 0/180-degree rotations."""
    import torch
    import torch.nn.functional as F

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    with torch.no_grad():
        t = torch.from_numpy(np.asarray(templates, np.float32))[:, None, SHIFT:-SHIFT, SHIFT:-SHIFT].to(device)
        t = t - t.mean(dim=(2, 3), keepdim=True)
        tnorm = t.flatten(1).norm(dim=1).clamp_min(1e-6)
        kh, kw = t.shape[2:]
        ones = torch.ones(1, 1, kh, kw, device=device)
        out = []
        for i in range(0, len(candidates), chunk):
            c = torch.from_numpy(np.asarray(candidates[i:i + chunk], np.float32))[:, None].to(device)
            best = None
            for image in (c, torch.flip(c, dims=(2, 3))):
                num = F.conv2d(image, t)  # t is zero-mean, so the candidate's mean drops out of the numerator
                s1, s2 = F.conv2d(image, ones), F.conv2d(image * image, ones)
                r = num / ((s2 - s1 * s1 / (kh * kw)).clamp_min(1e-6).sqrt() * tnorm[None, :, None, None])
                r = r.flatten(2).max(2).values
                best = r if best is None else torch.maximum(best, r)
            out.append(best.cpu())
        return torch.cat(out).numpy()


def parameters() -> dict[str, Any]:
    return dict(anchor_pbar=ANCHOR_PBAR, template=N_TEMPLATE, scale_tolerance=SCALE_TOLERANCE, fwer=FWER,
                pair_frames=PAIR_FRAMES,
                pair_seed=PAIR_SEED, scale_gap=SCALE_GAP)


def module_table(view: Path, sub: dict) -> list[dict]:
    """One dict per EO object of ``sub``, in key order; ``short`` is ``polygons.module_short_side`` (px)."""
    modules = []
    for key, objects in sorted(sub.items()):
        if '/EO/' not in key:
            continue
        stem = Path(key).stem
        for k, o in enumerate(objects):
            modules.append(dict(mid=f'{stem}:{k}', key=key, image=stem, k=k, label=o['label'], points=o['points'],
                                short=polygons.module_short_side(o['points']), image_path=str(Path(view) / key)))
    return modules


def ring_iou(a: Ring, b: Ring) -> float:
    inter = intersection_area(a, b)
    return inter / (a.area + b.area - inter) if inter > 0 else 0.0


def crack_probabilities(view: Path, sub: dict, predictions: list[dict]) -> dict[str, float]:
    """``mid`` -> mean crack probability of every ``crack`` object of ``sub``, from the crack row of largest IoU."""
    rows: dict[str, list[dict]] = {}
    for row in predictions:
        if row['modality'] == 'EO' and row['label'] == ANOMALY['EO']:
            rows.setdefault(Path(image_path(Path(view) / 'test' / 'EO/image', str(row['image_id']))).stem,
                            []).append(row)
    out = {}
    for key, objects in sorted(sub.items()):
        if '/EO/' not in key:
            continue
        stem = Path(key).stem
        for k, o in enumerate(objects):
            if o['label'] != ANOMALY['EO']:
                continue
            ring = Ring(o['points'])
            best, row = max(((ring_iou(ring, Ring(r['points'])), r) for r in rows.get(stem, [])), key=lambda x: x[0],
                            default=(0.0, None))
            if best <= MATCH_IOU:
                raise KeyError(f'flagged crack view without a crack prediction: {stem}:{k}')
            probabilities = row['state_probabilities']
            out[f'{stem}:{k}'] = sum(probabilities) / len(probabilities)
    return out


class Rule:
    """Identity rule over the EO ``modules`` (``module_table`` rows); the methods refer to modules by index."""

    def __init__(self, modules: list[dict], pbar: dict[str, float]):
        self.M, self.pbar = modules, pbar
        self.maps = mark_maps(modules, workers=WORKERS)
        self.by_image = collections.defaultdict(list)
        for i, m in enumerate(modules):
            self.by_image[m['image']].append(i)
        self.frame_scale = {f: float(np.median([modules[j]['short'] for j in ids])) for f, ids in self.by_image.items()}

    def scores(self, candidates, templates) -> np.ndarray:
        return scores(np.asarray(self.maps[candidates], np.float32), np.asarray(self.maps[templates], np.float32),
                      device='cpu')

    def support(self, candidates, template) -> np.ndarray:
        """Per candidate: mean score over the ``template`` views other than the candidate itself."""
        s = self.scores(candidates, template)
        for r, i in enumerate(candidates):
            for k, a in enumerate(template):
                if a == i:
                    s[r, k] = np.nan
        return np.nanmean(s, axis=1)

    def anchors(self) -> list[int]:
        out = []
        for i, m in enumerate(self.M):
            if m['label'] == ANOMALY['EO']:
                if m['mid'] not in self.pbar:
                    raise KeyError(f"flagged crack view without evidence: {m['mid']}")
                if self.pbar[m['mid']] >= ANCHOR_PBAR:
                    out.append(i)
        return out

    def pair_threshold(self, anchors: list[int]) -> tuple[float, list[dict]]:
        """(pair threshold, summary per scale group); null pairs: two views of one frame, so two different modules."""
        shorts = sorted(self.M[i]['short'] for i in anchors)
        groups = [[shorts[0]]]
        for s in shorts[1:]:
            if s > groups[-1][-1] * SCALE_GAP:
                groups.append([])
            groups[-1].append(s)
        rng = np.random.default_rng(PAIR_SEED)
        out, theta = [], 0.0
        for g in groups:
            centre = float(np.median(g))
            frames = [f for f in self.by_image if abs(self.frame_scale[f] - centre) < SCALE_TOLERANCE * centre]
            rng.shuffle(frames)
            values = []
            for f in frames[:PAIR_FRAMES]:
                ids = self.by_image[f]
                if len(ids) < 4:
                    continue
                p = self.scores(ids, ids)
                values.append(((p + p.T) / 2)[np.triu_indices(len(ids), 1)])
            values = np.concatenate(values)
            q = float(np.quantile(values, 0.99))
            theta = max(theta, q)
            out.append(dict(scale=centre, frames=len(frames), pairs=int(len(values)), p99=q, max=float(values.max())))
        return theta, out

    def clusters(self, anchors: list[int]) -> tuple[list[list[int]], float, list[dict]]:
        """(anchor clusters joined by symmetric scores above the pair threshold, largest first; threshold; its null)."""
        theta, pair_null = self.pair_threshold(anchors)
        p = self.scores(anchors, anchors)
        p = (p + p.T) / 2
        parent = list(range(len(anchors)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a in range(len(anchors)):
            for b in range(a + 1, len(anchors)):
                if p[a, b] > theta:
                    parent[find(a)] = find(b)
        groups = collections.defaultdict(list)
        for a in range(len(anchors)):
            groups[find(a)].append(anchors[a])
        clusters = sorted(groups.values(), key=lambda v: (-len(v), self.M[v[0]]['mid']))
        return clusters, theta, pair_null

    def analyse(self, cluster: list[int]) -> dict:
        """Report dict of one anchor cluster, with the views to add in ``adds`` when its texture gate passes."""
        M = self.M
        median_all = float(np.median([M[i]['short'] for i in cluster]))
        matched = [i for i in cluster if abs(M[i]['short'] - median_all) <= SCALE_TOLERANCE * median_all]
        info = dict(cluster_anchors=[M[i]['mid'] for i in cluster], matched_anchors=[M[i]['mid'] for i in matched],
                    adds=[])
        if len(matched) < N_TEMPLATE + 1:
            info['skipped'] = 'fewer scale-matched anchors than the template needs'
            return info
        template = sorted(matched, key=lambda i: (-self.pbar[M[i]['mid']], M[i]['mid']))[:N_TEMPLATE]
        median = float(np.median([M[i]['short'] for i in matched]))
        members = set(matched)
        frames = sorted({M[i]['image'] for i in matched})
        null_ids = [j for f in frames for j in self.by_image[f] if j not in members and M[j]['label'] != ANOMALY['EO']]
        null = self.support(null_ids, template)
        mean, sd, top = float(null.mean()), float(null.std()), float(null.max())
        loo = self.support(template, template)
        info.update(template=[M[i]['mid'] for i in template], median_short=median, null_n=len(null_ids), null_mean=mean,
                    null_sd=sd,
                    null_max=top, template_loo=[float(v) for v in loo], template_loo_min=float(loo.min()),
                    texture_gate=bool(loo.min() > top))
        if not info['texture_gate']:
            return info
        scan = [j for j, m in enumerate(M) if m['label'] != ANOMALY['EO']
                and abs(m['short'] - median) <= SCALE_TOLERANCE * median]
        flagged = {i for i, m in enumerate(M) if m['label'] == ANOMALY['EO']
                   and abs(m['short'] - median) <= SCALE_TOLERANCE * median}
        flagged |= members
        blocked_frames = {M[i]['image'] for i in flagged}
        z = NormalDist().inv_cdf(1 - FWER / len(scan))
        thresholds = {'bonferroni_gaussian': mean + z * sd, 'null_max': top, 'null_max_plus_2sd': top + 2 * sd}
        threshold = max(thresholds.values())
        support = self.support(scan, template)
        order = np.argsort(-support)
        adds, excluded, rest = [], [], []
        for k in order:
            j = scan[k]
            if support[k] <= threshold:
                rest.append(dict(mid=M[j]['mid'], support=float(support[k])))
            elif M[j]['image'] in blocked_frames:
                excluded.append(dict(mid=M[j]['mid'], support=float(support[k])))
            else:
                adds.append(dict(mid=M[j]['mid'], index=j, support=float(support[k]), short=M[j]['short']))
        info.update(n_scan=len(scan), z=z, thresholds=thresholds, threshold=threshold, adds=adds,
                    excluded_same_frame=excluded,
                    next_below=rest[:3])
        return info


class StoredCentroids(dict):
    """Token-centroid cache of this run; a missing key raises KeyError instead of starting a GPU centroid search."""

    def __contains__(self, key):
        if not dict.__contains__(self, key):
            raise KeyError('token centroid not stored for these references')
        return True


def reason_model(view: Path, work: Path) -> reasons.MbrReasoner:
    """EO crack sentence model (BERTScore on CPU); needs ``work/text_centroids.json`` from ``reasons.add_reasons``."""
    records = [r for r in reasons.training_anomalies(Path(view)) if r['modality'] == 'EO']
    scorer = reasons.PairScorer(make_bert_scorer(batch_size=128, device='cpu'))
    cache = StoredCentroids(json.loads((Path(work) / 'text_centroids.json').read_text(encoding='utf-8')))
    return reasons.MbrReasoner(scorer.backend, scorer, {'EO': None, 'IR': None}).fit(records, cache)


def partner_flag(sub: dict, key: str) -> bool:
    """Whether the IR frame paired with EO ``key`` holds a ``hotspot``."""
    ir = key.replace('/EO/', '/IR/')
    return any(o['label'] == ANOMALY[PARTNER['EO']] for o in sub.get(ir, []))


def unexpected_changes(sub: dict, out: dict, changed: set[str]) -> tuple[list[dict], list[dict]]:
    """(diff, unexpected): the differences between ``sub`` and ``out``, and among them every key-level change and
    every object change with moved points or a ``mid`` not in ``changed``."""
    diff = []
    for key in sorted(set(sub) | set(out)):
        a, b = sub.get(key), out.get(key)
        if a is None or b is None or len(a) != len(b):
            diff.append(dict(key=key, change='objects'))
            continue
        for k, (x, y) in enumerate(zip(a, b)):
            if x != y:
                diff.append(dict(mid=f'{Path(key).stem}:{k}', key=key, index=k, label=[x['label'], y['label']],
                                 points_equal=x['points'] == y['points'], reason=[x.get('reason'), y.get('reason')]))
    unexpected = [d for d in diff if d.get('mid') not in changed or not d['points_equal']]
    return diff, unexpected


def write_report(work: Path, report: dict) -> Path:
    path = Path(work) / REPORT
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return path


def apply(view: Path, work: Path, sub: dict, predictions: list[dict]) -> tuple[dict, dict]:
    """(copy of ``sub`` with the recalled cracks and their sentences, report); raises ValueError on any other change."""
    modules = module_table(view, sub)
    rule = Rule(modules, crack_probabilities(view, sub, predictions))
    anchors = rule.anchors()
    clusters, theta_pair, pair_null = rule.clusters(anchors) if anchors else ([], None, [])
    analyses = [rule.analyse(c) for c in clusters if len(c) >= N_TEMPLATE + 1]
    adds = {}
    for a in analyses:
        for add in a['adds']:
            adds[add['index']] = add
    model = reason_model(view, work) if adds else None
    out = copy.deepcopy(sub)
    added = []
    for j in sorted(adds):
        m = modules[j]
        flag = partner_flag(sub, m['key'])
        reason = model.predict([dict(modality='EO', partner_flag=flag, descriptor=None)])[0]
        obj = out[m['key']][m['k']]
        obj['label'] = ANOMALY['EO']
        obj['reason'] = reason
        added.append(dict(mid=m['mid'], key=m['key'], index=m['k'], support=adds[j]['support'], partner_ir_anomaly=flag,
                          reason=reason))
    diff, unexpected = unexpected_changes(sub, out, {x['mid'] for x in added})
    report = dict(
        sources=dict(pbar='mean of the crop classifiers\' crack probabilities '
                           '(state_probabilities) in predictions.jsonl',
                     centroids=str(Path(work) / 'text_centroids.json')),
        parameters=parameters(), eo_modules=len(modules),
        flagged_cracks=sum(m['label'] == ANOMALY['EO'] for m in modules), anchors=len(anchors),
        pair_threshold=theta_pair, pair_null=pair_null, clusters=analyses, added=added,
        diff=dict(changed_objects=len(diff), items=diff, unexpected=unexpected))
    if unexpected:
        raise ValueError(f'Crack identity recall changed more than the added objects: {unexpected}')
    return out, report
