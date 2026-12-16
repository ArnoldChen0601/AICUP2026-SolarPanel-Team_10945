"""Relabel IR ``solar_panel`` views as ``hotspot`` by track completion and a gray-frame local-peak model.

Tracks at least half ``hotspot`` are completed; in gray frames a logistic regression on seven local-peak features
(``assets/hotspot_local_peak.json``) flags modules whose track-median logit reaches ``TAU``.
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from solarpanel import reasons
from solarpanel.common import palette, tracks as common_tracks
from solarpanel.common.data import luma
from solarpanel.ir import state as ir_state


ASSET = Path(__file__).resolve().parents[1] / 'assets' / 'hotspot_local_peak.json'
TAU = 0.5  # threshold on the track-median local-peak logit (a logit, not a probability)
NEIGHBOUR_K = 8
MAX_PER_IMAGE, MAX_PER_TRACK = 2, 3  # at most this many local-peak relabels per frame and per track in ``plan``
EXCLUDED_FLIGHTS = ('G07', 'G10')  # gray frames resembling these Training flight groups get no local-peak relabel
# Training flight groups in four folds. scripts/fit_hotspot_local_peak.py builds module tracks within each fold; the
# order settles distance ties in flight_like_frames and fixes the refit's sample order.
FLIGHT_FOLDS = {'Fa': ['G04', 'G07', 'G10'], 'Fb': ['G02', 'G05', 'G06'], 'Fc': ['G03', 'G01', 'G08'],
                'Fd': ['G09', 'G11', 'G12']}


def track_completion(view: Path, built: dict[str, list[dict[str, Any]]], skip: set[tuple[str, int]] | None = None,
                     tracks: tuple[list, list] | None = None) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """Sorted ``(key, object index)`` of the ``solar_panel`` views completing pseudo-colour tracks, and a report."""
    clean, ambiguous = common_tracks.fc_tracks(view, built) if tracks is None else tracks
    key_of = {f: k for f, k in common_tracks.ir_frames(built)}
    chosen, skipped = [], []
    flagged_tracks = completed_tracks = 0
    for t in clean:
        flags = [built[key_of[f]][i]['label'] == 'hotspot' for f, i in t]
        n, k = len(t), sum(flags)
        if k == 0:
            continue
        flagged_tracks += 1
        if 0.5 <= k / n < 1:
            completed_tracks += 1
            for (f, i), h in zip(t, flags):
                if not h:
                    (skipped if skip is not None and (key_of[f], int(i)) in skip
                     else chosen).append((key_of[f], int(i)))
    report = dict(clean_tracks=len(clean), ambiguous_groups=len(ambiguous), flagged_tracks=flagged_tracks,
                  completed_tracks=completed_tracks, views=len(chosen))
    if skip is not None:
        report['skipped'] = len(skipped)
    return sorted(chosen), report


def view_rejected(cotrain_report: Path,
                  instances: dict[str, list[str | None]]) -> tuple[set[tuple[str, int]], dict[str, Any]]:
    """Views ``(key, object index)`` that the whole-track rule would flag but the per-view rule of ``cotrain`` did not.

    Reads ``track_only_ids`` of the co-training report; ``instances[key]`` holds the instance id of each object.
    """
    report = json.loads(Path(cotrain_report).read_text(encoding='utf-8'))
    ids: set[str] = set()
    per_view = 0
    for encoding, item in sorted(report.get('domains', {}).items()):
        if not item.get('adapted') or item.get('decision_unit') != 'view':
            continue
        per_view += 1
        if 'track_only_ids' not in item:
            raise ValueError(
                f"{cotrain_report}: no 'track_only_ids' for the {encoding} encoding "
                f"({item.get('against_track_base', {}).get('error', 'no whole-track base in the report')}); "
                f'run the IR state stage again')
        ids.update(item['track_only_ids'])
    where = {i: (k, n) for k, found in instances.items() if '/IR/' in k for n, i in enumerate(found) if i is not None}
    views = {where[i] for i in ids if i in where}
    return views, dict(per_view_encodings=per_view, track_only_ids=len(ids), views=len(views),
                       unmapped=len(ids) - len(views))


def vertex_means(points_list):
    return np.array([np.mean(p, axis=0) for p in points_list])


def neighbours(points_list, k=NEIGHBOUR_K):
    c = vertex_means(points_list)
    out = []
    area = np.array([0.5 * abs(np.dot(np.array(p)[:, 0], np.roll(np.array(p)[:, 1], -1))
                               - np.dot(np.array(p)[:, 1], np.roll(np.array(p)[:, 0], -1)))
                     for p in points_list])
    for i in range(len(c)):
        d = np.linalg.norm(c - c[i], axis=1)
        d[d < 0.3 * np.sqrt(max(area[i], 1.0))] = np.inf
        idx = np.argsort(d)[:k]
        out.append([int(j) for j in idx if np.isfinite(d[j])])
    return out


def module_stats(gray, pts):
    """Intensity statistics of the pixels inside one polygon, or None below 10 pixels."""
    x0, y0 = np.floor(np.min(pts, 0)).astype(int) - 1
    x1, y1 = np.ceil(np.max(pts, 0)).astype(int) + 2
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, gray.shape[1]), min(y1, gray.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) - [x0, y0]).astype(np.int32)], 1)
    reg = gray[y0:y1, x0:x1]
    sm = cv2.blur(gray[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1], (3, 3))
    oy, ox = y0 - max(y0 - 1, 0), x0 - max(x0 - 1, 0)
    sm = sm[oy:oy + reg.shape[0], ox:ox + reg.shape[1]]
    v = reg[m > 0]
    if len(v) < 10:
        return None
    med = float(np.median(v))
    p99, p90 = np.percentile(v, [99, 90])
    s = max(1.4826 * float(np.median(np.abs(v - med))), 2.0)
    return dict(med=med, p99=float(p99), f1=float(p99 - med), f2=float(p99 - p90), f3=float(sm[m > 0].max() - med),
                f4=float((v > med + 3 * s).mean()))


def feats(gray, polys, nb):
    """Local-peak features (n, 7): ``f1``-``f4`` of ``module_stats``, then three against the neighbours ``nb``."""
    st = [module_stats(gray, np.array(p, float)) for p in polys]
    out = np.zeros((len(polys), 7))
    for i, s in enumerate(st):
        if s is None:
            continue
        ns = [st[j] for j in nb[i] if st[j] is not None]
        f5 = f6 = f7 = 0.0
        if len(ns) >= 3:
            nmed = np.median([n['med'] for n in ns])
            f5 = s['p99'] - nmed
            f6 = s['med'] - nmed
            f7 = s['f1'] - np.median([n['f1'] for n in ns])
        out[i] = [s['f1'], s['f2'], s['f3'], s['f4'], f5, f6, f7]
    return out


def transform(F):
    G = np.sign(F) * np.log1p(np.abs(F))
    G[:, 3] = np.log1p(100 * F[:, 3])
    return G


def load_model(path: Path = ASSET) -> dict[str, np.ndarray]:
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    return {k: np.asarray(raw[k], float) for k in ('mean', 'scale', 'coef', 'intercept')}


def logit(raw_features: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    """Logistic-regression logit on ``(transform(x) - mean) / scale``."""
    coef, scale, mean, intercept = model['coef'][0], model['scale'], model['mean'], model['intercept'][0]
    return transform(raw_features) @ (coef / scale) + (intercept - float((mean * coef / scale).sum()))


def frame_descriptor(areas) -> dict[str, Any]:
    return dict(nmod=len(areas), modsize=float(np.sqrt(np.median(areas))) if len(areas) else 0.0)


def _area(p) -> float:
    return 0.5 * abs(np.dot(np.array(p)[:, 0], np.roll(np.array(p)[:, 1], -1))
                     - np.dot(np.array(p)[:, 1], np.roll(np.array(p)[:, 0], -1)))


def _vector(d) -> np.ndarray:
    return np.array([np.log(max(d['modsize'], 1)), np.log(max(d['nmod'], 1))])


def training_flights(view: Path) -> tuple[np.ndarray, np.ndarray]:
    """Descriptor vectors and flight groups of the Training IR frames, computed from their annotations."""
    with open(Path(view) / 'supplement' / 'train_groups.csv', newline='', encoding='utf-8') as handle:
        group = {r['frame_id'].replace('train_', ''): r['group'] for r in csv.DictReader(handle)}
    vectors, names = [], []
    for fold in FLIGHT_FOLDS.values():
        for scene in sorted(s for s, g in group.items() if g in fold):
            records = ir_state._train_records(view, scene)
            area = [_area(r['points']) for r in records if len(r['points']) >= 3]
            vectors.append(_vector(frame_descriptor(area)))
            names.append(group[scene])
    return np.array(vectors), np.array(names)


def flight_like_frames(view: Path, test_vectors: dict[str, np.ndarray]) -> dict[str, tuple[str, bool]]:
    """Per frame: the nearest Training frame's flight group, and whether that distance is within the group's cut."""
    Xtr, gtr = training_flights(view)
    frames = list(test_vectors)
    Xte = np.array([test_vectors[f] for f in frames])
    allX = np.vstack([Xtr, Xte])
    mu, sd = allX.mean(0), allX.std(0) + 1e-9
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    cut = {}
    for g in sorted(set(gtr)):
        Z = Ztr[gtr == g]
        if len(Z) < 3:
            cut[g] = None
            continue
        D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
        np.fill_diagonal(D, np.inf)
        cut[g] = float(np.percentile(D.min(1), 90))
    out = {}
    for j, f in enumerate(frames):
        dd = np.linalg.norm(Ztr - Zte[j], axis=1)
        k = int(np.argmin(dd))
        g = str(gtr[k])
        out[f] = (g, bool(cut.get(g) is not None and dd[k] <= cut[g]))
    return out


def gray_scores(view: Path, built: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    """Local-peak reading of every object in the gray IR frames of ``built``; None when those frames hold no object.

    ``rows`` are ``(frame id, key, object index, label)``; ``tmed`` is the track-median logit (own logit if untracked).
    """
    model = load_model()
    view = Path(view)
    rows, raw, vectors = [], [], {}
    for f, k in common_tracks.ir_frames(built):
        path = view / k
        if palette.is_pseudo_colour(path):
            continue
        objs = built[k]
        rgb = np.asarray(Image.open(path).convert('RGB'))
        polys = [o['points'] for o in objs]
        raw.append(feats(luma(rgb).astype(np.float32), polys, neighbours(polys)))
        for i, o in enumerate(objs):
            rows.append((f, k, i, o['label']))
        areas = [_area(o['points']) for o in objs if o['label'] in ('solar_panel', 'hotspot') and len(o['points']) >= 3]
        vectors[f] = _vector(frame_descriptor(areas))
    if not rows:
        return None
    lg = logit(np.vstack(raw), model)
    track_rows = [dict(image_id=f, points=built[k][i]['points'], image_path=str(view / k)) for f, k, i, _ in rows]
    tracks = common_tracks.module_tracks(track_rows)
    track_of = {i: j for j, t in enumerate(tracks) for i in t}
    tmed = lg.copy()
    for t in tracks:
        tmed[t] = np.median(lg[t])
    like = flight_like_frames(view, vectors)
    excluded = np.array([like[f][1] and like[f][0] in EXCLUDED_FLIGHTS for f, *_ in rows])
    return dict(rows=rows, lg=lg, tracks=tracks, track_of=track_of, tmed=tmed, flag=tmed >= TAU, excluded=excluded)


def local_peak(view: Path, built: dict[str, list[dict[str, Any]]], *, caps: bool = True,
               scores: dict[str, Any] | None = None) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """Sorted ``(key, object index)`` of the gray ``solar_panel`` views to relabel, and a report."""
    scores = gray_scores(view, built) if scores is None else scores
    if scores is None:
        return [], dict(gray_modules=0, tracks=0, flagged=0, candidates=0, views=0)
    rows, tracks, track_of, tmed, flag, excluded = (
        scores[k] for k in ('rows', 'tracks', 'track_of', 'tmed', 'flag', 'excluded'))
    dep = np.array([label == 'hotspot' for *_, label in rows])
    candidates = [n for n in range(len(rows)) if flag[n] and not dep[n] and not excluded[n]]
    per_image, per_track, chosen, blocked = collections.Counter(), collections.Counter(), [], collections.Counter()
    for n in sorted(candidates, key=lambda n: (-tmed[n], (rows[n][0], rows[n][2]))):
        t = track_of.get(n, ('v', rows[n][0], rows[n][2]))
        if caps and per_image[rows[n][0]] >= MAX_PER_IMAGE:
            blocked['image cap'] += 1
            continue
        if caps and per_track[t] >= MAX_PER_TRACK:
            blocked['track cap'] += 1
            continue
        chosen.append((rows[n][1], rows[n][2]))
        per_image[rows[n][0]] += 1
        per_track[t] += 1
    return sorted(chosen), dict(gray_modules=len(rows), tracks=len(tracks), flagged=int(flag.sum()),
                                deployed=int(dep.sum()), candidates=len(candidates),
                                excluded_flight_like=int((flag & ~dep & excluded).sum()), blocked=dict(blocked),
                                views=len(chosen))


def plan(view: Path, built: dict[str, list[dict[str, Any]]], reasoner, *,
         skip: set[tuple[str, int]] | None = None,
         origin: dict[int, str] | None = None) -> tuple[dict[int, tuple[dict, dict]], dict[str, Any]]:
    """Relabelling plan ``{id(object): (object, replacement)}`` from track completion and the capped local-peak rule.

    ``origin``, if given, receives ``{id(replacement): 'T' or 'L'}`` for track completion or local peak.
    """
    report: dict[str, Any] = {}
    chosen: list[tuple[str, int]] = []
    kinds: dict[tuple[str, int], str] = {}
    tracks = common_tracks.fc_tracks(view, built)
    views, report['track_completion'] = track_completion(view, built, skip, tracks)
    chosen += views
    kinds.update({v: 'T' for v in views})
    views, report['local_peak'] = local_peak(view, built)
    chosen += views
    kinds.update({v: 'L' for v in views})
    if len(set(chosen)) != len(chosen):
        raise ValueError('the two relabelling rules chose the same object')
    for k, i in chosen:
        if built[k][i]['label'] != 'solar_panel':
            raise ValueError(f'relabelling of a non-solar_panel object: {k} {i}')
    if chosen and callable(reasoner):  # a factory is called only when a sentence is needed
        reasoner = reasoner()
    text = reasons.hotspot_sentences(view, built, chosen, reasoner) if chosen else {}
    # keyed by id(): box steps between plan and apply move objects within their lists; the plan holds every planned
    # object, so no other object can take its id
    out = {id(built[k][i]): (built[k][i], dict(label='hotspot', points=built[k][i]['points'], reason=text[(k, i)]))
           for k, i in chosen}
    if origin is not None:
        origin.update({id(out[id(built[k][i])][1]): kinds[(k, i)] for k, i in chosen})
    report['relabelled'] = len(chosen)
    return out, report


def apply(built: dict[str, list[dict[str, Any]]],
          replacements: dict[int, tuple[dict, dict]]) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Swap in the planned replacements, matching objects by identity; returns (new dict, number replaced)."""
    found = 0
    out = {}
    for k, objs in built.items():
        new = []
        for o in objs:
            r = replacements.get(id(o))
            if r is not None and r[0] is o:
                found += 1
                new.append(r[1])
            else:
                new.append(o)
        out[k] = new
    return out, found


def _replaced(state: dict[str, list[dict[str, Any]]],
              new: dict[tuple[str, int], dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out = dict(state)
    for k, i in new:
        if out[k] is state[k]:
            out[k] = list(state[k])
    for (k, i), o in new.items():
        out[k][i] = o
    return out


def final_geometry(view: Path, built: dict[str, list[dict[str, Any]]], reasoner, *,
                   rule_l: frozenset[int] | set[int] = frozenset()
                   ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Re-read the gray IR frames on the final polygons; returns (state, report), ``built`` unchanged.

    ``rule_l`` holds the ids of the local-peak relabels of ``plan``, the only relabels this step may withdraw.
    """
    report: dict[str, Any] = {}
    scores = gray_scores(view, built)
    if scores is None:
        return built, report
    rows, tracks, tmed = scores['rows'], scores['tracks'], scores['tmed']
    state = built
    holder = [reasoner]

    def writer():
        if callable(holder[0]):
            holder[0] = holder[0]()
        return holder[0]

    def hot(k, i):
        return state[k][i]['label'] == 'hotspot'

    chosen, report['local_peak'] = local_peak(view, state, caps=False, scores=scores)
    text = reasons.hotspot_sentences(view, state, chosen, writer()) if chosen else {}
    state = _replaced(state, {(k, i): dict(label='hotspot', points=state[k][i]['points'], reason=text[(k, i)])
                              for k, i in chosen})
    completed: set[int] = set()
    chosen = []
    partial = 0
    for t in tracks:
        flags = [hot(rows[n][1], rows[n][2]) for n in t]
        k = sum(flags)
        if k == 0 or k == len(t):
            continue
        partial += 1
        if k / len(t) >= 0.5:
            completed.update(t)
            chosen += [(rows[n][1], rows[n][2]) for n, h in zip(t, flags) if not h]
    chosen = sorted(chosen)
    for k, i in chosen:
        if state[k][i]['label'] != 'solar_panel':
            raise ValueError(f'completion of a non-solar_panel object: {k} {i}')
    text = reasons.hotspot_sentences(view, state, chosen, writer()) if chosen else {}
    withdrawn = []
    where = {id(built[k][i]): n for n, (f, k, i, _) in enumerate(rows)}
    for ident in sorted(rule_l, key=lambda x: where.get(x, -1)):
        n = where.get(ident)
        if n is not None and tmed[n] < TAU and n not in completed:
            withdrawn.append((rows[n][1], rows[n][2]))
    replaced = {(k, i): dict(label='hotspot', points=state[k][i]['points'], reason=text[(k, i)]) for k, i in chosen}
    replaced.update({(k, i): dict(label='solar_panel', points=state[k][i]['points']) for k, i in withdrawn})
    state = _replaced(state, replaced)
    report['consistency'] = dict(partial_tracks=partial, completed=len(chosen), withdrawn=len(withdrawn))
    return state, report
