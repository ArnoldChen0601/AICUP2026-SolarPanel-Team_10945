"""Detector-draw fusion: the extra seeds' polygons are clustered with the reference objects and vertex-averaged.

Each extra draw runs the per-frame geometry of ``refine``. A reference object keeps its label and reason; clusters
without a reference object are dropped; NMS follows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from solarpanel.common.data import image_path, write_text_atomic
from solarpanel.geometry import inner_edges, polygons as geometry_polygons, refine, yolo
from solarpanel.geometry.polygons import Ring, intersection_area


CLUSTER_IOU = 0.5  # a draw's polygon joins a cluster (one-to-one) when its IoU with the cluster's seed exceeds this
AVERAGE_IOU = 0.8  # members with IoU >= this to the anchor are averaged
NEW_LABEL = 'solar_panel'  # label of every extra-draw row and of a cluster without a reference member
MODALITIES = ('EO', 'IR')
DRAW_SEEDS = (20260921, 20260922, 20260923, 20260924)  # extra draws; with yolo.SEED, five detectors per modality


@dataclass
class Ensemble:
    """Extra draws of a run; ``selection`` (``ir.state.load_selection``) holds the small-module offsets IR needs."""
    seeds: Mapping[str, tuple[int, ...]]
    work: Path
    selection: Mapping[str, Any] | None = None
    details: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def draws(self, modality: str) -> list[tuple[int, Path]]:
        return [(seed, yolo.yolo_directory(self.work, modality, seed) / 'test_predictions.jsonl')
                for seed in self.seeds.get(modality, ())]

    def describe(self) -> dict[str, Any]:
        return {m: dict(seeds=list(self.seeds[m]), draws=len(self.seeds[m]) + 1) for m in MODALITIES}


def write_report(work: Path, ensemble: Ensemble, counts: Mapping[str, Any]) -> Path:
    path = Path(work) / 'ensemble.json'
    write_text_atomic(path, json.dumps(dict(options=ensemble.describe(),
                                            counts={k: v for k, v in counts.items() if k.startswith('ensemble_')},
                                            details=ensemble.details), ensure_ascii=False))
    return path


def ensure_draws(view: Path, work: Path, modality: str, seeds: Sequence[int]) -> list[Path]:
    """Train (or reuse) each seed's detector and predict the test split; return the predictions files."""
    return [yolo.geometry_for_view(view, work, modality, seed=seed) for seed in seeds]


def draw_rows(view: Path, modality: str, predictions: Path,
              selection: Mapping[str, Any] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Rows of one extra draw on the test split by image file name; polygons are built as for the reference rows."""
    image_dir = Path(view) / 'test' / modality / 'image'
    rows: dict[str, list[dict[str, Any]]] = {}
    if modality == 'IR' and selection is None:
        raise ValueError('The IR draws need the calibration of the reference draw (ir.state.load_selection)')
    for row in yolo.instances(predictions, modality):
        file = image_path(image_dir, row['image_id'])
        if modality == 'EO':
            points = geometry_polygons.module_polygon(row['points'], geometry_polygons.image_size(file))
        else:
            points = geometry_polygons.output_polygon({'points': row['points'], 'image_path': file}, selection)
        rows.setdefault(Path(file).name, []).append({
            'image_id': row['image_id'], 'modality': modality, 'instance_id': row['instance_id'],
            'score': float(row['score']), 'points': points, 'reason': None, 'label': NEW_LABEL})
    return rows


def iou_matrix(a: Sequence[Ring], b: Sequence[Ring]) -> np.ndarray:
    out = np.zeros((len(a), len(b)))
    if not len(a) or not len(b):
        return out
    a_lo, a_hi = np.array([r.lo for r in a]), np.array([r.hi for r in a])
    b_lo, b_hi = np.array([r.lo for r in b]), np.array([r.hi for r in b])
    near = np.all(np.minimum(a_hi[:, None], b_hi[None]) > np.maximum(a_lo[:, None], b_lo[None]), axis=2)
    for i, j in zip(*np.nonzero(near)):
        x = intersection_area(a[i], b[j])
        union = a[i].area + b[j].area - x
        if x > 0 and union > 0:
            out[i, j] = x / union
    return out


def orientation(points: np.ndarray) -> int:
    p = np.asarray(points, float)
    area = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    return int(np.sign(area))


def align_vertices(anchor: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    shifts = [np.roll(polygon, s, axis=0) for s in range(len(polygon))]
    return shifts[int(np.argmin([float(((v - anchor) ** 2).sum()) for v in shifts]))]


def average_polygon(anchor: np.ndarray, others: Sequence[np.ndarray]) -> np.ndarray | None:
    if not len(others):
        return None
    anchor = np.asarray(anchor, float)
    rings = [anchor, *(np.asarray(p, float) for p in others)]
    if (any(len(p) != 4 for p in rings) or orientation(anchor) == 0
            or any(orientation(p) != orientation(anchor) for p in rings[1:])):
        return None
    return np.mean([anchor, *(align_vertices(anchor, p) for p in rings[1:])], axis=0)


@dataclass
class Cluster:
    """One fused module; ``members`` are (draw, index) pairs, draw 0 being the reference."""
    members: list[tuple[int, int]]
    reference: int | None  # index of the draw-0 member, None without one
    anchor: tuple[int, int]
    participants: list[tuple[int, int]]
    points: np.ndarray  # decision polygon: the participants' vertex mean when ``changed``, else the anchor's
    changed: bool
    score: float
    label: str
    output_points: np.ndarray | None = None  # output polygon; equals ``points`` when ``fuse`` gets no ``outputs``
    output_fallback: bool = False  # decision polygons averaged, output polygons not: the anchor's output is used

    @property
    def votes(self) -> int:
        return len(self.members)


def fuse(draw_points: Sequence[Sequence[Any]], draw_scores: Sequence[Sequence[float]], reference_labels: Sequence[str],
         *, outputs: Sequence[Sequence[Any]] | None = None) -> list[Cluster]:
    """Cluster one frame's polygons over the draws (draw 0 is the reference) and average each cluster's participants."""
    draws = len(draw_points)
    polygons = [[np.asarray(p, float) for p in points] for points in draw_points]
    rings = [[Ring(p) for p in points] for points in polygons]
    members: list[list[tuple[int, int]]] = [[(0, i)] for i in range(len(rings[0]))]
    seeds: list[Ring] = list(rings[0])
    for d in range(1, draws):
        overlap = iou_matrix(rings[d], seeds)
        pairs = sorted(((float(overlap[j, c]), c, j) for j, c in zip(*np.nonzero(overlap > CLUSTER_IOU))),
                       key=lambda t: (-t[0], t[1], t[2]))
        used_clusters, used_polygons = set(), set()
        for _, c, j in pairs:
            if c in used_clusters or j in used_polygons:
                continue
            members[c].append((d, j))
            used_clusters.add(c)
            used_polygons.add(j)
        for j in range(len(rings[d])):
            if j not in used_polygons:
                members.append([(d, j)])
                seeds.append(rings[d][j])
    clusters = []
    for group in members:
        reference = group[0][1] if group[0][0] == 0 else None
        group_rings = [rings[d][i] for d, i in group]
        if reference is not None:
            anchor_position = 0
        elif len(group) == 1:
            anchor_position = 0
        else:
            pairwise = iou_matrix(group_rings, group_rings)
            np.fill_diagonal(pairwise, 0.0)
            anchor_position = int(np.argmax(pairwise.sum(axis=1) / (len(group) - 1)))
        anchor = group[anchor_position]
        to_anchor = iou_matrix(group_rings, [group_rings[anchor_position]])[:, 0]
        participants = [m for k, m in enumerate(group) if k == anchor_position or to_anchor[k] >= AVERAGE_IOU]
        others = [polygons[d][i] for d, i in participants if (d, i) != anchor]
        mean = average_polygon(polygons[anchor[0]][anchor[1]], others)
        label = reference_labels[reference] if reference is not None else NEW_LABEL
        points = polygons[anchor[0]][anchor[1]] if mean is None else mean
        output, fallback = points, False
        if outputs is not None:
            anchor_output = np.asarray(outputs[anchor[0]][anchor[1]], float)
            output = anchor_output
            if mean is not None:
                mean_output = average_polygon(anchor_output,
                                              [outputs[d][i] for d, i in participants if (d, i) != anchor])
                fallback = mean_output is None
                output = anchor_output if fallback else mean_output
        clusters.append(Cluster(members=group, reference=reference, anchor=anchor, participants=participants,
                                points=points, changed=mean is not None,
                                score=float(np.mean([draw_scores[d][i] for d, i in group])), label=label,
                                output_points=output, output_fallback=fallback))
    return clusters


def new_counts(draws: int) -> dict[str, Any]:
    return dict(draws=draws, images=0, reference_objects=0, retained=0, new_clusters_not_added=0, polygons_averaged=0,
                polygons_unchanged=0, fusion_dedup_removed=0, objects=0, reference_votes={}, new_cluster_votes={})


def fuse_image(reference_objects: Sequence[Mapping[str, Any]], reference_scores: Sequence[float],
               draws: Sequence[tuple[Sequence[Any], Sequence[float]]], *,
               modality: str, size: tuple[int, int],
               counts: dict[str, Any] | None = None, details: list[dict[str, Any]] | None = None, name: str = '',
               reference_ids: Sequence[str] | None = None,
               reference_decision: Sequence[Any] | None = None, output_labels: Sequence[str] | None = None,
               references: list[int] | None = None) -> list[dict[str, Any]]:
    """Fused objects of one frame, after NMS; each ``draws`` item is (output polygons, scores[, decision polygons])."""
    points = [[o['points'] for o in reference_objects]] + [list(d[0]) for d in draws]
    scores = [list(map(float, reference_scores))] + [list(map(float, d[1])) for d in draws]
    has_decision_polygons = reference_decision is not None
    decisions = ([list(reference_decision) if has_decision_polygons else points[0]]
                 + [list(d[2]) if len(d) > 2 else list(d[0]) for d in draws])
    clusters = fuse(decisions, scores, [o['label'] for o in reference_objects],
                    outputs=points if has_decision_polygons else None)
    counts = new_counts(len(points)) if counts is None else counts
    details = [] if details is None else details
    counts['images'] += 1
    counts['reference_objects'] += len(reference_objects)
    kept_objects, kept_scores, kept_decisions, kept_references = [], [], [], []
    for cluster in clusters:
        histogram = counts['new_cluster_votes' if cluster.reference is None else 'reference_votes']
        histogram[str(cluster.votes)] = histogram.get(str(cluster.votes), 0) + 1
        if cluster.reference is None:
            counts['new_clusters_not_added'] += 1
            continue
        counts['retained'] += 1
        obj = dict(reference_objects[cluster.reference])
        before = obj['points']
        decision_before = decisions[0][cluster.reference]
        decision_after = geometry_polygons.output_ring(cluster.points, size) if cluster.changed else decision_before
        if cluster.changed:
            obj['points'] = geometry_polygons.output_ring(cluster.output_points, size)
            if has_decision_polygons and cluster.output_fallback:
                counts['output_average_fallback'] = counts.get('output_average_fallback', 0) + 1
        if has_decision_polygons and output_labels is not None and obj['label'] not in output_labels:
            obj['points'] = decision_after
        moved = decision_after != decision_before  # compares rounded rings: identical polygons average to no move
        if has_decision_polygons:
            moved_output = obj['points'] != before
        counts['polygons_averaged' if moved else 'polygons_unchanged'] += 1
        if moved or (has_decision_polygons and moved_output):
            details.append(dict(kind='moved', image=name,
                                instance_id=None if reference_ids is None else reference_ids[cluster.reference],
                                label=obj['label'], votes=cluster.votes, participants=len(cluster.participants),
                                before=before, after=obj['points']))
        kept_objects.append(obj)
        kept_decisions.append(decision_after)
        kept_scores.append(cluster.score)
        kept_references.append(cluster.reference)
    if len(kept_objects) > 1:
        kept, dropped = geometry_polygons.keep_indices(kept_decisions, [o['label'] for o in kept_objects], kept_scores)
        counts['fusion_dedup_removed'] += len(dropped)
        if modality == 'IR':
            by_label = counts.setdefault('fusion_dedup_removed_by_label', {})
            for i in dropped:
                by_label[kept_objects[i]['label']] = by_label.get(kept_objects[i]['label'], 0) + 1
        kept_objects = [kept_objects[i] for i in kept]
        kept_references = [kept_references[i] for i in kept]
    counts['objects'] += len(kept_objects)
    if references is not None:
        references.extend(kept_references)
    return kept_objects


def fuse_modality(modality: str, ensemble: Ensemble, *, view: Path, submission: dict[str, list[dict[str, Any]]],
                  rows_by_image: Mapping[tuple[str, str], list[dict[str, Any]]],
                  traces: Mapping[tuple[str, str], dict[str, Any]],
                  sizes: Mapping[tuple[str, str], tuple[int, int]],
                  rule_report: dict[str, dict[str, Any]] | None = None,
                  instances: dict[str, list[str | None]] | None = None) -> None:
    """Fuse the modality's extra draws into ``submission`` in place; also updates ``instances`` and ``rule_report``."""
    draws = []
    for seed, path in ensemble.draws(modality):
        rows = draw_rows(view, modality, path, ensemble.selection)
        contours = yolo.raw_polygons(path)
        per_image = {}
        for name, draw in rows.items():
            trace: dict[str, Any] = {}
            objects = refine.image_objects(Path(view) / 'test' / modality / 'image' / name, modality, draw,
                                           sizes[(modality, name)], contours, trace=trace)
            per_image[name] = ([o['points'] for o in objects], [float(draw[i]['score']) for i in trace['rows']],
                               trace['decision_points'])
        draws.append(per_image)
    names = sorted({name for (m, name) in rows_by_image if m == modality}.union(*[set(d) for d in draws]))
    counts = new_counts(len(draws) + 1)
    details: list[dict[str, Any]] = ensemble.details.setdefault(modality, [])
    for name in names:
        key = f'test/{modality}/image/{name}'
        reference_objects = submission.get(key, [])
        rows = rows_by_image.get((modality, name), [])
        behind = traces[(modality, name)]['rows'] if (modality, name) in traces else []
        if len(behind) != len(reference_objects):
            raise ValueError(f'{key}: {len(reference_objects)} objects but {len(behind)} rows behind them')
        refs: list[int] = []
        submission[key] = fuse_image(
            reference_objects, [rows[i]['score'] for i in behind], [d.get(name, ([], [])) for d in draws],
            modality=modality, size=sizes[(modality, name)], counts=counts,
            details=details, name=name, reference_ids=[rows[i]['instance_id'] for i in behind],
            reference_decision=traces[(modality, name)].get('decision_points') if (modality, name) in traces else None,
            output_labels=inner_edges.output_labels(modality, Path(view) / 'test' / modality / 'image' / name),
            references=refs)
        if instances is not None:
            instances[key] = [rows[behind[r]]['instance_id'] for r in refs]
    if rule_report is not None:
        rule_report[f'ensemble_{modality}'] = counts
