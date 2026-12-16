"""One-to-one IoU-threshold matching of predicted to ground-truth polygons, with per-group precision and recall.

IoU is that of PIL pixel masks. Not the official score; ``ir.state`` uses it to choose the IR threshold.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw


Point = tuple[float, float]
Reason = str | tuple[str, ...] | None

DEFAULT_EVALUATION_GROUPS: tuple[tuple[str, str], ...] = (
    ('EO', 'solar_panel'),
    ('EO', 'crack'),
    ('IR', 'solar_panel'),
    ('IR', 'hotspot'),
)
ALLOWED_LABELS_BY_MODALITY: dict[str, frozenset[str]] = {
    'EO': frozenset({'solar_panel', 'crack'}),
    'IR': frozenset({'solar_panel', 'hotspot'}),
}
MAX_VERTICES = 100  # the official checker's limit
COORDINATE_ABS_LIMIT = 1_000_000  # px, the official checker's limit on |x| and |y|
MAX_RASTER_PIXELS = 25_000_000  # px, largest polygon bounding box (width * height) rasterized for the IoU


@dataclass(frozen=True)
class Instance:
    image_id: str
    modality: str
    label: str
    points: tuple[Point, ...]
    reason: Reason = None
    instance_id: str | None = None

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> 'Instance':
        missing = [field for field in ('image_id', 'modality', 'label', 'points') if field not in row]
        if missing:
            raise ValueError(f'Instance is missing required fields: {missing}')

        raw_points = row['points']
        if not isinstance(raw_points, Sequence) or isinstance(raw_points, (str, bytes)):
            raise TypeError('points must be a sequence of [x, y] coordinates')
        points: list[Point] = []
        for point in raw_points:
            if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) != 2:
                raise TypeError(f'Invalid point: {point!r}')
            points.append((float(point[0]), float(point[1])))
        points = list(_expand_two_point_rectangle(tuple(points)))

        raw_reason = row.get('reason')
        reason: Reason
        if raw_reason is None or isinstance(raw_reason, str):
            reason = raw_reason
        elif isinstance(raw_reason, Sequence) and not isinstance(raw_reason, (str, bytes)):
            reason = tuple(str(value) for value in raw_reason)
        else:
            raise TypeError('reason must be a string, a sequence of strings, or null')

        return cls(
            image_id=str(row['image_id']),
            modality=str(row['modality']).upper(),
            label=str(row['label']),
            points=tuple(points),
            reason=reason,
            instance_id=None if row.get('instance_id') is None else str(row['instance_id']),
        )


@dataclass(frozen=True)
class ValidationIssue:
    role: str
    index: int
    image_id: str
    modality: str
    label: str
    message: str


@dataclass(frozen=True)
class Match:
    prediction: Instance
    ground_truth: Instance
    iou: float


@dataclass(frozen=True)
class _RasterizedPolygon:
    x0: int
    y0: int
    mask: np.ndarray
    area: int

    @property
    def x1(self) -> int:
        return self.x0 + self.mask.shape[1] - 1

    @property
    def y1(self) -> int:
        return self.y0 + self.mask.shape[0] - 1


def _as_instances(rows: Iterable[Instance | Mapping[str, Any]]) -> list[Instance]:
    return [row if isinstance(row, Instance) else Instance.from_mapping(row) for row in rows]


def _expand_two_point_rectangle(points: tuple[Point, ...]) -> tuple[Point, ...]:
    if len(points) != 2:
        return points
    (x0, y0), (x1, y1) = points
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def validate_instances(rows: Iterable[Instance | Mapping[str, Any]], *, role: str) -> list[ValidationIssue]:
    instances = _as_instances(rows)
    issues: list[ValidationIssue] = []
    for index, instance in enumerate(instances):
        prefix = dict(role=role, index=index, image_id=instance.image_id, modality=instance.modality,
                      label=instance.label)
        allowed = ALLOWED_LABELS_BY_MODALITY.get(instance.modality)
        if allowed is None:
            issues.append(ValidationIssue(**prefix, message=f'Unsupported modality: {instance.modality!r}'))
        elif instance.label not in allowed:
            issues.append(ValidationIssue(
                **prefix, message=f'Label {instance.label!r} is not allowed for modality {instance.modality}'))

        if not 3 <= len(instance.points) <= MAX_VERTICES:
            issues.append(ValidationIssue(
                **prefix, message=f'Polygon must contain 3..{MAX_VERTICES} vertices after rectangle expansion'))

        for x, y in instance.points:
            if not (math.isfinite(x) and math.isfinite(y)):
                issues.append(ValidationIssue(**prefix, message='Polygon contains NaN or Infinity'))
                break
            if abs(x) > COORDINATE_ABS_LIMIT or abs(y) > COORDINATE_ABS_LIMIT:
                issues.append(ValidationIssue(**prefix, message='Polygon coordinate exceeds absolute limit'))
                break

    return issues


def _assert_no_validation_issues(rows: Sequence[Instance], *, role: str) -> None:
    issues = validate_instances(rows, role=role)
    if issues:
        preview = '; '.join(issue.message for issue in issues[:5])
        raise ValueError(f'{role} contains {len(issues)} validation issue(s): {preview}')


def _rasterize_polygon(points: tuple[Point, ...]) -> _RasterizedPolygon:
    if len(points) < 3:
        raise ValueError('A polygon needs at least three vertices')
    min_x = math.floor(min(x for x, _ in points))
    min_y = math.floor(min(y for _, y in points))
    max_x = math.ceil(max(x for x, _ in points))
    max_y = math.ceil(max(y for _, y in points))
    width = max_x - min_x + 1
    height = max_y - min_y + 1
    if width <= 0 or height <= 0:
        raise ValueError('Polygon has an invalid bounding box')
    if width * height > MAX_RASTER_PIXELS:
        raise ValueError(f'Polygon raster would contain {width * height:,} pixels; limit is {MAX_RASTER_PIXELS:,}')

    shifted = [(x - min_x, y - min_y) for x, y in points]
    image = Image.new('1', (width, height), 0)
    ImageDraw.Draw(image).polygon(shifted, fill=1)
    mask = np.asarray(image, dtype=bool)
    return _RasterizedPolygon(x0=min_x, y0=min_y, mask=mask, area=int(np.count_nonzero(mask)))


def _raster_iou(left: _RasterizedPolygon, right: _RasterizedPolygon) -> float:
    overlap_x0 = max(left.x0, right.x0)
    overlap_y0 = max(left.y0, right.y0)
    overlap_x1 = min(left.x1, right.x1)
    overlap_y1 = min(left.y1, right.y1)
    if overlap_x0 > overlap_x1 or overlap_y0 > overlap_y1:
        return 0.0

    left_slice = left.mask[
        overlap_y0 - left.y0 : overlap_y1 - left.y0 + 1,
        overlap_x0 - left.x0 : overlap_x1 - left.x0 + 1,
    ]
    right_slice = right.mask[
        overlap_y0 - right.y0 : overlap_y1 - right.y0 + 1,
        overlap_x0 - right.x0 : overlap_x1 - right.x0 + 1,
    ]
    intersection = int(np.count_nonzero(left_slice & right_slice))
    union = left.area + right.area - intersection
    return intersection / union if union else 0.0


def _match_group(predictions: Sequence[Instance], ground_truth: Sequence[Instance], *,
                 iou_threshold: float) -> tuple[list[Match], int, int]:
    if not 0 <= iou_threshold <= 1:
        raise ValueError('iou_threshold must be between 0 and 1')
    if not predictions or not ground_truth:
        return [], len(predictions), len(ground_truth)

    prediction_rasters = [_rasterize_polygon(instance.points) for instance in predictions]
    truth_rasters = [_rasterize_polygon(instance.points) for instance in ground_truth]

    graph = nx.Graph()
    for pred_index in range(len(predictions)):
        graph.add_node(('prediction', pred_index), bipartite=0)
    for truth_index in range(len(ground_truth)):
        graph.add_node(('ground_truth', truth_index), bipartite=1)

    edge_ious: dict[tuple[int, int], float] = {}
    for pred_index, pred_raster in enumerate(prediction_rasters):
        for truth_index, truth_raster in enumerate(truth_rasters):
            iou = _raster_iou(pred_raster, truth_raster)
            if iou + 1e-12 >= iou_threshold:  # an IoU equal to the threshold up to rounding still matches
                edge_ious[(pred_index, truth_index)] = iou
                graph.add_edge(('prediction', pred_index), ('ground_truth', truth_index), weight=iou)

    raw_matching = nx.algorithms.matching.max_weight_matching(graph, maxcardinality=True, weight='weight')
    matches: list[Match] = []
    for first, second in raw_matching:
        if first[0] == 'prediction':
            pred_node, truth_node = first, second
        else:
            pred_node, truth_node = second, first
        pred_index = int(pred_node[1])
        truth_index = int(truth_node[1])
        matches.append(Match(
            prediction=predictions[pred_index],
            ground_truth=ground_truth[truth_index],
            iou=edge_ious[(pred_index, truth_index)],
        ))
    matches.sort(key=lambda match: (
        match.prediction.image_id,
        match.prediction.modality,
        match.prediction.label,
        match.prediction.instance_id or '',
    ))
    return matches, len(predictions) - len(matches), len(ground_truth) - len(matches)


def _safe_precision(tp: int, fp: int, gt_count: int) -> float | None:
    if tp + fp:
        return tp / (tp + fp)
    return 0.0 if gt_count else None


def _safe_recall(tp: int, fn: int) -> float | None:
    return tp / (tp + fn) if tp + fn else None


def _mean_defined(values: Iterable[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return fmean(defined) if defined else None


def evaluate_localization(
    predictions: Iterable[Instance | Mapping[str, Any]],
    ground_truth: Iterable[Instance | Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
    evaluation_groups: Sequence[tuple[str, str]] = DEFAULT_EVALUATION_GROUPS,
) -> dict[str, Any]:
    """Match per image and group; returns per-group and macro precision, recall, mean matched IoU and the matches."""
    prediction_rows = _as_instances(predictions)
    truth_rows = _as_instances(ground_truth)
    _assert_no_validation_issues(prediction_rows, role='prediction')
    _assert_no_validation_issues(truth_rows, role='ground_truth')

    allowed_groups = {(modality.upper(), label) for modality, label in evaluation_groups}
    unknown = {
        (instance.modality, instance.label)
        for instance in prediction_rows + truth_rows
        if (instance.modality, instance.label) not in allowed_groups
    }
    if unknown:
        raise ValueError(f'Instances contain modality/label groups outside evaluation_groups: {sorted(unknown)}')

    predictions_by_key: dict[tuple[str, str, str], list[Instance]] = defaultdict(list)
    truth_by_key: dict[tuple[str, str, str], list[Instance]] = defaultdict(list)
    for instance in prediction_rows:
        predictions_by_key[(instance.image_id, instance.modality, instance.label)].append(instance)
    for instance in truth_rows:
        truth_by_key[(instance.image_id, instance.modality, instance.label)].append(instance)

    aggregate: dict[tuple[str, str], dict[str, Any]] = {
        group: {'tp': 0, 'fp': 0, 'fn': 0, 'gt_count': 0, 'matched_ious': []}
        for group in allowed_groups
    }
    matches: list[Match] = []
    all_keys = sorted(set(predictions_by_key) | set(truth_by_key))
    for image_id, modality, label in all_keys:
        group = (modality, label)
        group_predictions = predictions_by_key.get((image_id, modality, label), [])
        group_truth = truth_by_key.get((image_id, modality, label), [])
        group_matches, false_positives, false_negatives = _match_group(
            group_predictions, group_truth, iou_threshold=iou_threshold)
        matches.extend(group_matches)
        stats = aggregate[group]
        stats['tp'] += len(group_matches)
        stats['fp'] += false_positives
        stats['fn'] += false_negatives
        stats['gt_count'] += len(group_truth)
        stats['matched_ious'].extend(match.iou for match in group_matches)

    per_group: dict[str, dict[str, Any]] = {}
    ordered_groups = [(modality.upper(), label) for modality, label in evaluation_groups]
    for modality, label in ordered_groups:
        stats = aggregate[(modality, label)]
        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
        precision = _safe_precision(tp, fp, stats['gt_count'])
        recall = _safe_recall(tp, fn)
        mean_iou = fmean(stats['matched_ious']) if stats['matched_ious'] else None
        per_group[f'{modality}/{label}'] = {
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': precision,
            'recall': recall,
            'mean_matched_polygon_iou': mean_iou,
        }

    return {
        'iou_threshold': iou_threshold,
        'iou_implementation': 'Pillow pixel-mask IoU',
        'macro_instance_precision': _mean_defined(row['precision'] for row in per_group.values()),
        'macro_instance_recall': _mean_defined(row['recall'] for row in per_group.values()),
        'macro_mean_matched_polygon_iou': _mean_defined(row['mean_matched_polygon_iou'] for row in per_group.values()),
        'per_group': per_group,
        'matches': matches,
    }
