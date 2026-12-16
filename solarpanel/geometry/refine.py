"""Objects of one frame: output rings, small-module snap, mask and inner-edge refinement, then polygon NMS.

Input: the frame's rows (``label``, ``points``, ``score``, ``instance_id``, ``reason``) and the YOLO contours; output:
submission objects (``label``, ``points``, and ``reason`` for anomalies).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from solarpanel.common import palette
from solarpanel.common.data import ANOMALY
from solarpanel.geometry import inner_edges, polygons as geometry_polygons


def _object(label: str, reason: str | None, points: list[list[float]], modality: str,
            instance_id=None) -> dict[str, Any]:
    entry = {'label': label, 'points': points}
    if label == ANOMALY[modality]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f'Anomaly without a reason: {instance_id}')
        entry['reason'] = reason
    return entry


def _snap_small_modules(path, rows, polygons, mask, size, rule_report):
    tally = None if rule_report is None else rule_report.setdefault('ir_small_quad_snap', new_snap_tally())
    pseudo = palette.is_pseudo_colour(path)
    if tally is not None:
        tally['images'] += 1
        tally['polygons'] += sum(row['label'] == geometry_polygons.SMALL_SNAP_LABEL for row in rows)
        tally['pseudo_colour_images'] += int(pseudo)
    if pseudo:
        return polygons
    snapped = []
    for row, points in zip(rows, polygons):
        new, status = (geometry_polygons.snap_small_module(points, mask, size, geometry_polygons.output_ring)
                       if row['label'] == geometry_polygons.SMALL_SNAP_LABEL else (None, None))
        if tally is not None and status is not None:
            tally[status] += 1
        snapped.append(points if new is None else new)
    return snapped


def image_objects(path: Path, modality: str, rows: list[dict[str, Any]], size: tuple[int, int],
                   contours: Mapping[str, np.ndarray] | None,
                   rule_report: dict[str, dict[str, Any]] | None = None, trace: dict[str, Any] | None = None,
                   instance_ids: list[str | None] | None = None) -> list[dict[str, Any]]:
    """Submission objects of one frame, one per row that survives NMS on the ridge-refined (decision) polygons.

    ``trace`` receives ``rows`` (the row behind each object) and ``decision_points``; with ``trace``, the pseudo-colour
    label filter is left to ``ensemble.fuse_image``.
    """
    pre = [geometry_polygons.output_ring(row['points'], size) for row in rows]
    params = geometry_polygons.MASK_REFINEMENT_PARAMS[modality]
    snap = modality == geometry_polygons.SMALL_SNAP_MODALITY
    mask = geometry_polygons.nonblack_mask(path, params['T'])
    if snap:
        pre = _snap_small_modules(path, rows, pre, mask, size, rule_report)
    refined = [geometry_polygons.mask_refine(points, mask, **{k: v for k, v in params.items() if k != 'T'})
               for points in pre]
    polygons = [points if r is None else geometry_polygons.output_ring(r, size) for points, r in zip(pre, refined)]
    # rows without a YOLO contour (EO->IR fill) carry their polygon as ``contour``
    own = [None if contours is None else contours.get(row['instance_id'], row.get('contour')) for row in rows]
    ends = inner_edges.ends_for(path, modality, rule_report)
    moved = inner_edges.refine_image(path, modality, polygons, pre, own, mask, ends=ends)
    # NMS and draw fusion read the ridge polygons; the CNN polygons are only output
    ridge = inner_edges.refine_image(path, modality, polygons, pre, own, mask)
    decision = [points if q is None else geometry_polygons.output_ring(q, size)
                for points, q in zip(polygons, ridge)]
    if rule_report is not None:
        rule_report['edge_cnn'][inner_edges.stratum(modality, path)]['polygons_moved'] += sum(
            q is not None for q in moved)
    final = [points if q is None else geometry_polygons.output_ring(q, size)
             for points, q in zip(polygons, moved)]
    labels_out = inner_edges.output_labels(modality, path) if trace is None else None
    if labels_out is not None:  # pseudo-colour frame: other labels take the ridge polygon
        final = [points if row['label'] in labels_out else ridge_points
                 for row, points, ridge_points in zip(rows, final, decision)]
    objects = [_object(row['label'], row.get('reason'), points, modality, row.get('instance_id'))
               for row, points in zip(rows, final)]
    survivors = list(range(len(rows)))
    if len(rows) > 1:
        _, removed = geometry_polygons.keep_indices(decision, [row['label'] for row in rows],
                                      [row['score'] for row in rows])
        if rule_report is not None:
            tally = rule_report.setdefault(f'{modality.lower()}_dedup',
                                           dict(images=0, objects=0, removed=0, removed_by_label={}))
            tally['images'] += 1
            tally['objects'] += len(rows)
            tally['removed'] += len(removed)
            for i in removed:
                tally['removed_by_label'][rows[i]['label']] = (
                    tally['removed_by_label'].get(rows[i]['label'], 0) + 1)
        if removed:
            gone = set(removed)
            objects = [obj for k, obj in enumerate(objects) if survivors[k] not in gone]
            survivors = [i for i in survivors if i not in gone]
    if trace is not None:
        trace['rows'] = survivors
        trace['decision_points'] = [decision[i] for i in survivors]
    if instance_ids is not None:
        instance_ids[:] = [rows[i].get('instance_id') for i in survivors]
    return objects


def new_snap_tally() -> dict[str, Any]:
    return dict(images=0, polygons=0, not_small_polygon=0, quadrilateral=0, snapped=0, pseudo_colour_images=0)
