"""IR teacher: three ResNet-50 crop classifiers, a relative rule and tracks decide ``hotspot`` per view.

Writes ``crossfit_geometry.jsonl``, ``selection.json`` and ``state_<seed>.pt``; other modules read the
``selection.json`` keys ``threshold``, ``offset_size`` and ``offset_distance``.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from solarpanel.common import palette, tracks as common_tracks
from solarpanel.common.classifier import (BalancedStateBatchSampler, ContextCropDataset, build_encoder,
                                          predict_logits, relative_scores, sampled_prior_offset,
                                          train_state_model)
from solarpanel.common.data import (ground_truth_instances, image_path, inner_assignment, polygon_iou, train_rows,
                                    write_text_atomic)
from solarpanel.common.metrics import evaluate_localization
from solarpanel.geometry import polygons, yolo


SEEDS = (20260920, 20260921, 20260922)
ENCODER = 'imagenet'
RECIPE = dict(crop=128, encoder_learning_rate=1e-4, amp_dtype=torch.float16)  # crop side in px
INNER_FOLDS = 3
THRESHOLDS = (0.5, 0.4, 0.3, 0.2, 0.1)  # on the mean probability of the models
TIE_ERRORS = 1
OFFSET_SIZES = (8, 12, 16, 20, 24, 32, 10 ** 9)  # px, short-side limits of the small-module correction; 10**9: all
OFFSET_DISTANCES = (0.5, 1.0)  # px, outward offsets of the small-module correction
RELATIVE_MARGIN = 10.0  # logit above the frame median that also flags a view
RELATIVE_MIN_MODULES = 8  # views a frame needs for a stable median in the relative rule; frames with fewer score 0


def _train_records(view: Path, scene: str) -> list[dict[str, Any]]:
    shapes = json.loads((Path(view) / 'train/IR/label' / f'train_{scene}.json').read_text(encoding='utf-8'))['shapes']
    image = str(Path(view) / 'train/IR/image' / f'train_{scene}.jpg')
    return [dict(image_id=scene, instance_id=f'{scene}:IR:gt:{i}', points=s['points'], image_path=image,
                 state_target=int(s['label'] == 'hotspot')) for i, s in enumerate(shapes)]


def _geometry_records(path: Path, image_dir: Path) -> list[dict[str, Any]]:
    """Detector rows of ``path`` scoring >= ``yolo.INSTANCE_SCORE`` as records; ``state_target`` 0 is a placeholder."""
    return [dict(r, image_path=image_path(image_dir, r['image_id']), state_target=0)
            for r in yolo.instances(path, 'IR')]


def _label_by_ground_truth(predictions, truth_by_scene) -> list[dict[str, Any]]:
    labelled = []
    for p in predictions:
        best, state = 0.0, None
        for g in truth_by_scene[p['image_id']]:
            iou = polygon_iou(p['points'], g['points'])
            if iou > best:
                best, state = iou, g['state_target']
        if best >= 0.5:
            labelled.append(dict(p, state_target=state))
    return labelled


def fit(records: Sequence[dict[str, Any]], seed: int, *, workers: int = 6):
    """Train one state model; returns (model, logit offset from the 25 % batch prior to the prior of ``records``)."""
    # the recipe's flags, set because classifier.seed_everything (EO state training) may leave determinism on
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    targets = torch.tensor([float(r['state_target']) for r in records])
    offset = sampled_prior_offset(float(targets.mean()), 0.25)
    recipe = RECIPE
    model = build_encoder(ENCODER, projection_dim=128)
    sampler = BalancedStateBatchSampler(targets, batch_size=64, num_batches=1000, seed=seed)
    loader = DataLoader(ContextCropDataset(records, size=recipe['crop'], train=True), batch_sampler=sampler,
                        num_workers=workers, pin_memory=True, persistent_workers=True,
                        generator=torch.Generator().manual_seed(seed))
    train_state_model(model, loader, steps=1000, accumulation=1, encoder_learning_rate=recipe['encoder_learning_rate'],
                      head_learning_rate=1e-3, weight_decay=1e-4, warmup_steps=50, amp_dtype=recipe['amp_dtype'])
    return model, offset


def _probabilities(model, offset: float, records, *, workers: int = 6) -> list[float]:
    recipe = RECIPE
    loader = DataLoader(ContextCropDataset(records, size=recipe['crop'], train=False), batch_size=256, shuffle=False,
                        num_workers=workers, pin_memory=True)
    return torch.sigmoid(predict_logits(model, loader, len(records), recipe['amp_dtype']) + offset).tolist()


def _decide(threshold: float, probabilities: Sequence[float]) -> bool:
    return sum(probabilities) / len(probabilities) >= threshold


def decision_margin(threshold: float, probabilities: Sequence[float], relative: float) -> float:
    """Signed logit margin of the per-view rule: the view is ``hotspot`` when it is >= 0."""
    p = min(max(sum(probabilities) / len(probabilities), 1e-7), 1 - 1e-7)
    margin = float(np.log(p / (1 - p)) - np.log(threshold / (1 - threshold)))
    return max(margin, relative - RELATIVE_MARGIN)


def choose_threshold(counts: dict) -> float:
    """Lowest threshold whose fp + fn (``counts[t] = [tp, fp, fn]``) is at most the best plus ``TIE_ERRORS``."""
    errors = {float(t): c[1] + c[2] for t, c in counts.items()}
    best = min(errors.values())
    return min(t for t, e in errors.items() if e <= best + TIE_ERRORS)


def load_selection(work: Path) -> dict[str, Any]:
    selection = json.loads((Path(work) / 'selection.json').read_text(encoding='utf-8'))
    selection['threshold'] = choose_threshold(selection['threshold_counts'])
    return selection


def crossfit(view: Path, work: Path) -> Path:
    """Out-of-fold IR detector geometry of Training, one YOLO job per fold; returns ``crossfit_geometry.jsonl``."""
    merged = work / 'crossfit_geometry.jsonl'
    if merged.exists():
        return merged
    rows = train_rows(view)
    inner = inner_assignment(view, INNER_FOLDS)
    parts = []
    for fold in range(INNER_FOLDS):
        inner_view = work / f'views/inner_{fold}'
        if not (inner_view / 'manifest.csv').exists():
            view_rows = []
            for r in rows:
                split = 'test' if inner[r['scene_id'].zfill(4)] == fold else 'train'
                view_rows.append(dict(r, split=split))
                for kind, ext in (('image', '.jpg'), ('label', '.json')):
                    source = (Path(view) / 'train/IR' / kind / f"train_{r['scene_id']}{ext}").resolve()
                    target = inner_view / split / 'IR' / kind / source.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.symlink_to(source)
            # written last and atomically: the manifest marks the fold view as complete
            partial = inner_view / 'manifest.csv.partial'
            with open(partial, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(view_rows[0]))
                writer.writeheader()
                writer.writerows(view_rows)
            partial.replace(inner_view / 'manifest.csv')
        parts.append(yolo.geometry_for_view(inner_view, work / f'inner_{fold}', 'IR'))
    write_text_atomic(merged, ''.join(Path(p).read_text(encoding='utf-8') for p in parts))
    return merged


def _matched_iou(truth_polygons, predicted_polygons) -> list[float]:
    candidates = [(polygon_iou(p, g), gi, pi)
                  for gi, g in enumerate(truth_polygons) for pi, p in enumerate(predicted_polygons)]
    used_g, used_p, values = set(), set(), []
    for iou, gi, pi in sorted((c for c in candidates if c[0] >= 0.5), reverse=True):
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); values.append(iou)
    return values


def select(view: Path, work: Path) -> dict[str, Any]:
    """Choose the threshold and the small-module offset on the ``crossfit`` geometry; writes ``selection.json``."""
    path = work / 'selection.json'
    if path.exists():
        return load_selection(work)
    inner = inner_assignment(view, INNER_FOLDS)
    crossfit_rows = _geometry_records(work / 'crossfit_geometry.jsonl', Path(view) / 'train/IR/image')
    truth = {s: _train_records(view, s) for s in inner}
    counts = {t: [0, 0, 0] for t in THRESHOLDS}
    for fold in range(INNER_FOLDS):
        fit_scenes = {s for s, f in inner.items() if f != fold}
        query = [g for g in crossfit_rows if inner[g['image_id']] == fold]
        records = [r for s in sorted(fit_scenes) for r in truth[s]]
        records += _label_by_ground_truth([g for g in crossfit_rows if g['image_id'] in fit_scenes], truth)
        probabilities = []
        for seed in SEEDS:
            model, offset = fit(records, seed)
            probabilities.append(_probabilities(model, offset, query))
        view_truth = ground_truth_instances(work / f'views/inner_{fold}', 'test', 'IR')
        for threshold in THRESHOLDS:
            predictions = [dict(image_id=g['image_id'], modality='IR', instance_id=g['instance_id'], points=g['points'],
                                score=g['score'], label='hotspot' if _decide(threshold, p) else 'solar_panel')
                           for g, p in zip(query, zip(*probabilities))]
            group = evaluate_localization(
                predictions, view_truth, iou_threshold=0.5,
                evaluation_groups=(('IR', 'solar_panel'), ('IR', 'hotspot')))['per_group']['IR/hotspot']
            for i, key in enumerate(('tp', 'fp', 'fn')):
                counts[threshold][i] += int(group[key])
    f1 = {t: 2 * c[0] / max(1, 2 * c[0] + c[1] + c[2]) for t, c in counts.items()}
    threshold = choose_threshold(counts)
    by_scene: dict[str, list] = {}
    for g in crossfit_rows:
        by_scene.setdefault(g['image_id'], []).append(g['points'])
    offsets = {'raw': (10 ** 9, 0.0), **{f'{s}|{d}': (s, d) for s in OFFSET_SIZES for d in OFFSET_DISTANCES}}
    scores = {}
    for name, (size, distance) in offsets.items():
        values = []
        for scene in inner:
            predicted = [polygons.correct_small_polygon(p, size, distance) if distance else p
                         for p in by_scene.get(scene, [])]
            values += _matched_iou([t['points'] for t in truth[scene]], predicted)
        scores[name] = float(np.mean(values))
    best = max(scores, key=lambda n: scores[n])
    selection = {'threshold': threshold, 'threshold_f1': f1, 'threshold_counts': counts,
                 'offset_size': offsets[best][0], 'offset_distance': offsets[best][1], 'offset_scores': scores}
    write_text_atomic(path, json.dumps(selection, indent=1))
    return selection


def train(view: Path, work: Path) -> list[Path]:
    """Train, or reuse, ``state_<seed>.pt`` per seed on every Training annotation plus the labelled cross-fit boxes."""
    inner = inner_assignment(view, INNER_FOLDS)
    truth = {s: _train_records(view, s) for s in inner}
    crossfit_rows = _geometry_records(work / 'crossfit_geometry.jsonl', Path(view) / 'train/IR/image')
    records = [r for s in sorted(truth) for r in truth[s]] + _label_by_ground_truth(crossfit_rows, truth)
    paths = []
    for seed in SEEDS:
        path = work / f'state_{seed}.pt'
        if not path.exists():
            model, offset = fit(records, seed)
            # an existing checkpoint counts as finished, so it is written under another name first
            partial = path.with_name(path.name + '.partial')
            torch.save({'model': model.state_dict(), 'offset': offset, 'seed': seed, 'train_records': len(records),
                        'encoder': ENCODER}, partial)
            partial.replace(path)
        paths.append(path)
    return paths


def teacher_probabilities(work: Path, records) -> list[tuple[float, ...]]:
    """One tuple of ``SEEDS`` model probabilities per record; pseudo-colour frames go through the active palette."""
    per_model = []
    for seed in SEEDS:
        payload = torch.load(work / f'state_{seed}.pt', map_location='cpu', weights_only=False)
        model = build_encoder(ENCODER, projection_dim=128)
        model.load_state_dict(payload['model'])
        per_model.append(_probabilities(model, float(payload['offset']), records))
    return list(zip(*per_model))


def _palette_decisions(work: Path, selection: dict[str, Any], records, tracks,
                       fitted: palette.Palette) -> dict[str, Any]:
    with palette.activate(fitted):
        probabilities = teacher_probabilities(work, records)
    relative = relative_scores([r['image_id'] for r in records], probabilities, RELATIVE_MIN_MODULES)
    margins = [decision_margin(selection['threshold'], p, s) for p, s in zip(probabilities, relative)]
    flags = common_tracks.consistent_flags(margins, tracks)
    return dict(probabilities=probabilities, relative=relative, margins=margins, flags=flags)


def teacher_decisions(view: Path, work: Path, geometry_path: Path) -> dict[str, Any]:
    """Teacher decisions for the Testing views of ``geometry_path``, every frame read as luma (no palette active).

    ``adapted_budget`` holds the flags of the same teacher reading pseudo-colour frames as the palette index, or None
    when every Testing IR frame is gray.
    """
    import os
    # deterministic cuBLAS for the cotrain students; must precede CUDA work (pipeline.main sets it at start-up)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    selection = load_selection(work)
    records = _geometry_records(geometry_path, Path(view) / 'test' / 'IR/image')
    fitted = palette.Palette.fit(palette.frame_paths(Path(view) / 'test' / 'IR/image'))
    probabilities = teacher_probabilities(work, records)
    relative = relative_scores([r['image_id'] for r in records], probabilities, RELATIVE_MIN_MODULES)
    margins = [decision_margin(selection['threshold'], p, s) for p, s in zip(probabilities, relative)]
    tracks = common_tracks.module_tracks(records)
    flags = common_tracks.consistent_flags(margins, tracks)
    index_teacher = None
    if fitted is not None:
        index_teacher = _palette_decisions(work, selection, records, tracks, fitted)
    adapted_budget = (None if index_teacher is None else
                      dict(flags=index_teacher['flags'], source='palette_index', palette=fitted.describe()))
    return dict(selection=selection, records=records, probabilities=probabilities, relative=relative,
                margins=margins, tracks=tracks, flags=flags, adapted_budget=adapted_budget)


def prediction_rows(teacher: dict[str, Any], flags: Sequence[bool]) -> list[dict[str, Any]]:
    """IR rows labelled by ``flags``; ``state_probabilities`` and ``relative_score`` stay the luma teacher's."""
    rows = []
    for record, p, s, hot in zip(teacher['records'], teacher['probabilities'], teacher['relative'], flags):
        label = 'hotspot' if hot else 'solar_panel'
        rows.append({'image_id': record['image_id'], 'modality': 'IR', 'instance_id': record['instance_id'],
                     'score': float(record['score']), 'points': polygons.output_polygon(record, teacher['selection']),
                     'reason': None,
                     'label': label, 'state_probabilities': list(p),
                     'relative_score': s})
    return rows
