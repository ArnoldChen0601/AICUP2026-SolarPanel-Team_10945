"""Assemble, write and check the official submission JSON (the format of the organizer's sample_submission.json).

Keys are ``test/<EO|IR>/image/<file>.jpg``; objects hold ``label``, ``points`` and, for crack and hotspot, ``reason``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from solarpanel.common.data import image_path, write_text_atomic
from solarpanel.common.paths import OFFICIAL_CHECKER, OFFICIAL_TEST_IMAGES, project_path
from solarpanel.geometry import ensemble as geometry_ensemble, inner_edges, refine, yolo


LABELS = ('solar_panel', 'hotspot', 'crack')
MAX_OBJECTS_PER_IMAGE = 500  # the official checker's limit


def assemble(view: Path, predictions: list[dict[str, Any]],
          geometry_files: Mapping[str, Path] | None = None, edge_cnn_weights: Mapping[str, Path] | None = None,
          rule_report: dict[str, dict[str, Any]] | None = None,
          ensemble: geometry_ensemble.Ensemble | None = None,
          instances: dict[str, list[str | None]] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Submission dict with a key for every Testing image of ``view``, built from the prediction rows.

    Fills ``rule_report`` and ``instances`` (instance id of the row behind each object) when they are given.
    """
    view = Path(view)
    fused = () if ensemble is None else geometry_ensemble.MODALITIES
    if fused and not geometry_files:
        raise ValueError('The detector draws need the YOLO prediction files of the reference draw')
    inner_edges.activate(edge_cnn_weights)
    images = {m: sorted(p.name for p in (view / 'test' / m / 'image').glob('*.jpg')) for m in ('EO', 'IR')}
    submission = {f'test/{m}/image/{name}': [] for m in ('EO', 'IR') for name in images[m]}
    sizes = {}
    for m in ('EO', 'IR'):
        for name in images[m]:
            with Image.open(view / 'test' / m / 'image' / name) as image:
                sizes[(m, name)] = image.size
    contours = None
    if geometry_files:
        contours = yolo.raw_polygons(*(geometry_files[m] for m in ('EO', 'IR')))
    rows_by_image: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in predictions:
        modality, label = row['modality'], row['label']
        if label not in LABELS:
            raise ValueError(f'Unexpected label {label!r}')
        name = Path(image_path(view / 'test' / modality / 'image', str(row['image_id']))).name
        rows_by_image.setdefault((modality, name), []).append(row)
    traces: dict[tuple[str, str], dict[str, Any]] = {}
    for (modality, name), rows in rows_by_image.items():
        trace = {} if modality in fused else None
        ids: list[str | None] | None = [] if instances is not None else None
        submission[f'test/{modality}/image/{name}'] = refine.image_objects(
            view / 'test' / modality / 'image' / name, modality, rows, sizes[(modality, name)], contours,
            rule_report, trace, instance_ids=ids)
        if ids is not None and modality not in fused:  # fuse_modality fills the ids of the fused modalities
            instances[f'test/{modality}/image/{name}'] = ids
        if trace is not None:
            traces[(modality, name)] = trace
    for modality in fused:
        geometry_ensemble.fuse_modality(modality, ensemble, view=view, submission=submission,
                                        rows_by_image=rows_by_image, traces=traces, sizes=sizes,
                                        rule_report=rule_report, instances=instances)
    if instances is not None:
        wrong = [k for k, ids in instances.items() if len(ids) != len(submission[k])]
        if wrong:
            raise ValueError(f'The objects of {wrong[:3]} do not correspond to their rows')
    crowded = {k: len(v) for k, v in submission.items() if len(v) > MAX_OBJECTS_PER_IMAGE}
    if crowded:
        raise ValueError(f'More than {MAX_OBJECTS_PER_IMAGE} objects: {crowded}')
    return submission


def locate_geometry_files(work: Path) -> dict[str, Path]:
    return {'EO': Path(work) / 'yolo_eo/test_predictions.jsonl',
            'IR': Path(work) / 'yolo_ir/test_predictions.jsonl'}


def dedup_exact(submission: dict) -> tuple[dict, dict[str, Any]]:
    """Remove repeats of an earlier object's label and points within an image; returns a shallow copy and a report."""
    out = dict(submission)
    removed: list[tuple[str, int]] = []
    for key, objects in submission.items():
        seen = set()
        keep = []
        for i, o in enumerate(objects):
            sig = (o.get('label'), json.dumps(o.get('points'), separators=(',', ':')))
            if sig in seen:
                removed.append((key, i))
                continue
            seen.add(sig)
            keep.append(o)
        if len(keep) != len(objects):
            out[key] = keep
    return out, dict(removed=len(removed), objects=[dict(key=k, index=i) for k, i in removed])


def write(submission: dict, output: Path) -> Path:
    """Write compact UTF-8 JSON, the bytes compared by the sha256 check of scripts/reproduce.sh."""
    output = Path(output)
    write_text_atomic(output, json.dumps(submission, ensure_ascii=False, separators=(',', ':')))
    return output


def official_check(path: Path) -> int:
    """Exit code of the organizer's format checker on ``path``, or 1 when the checker or the image list is missing."""
    for needed, what in ((OFFICIAL_CHECKER, 'official checker'), (OFFICIAL_TEST_IMAGES, 'official test image list')):
        if not needed.exists():
            print(f'{what} not found: {needed}')
            return 1
    return subprocess.run([sys.executable, str(OFFICIAL_CHECKER), '--check', str(path),
                           '--test-images', str(OFFICIAL_TEST_IMAGES)]).returncode


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1 or arguments[0].startswith('-'):
        print('usage: python -m solarpanel.submission FILE')
        return 2
    return official_check(project_path(arguments[0]))


if __name__ == '__main__':
    sys.exit(main())
