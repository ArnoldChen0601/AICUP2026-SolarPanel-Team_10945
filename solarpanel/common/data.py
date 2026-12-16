"""View readers, atomic text writes, luma, polygon raster IoU and folds that keep near-duplicates together."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from solarpanel.common.paths import FOLDS_CSV


LABELS_BY_MODALITY: dict[str, tuple[str, str]] = {'EO': ('solar_panel', 'crack'), 'IR': ('solar_panel', 'hotspot')}
ANOMALY = {'EO': 'crack', 'IR': 'hotspot'}
PARTNER = {'EO': 'IR', 'IR': 'EO'}


def scene_id_from_stem(stem: str) -> str:
    return stem.removeprefix('train_')


def luma(image: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma of an RGB uint8 image, bit-identical to PIL ``convert('L')``."""
    if image.ndim == 2:
        return image
    r, g, b = (image[..., c].astype(np.uint32) for c in range(3))
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).astype(np.uint8)


def rasterize_polygon(points: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    canvas = Image.new('L', (width, height), 0)
    ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in points], fill=1)
    return np.asarray(canvas, dtype=np.uint8).copy()


def polygon_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (np.minimum(a.max(0), b.max(0)) < np.maximum(a.min(0), b.min(0))).any():
        return 0.0
    lo = np.floor(np.minimum(a.min(0), b.min(0))).astype(int) - 1
    hi = np.ceil(np.maximum(a.max(0), b.max(0))).astype(int) + 2
    w, h = (hi - lo).tolist()
    ma = rasterize_polygon((a - lo).tolist(), w, h).astype(bool)
    mb = rasterize_polygon((b - lo).tolist(), w, h).astype(bool)
    union = (ma | mb).sum()
    return float((ma & mb).sum() / union) if union else 0.0


def image_path(image_dir: Path, scene: str) -> str:
    direct = Path(image_dir) / f'train_{scene}.jpg'
    if direct.exists():
        return str(direct)
    matches = sorted(Path(image_dir).glob(f'*{scene}.jpg'))
    if len(matches) != 1:
        raise FileNotFoundError(f'Cannot resolve a unique image for scene {scene} in {image_dir}')
    return str(matches[0])


def label_files(view: Path, split: str, modality: str) -> list[Path]:
    files = sorted((Path(view) / split / modality / 'label').glob('*.json'))
    if not files:
        raise FileNotFoundError(f'No {modality} labels under {view}/{split}')
    return files


def ground_truth_instances(view: Path, split: str, modality: str) -> list[dict[str, Any]]:
    """One row per Labelme shape, with the points in image pixels as annotated."""
    rows = []
    for path in label_files(view, split, modality):
        scene = scene_id_from_stem(path.stem)
        for index, shape in enumerate(json.loads(path.read_text(encoding='utf-8'))['shapes']):
            if shape['label'] not in LABELS_BY_MODALITY[modality]:
                raise ValueError(f'Unexpected {modality} label {shape["label"]!r} in {path}')
            rows.append({'image_id': scene, 'modality': modality, 'label': shape['label'], 'points': shape['points'],
                         'reason': shape.get('reason'), 'instance_id': f'{scene}:{modality}:gt:{index}'})
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    write_text_atomic(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def grouped_folds(rows, fold_count: int = 5, seed: int = 20260927):
    """Fold index per row; rows of one ``component_id`` share a fold, greedily balancing scene and anomaly counts."""
    rng = np.random.default_rng(seed)
    strata = sorted({r['anomaly_stratum'] for r in rows})
    keys = sorted({r['component_id'] for r in rows})
    vectors = {}
    for key in keys:
        group = [r for r in rows if r['component_id'] == key]
        vectors[key] = np.array([len(group), *[sum(r['anomaly_stratum'] == s for r in group) for s in strata],
                                 sum(int(r['eo_crack']) for r in group),
                                 sum(int(r['ir_hotspot']) for r in group)], dtype=float)
    target = np.maximum(np.stack(list(vectors.values())).sum(0) / fold_count, 1.0)
    tie = {k: float(rng.random()) for k in keys}
    order = sorted(keys, key=lambda k: (-float(np.linalg.norm(vectors[k] / target)), tie[k]))
    loads = np.zeros((fold_count, len(target)))
    assignment = {}
    for key in order:
        v = vectors[key]
        costs = (((loads + v - target) / target) ** 2 - ((loads - target) / target) ** 2).sum(1)
        chosen = min(rng.permutation(fold_count).tolist(), key=lambda f: costs[f])
        assignment[key] = chosen
        loads[chosen] += v
    return np.array([assignment[r['component_id']] for r in rows], dtype=int)


def train_rows(view: Path) -> list[dict]:
    manifest = Path(view) / 'manifest.csv'
    if manifest.is_file():
        with open(manifest, newline='', encoding='utf-8') as handle:
            return [r for r in csv.DictReader(handle) if r['split'] == 'train']
    with open(FOLDS_CSV, newline='', encoding='utf-8') as handle:
        return [dict(r, split='train') for r in csv.DictReader(handle)]


def inner_assignment(view: Path, folds: int = 3, seed: int = 20260927) -> dict[str, int]:
    rows = train_rows(view)
    return {r['scene_id'].zfill(4): int(f) for r, f in zip(rows, grouped_folds(rows, fold_count=folds, seed=seed))}
