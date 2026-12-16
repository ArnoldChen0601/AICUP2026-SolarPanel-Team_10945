"""YOLO26m-seg module segmentation: a single-class detector per modality and seed, each job in a child process.

A job trains on the train split of ``view`` (or reuses its finished run) and writes one row per contour, in native
pixel coordinates, to ``<work>/yolo_<modality>[_seed<seed>]/<split>_predictions.jsonl``.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from solarpanel.common.data import (LABELS_BY_MODALITY, label_files, luma, scene_id_from_stem, write_jsonl,
                                    write_text_atomic)
from solarpanel.common.paths import (YOLO_INIT, YOLO_INIT_SHA256, YOLO_PACKAGE_VERSION, configure_ultralytics_paths,
                                     file_sha256)


# imgsz in px
RECIPES = {'EO': dict(imgsz=1280, batch=4, predict_batch=1), 'IR': dict(imgsz=960, batch=8, predict_batch=8)}
# NOMINAL_BATCH: Ultralytics ``nbs``, the images per optimizer step after warm-up; SEED: the reference detector's seed
EPOCHS, NOMINAL_BATCH, SEED = 30, 64, 20260920
INSTANCE_SCORE = 0.25  # least detector score of a module instance (inclusive)


def is_gray_image(path: Path) -> bool:
    with Image.open(path) as image:
        array = np.asarray(image.convert('RGB'))
    return bool((array[..., 0] == array[..., 1]).all() and (array[..., 1] == array[..., 2]).all())


def ir_input(path: Path) -> np.ndarray:
    """Detector input of an IR frame: its luma in three equal channels (H x W x 3 uint8), so BGR equals RGB."""
    with Image.open(path) as image:
        gray = luma(np.asarray(image.convert('RGB')))
    return np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=2))


def _polygon_points(points: Sequence[Sequence[float]]) -> list[list[float]]:
    values = [[float(x), float(y)] for x, y in points]
    if len(values) == 2:  # a Labelme rectangle stores two opposite corners
        (x0, y0), (x1, y1) = values
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        values = [[left, top], [right, top], [right, bottom], [left, bottom]]
    if len(values) < 3:
        raise ValueError(f'YOLO segmentation needs at least three points: {values}')
    return values


def prepare_yolo_dataset(view: Path, output_root: Path, modality: str) -> Path:
    """Write a single-class YOLO dataset of the train split under ``output_root``; return its ``dataset.yaml``."""
    output_root = Path(output_root).resolve()
    yaml_path = output_root / 'dataset.yaml'
    if yaml_path.exists():
        return yaml_path
    for label in label_files(view, 'train', modality):
        payload = json.loads(label.read_text(encoding='utf-8'))
        width, height = int(payload['imageWidth']), int(payload['imageHeight'])
        lines = []
        for shape in payload['shapes']:
            if shape['label'] not in LABELS_BY_MODALITY[modality]:
                raise ValueError(f'Unexpected label {shape["label"]!r} in {label}')
            coordinates = []
            for x, y in _polygon_points(shape['points']):
                coordinates += [f'{min(1.0, max(0.0, x / width)):.10f}', f'{min(1.0, max(0.0, y / height)):.10f}']
            lines.append(' '.join(('0', *coordinates)))
        target = output_root / 'labels/train' / f'{label.stem}.txt'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        image = (Path(view) / 'train' / modality / 'image' / f'{label.stem}.jpg').resolve()
        link = output_root / 'images/train' / image.name
        link.parent.mkdir(parents=True, exist_ok=True)
        # IR trains on the luma that predict_yolo feeds (ir_input); a gray frame is its own luma
        if modality == 'IR' and not is_gray_image(image):
            Image.fromarray(ir_input(image)).save(link.with_suffix('.png'))
        elif not link.exists():
            link.symlink_to(image)
    # ``val`` names the train images, so the final-epoch validation of Ultralytics reads no held-out label
    write_text_atomic(yaml_path, yaml.safe_dump(
        {'path': str(output_root), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'panel'}},
        sort_keys=False))
    return yaml_path


class _DepthwiseConvNoCudnn(torch.autograd.Function):
    # The pinned cuDNN's depthwise weight-gradient kernel is not bitwise reproducible, even with cudnn.deterministic.

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float16)
    def forward(ctx, x, weight, stride, padding, dilation, groups):
        ctx.save_for_backward(x, weight)
        ctx.conv = (stride, padding, dilation, groups)
        with torch.backends.cudnn.flags(enabled=False):
            return torch.nn.functional.conv2d(x, weight, None, stride, padding, dilation, groups)

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.conv
        with torch.backends.cudnn.flags(enabled=False):
            grad_x, grad_w, _ = torch.ops.aten.convolution_backward(
                grad.contiguous(), x, weight, None, stride, padding, dilation, False, [0, 0], groups,
                [ctx.needs_input_grad[0], ctx.needs_input_grad[1], False])
        return grad_x, grad_w, None, None, None, None


@contextmanager
def deterministic_depthwise_convolutions():
    """While active, CUDA depthwise ``Conv2d`` calls that need gradients run ``_DepthwiseConvNoCudnn``."""
    conv_class = torch.nn.Conv2d
    original = conv_class._conv_forward

    def forward(self, x, weight, bias):
        if (self.groups > 1 and self.groups == self.in_channels and bias is None and self.padding_mode == 'zeros'
                and isinstance(self.padding, tuple) and x.is_cuda and torch.is_grad_enabled()
                and (x.requires_grad or weight.requires_grad)):
            return _DepthwiseConvNoCudnn.apply(x, weight, self.stride, self.padding, self.dilation, self.groups)
        return original(self, x, weight, bias)

    conv_class._conv_forward = forward
    try:
        yield
    finally:
        conv_class._conv_forward = original


TRAIN_COMPLETE = 'train_complete.json'


def trained_epochs(run_dir: Path) -> int:
    try:
        with open(Path(run_dir) / 'results.csv', newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row][1:]
        return int(float(rows[-1][0])) if rows else 0
    except (OSError, ValueError, IndexError):
        return 0


def _marker_seed(run_dir: Path):
    try:
        return json.loads((Path(run_dir) / TRAIN_COMPLETE).read_text(encoding='utf-8')).get('seed')
    except (OSError, ValueError, AttributeError):
        return None


def yolo_run_complete(run_dir: Path, seed: int = SEED) -> bool:
    """Whether ``run_dir`` holds a finished run of ``seed`` (``last.pt``, saved every epoch, proves nothing alone)."""
    run_dir = Path(run_dir)
    if not (run_dir / 'weights/last.pt').is_file():
        return False
    recorded = _marker_seed(run_dir)  # None: no marker, an unreadable one, or one without a seed
    if seed != SEED:
        return recorded == seed
    if (run_dir / TRAIN_COMPLETE).is_file():
        return recorded in (None, SEED)
    return trained_epochs(run_dir) == EPOCHS


def set_aside(run_dir: Path) -> Path:
    target, number = run_dir.with_name(run_dir.name + '.incomplete'), 0
    while target.exists():
        number += 1
        target = run_dir.with_name(f'{run_dir.name}.incomplete.{number}')
    run_dir.rename(target)
    return target


def train_yolo(dataset_yaml: Path, output_dir: Path, modality: str, seed: int = SEED) -> Path:
    """Train ``RECIPES[modality]`` from the pinned ``yolo26m-seg.pt`` (or reuse a finished run); return ``last.pt``."""
    output_dir = Path(output_dir).resolve()
    last = output_dir / 'weights/last.pt'
    if yolo_run_complete(output_dir, seed):
        return last
    if output_dir.exists():
        done = trained_epochs(output_dir)
        print(f'YOLO training in {output_dir} did not finish ({done} of {EPOCHS} epochs recorded): moved to '
              f'{set_aside(output_dir)}; training again', flush=True)
    configure_ultralytics_paths()
    from ultralytics import YOLO, __version__  # only after configure_ultralytics_paths
    if __version__ != YOLO_PACKAGE_VERSION:
        raise RuntimeError(f'Expected ultralytics {YOLO_PACKAGE_VERSION}, got {__version__}')
    if file_sha256(YOLO_INIT) != YOLO_INIT_SHA256:
        raise ValueError('yolo26m-seg.pt differs from the pinned release')
    recipe = RECIPES[modality]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # EO only: the IR recipe trains bitwise reproducibly on the stock cuDNN path.
    with deterministic_depthwise_convolutions() if modality == 'EO' else nullcontext():
        # patience=0 turns early stopping off, so a finished run records all EPOCHS epochs (yolo_run_complete)
        YOLO(str(YOLO_INIT)).train(data=str(dataset_yaml), epochs=EPOCHS, imgsz=recipe['imgsz'], batch=recipe['batch'],
                                   nbs=NOMINAL_BATCH, device=0, workers=8, seed=seed, deterministic=True,
                                   project=str(output_dir.parent), name=output_dir.name, exist_ok=True, pretrained=True,
                                   val=False, plots=False, save=True, save_period=-1, patience=0, cache=False,
                                   verbose=True)
    if not last.is_file():
        raise FileNotFoundError(last)
    write_text_atomic(output_dir / TRAIN_COMPLETE, json.dumps({'epochs': EPOCHS, 'imgsz': recipe['imgsz'], 'seed': seed,
                                                              'ultralytics': __version__}, indent=1) + '\n')
    return last


def _simplify_polygon(points: np.ndarray, maximum_vertices: int = 100) -> list[list[float]]:
    contour = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(contour) < 3:
        return []
    perimeter = float(cv2.arcLength(contour, True))
    epsilon, simplified = 0.0005, contour
    while len(simplified) > maximum_vertices and epsilon <= 0.05:
        simplified = cv2.approxPolyDP(contour, epsilon * perimeter, True)
        epsilon *= 1.5
    values = simplified.reshape(-1, 2)
    return [] if len(values) < 3 else [[float(x), float(y)] for x, y in values]


def predict_yolo(checkpoint: Path, image_dir: Path, modality: str, output: Path) -> Path:
    """Write ``output`` (reused if present): one row per contour, in native pixels, of every frame in ``image_dir``."""
    if Path(output).exists():
        return Path(output)
    configure_ultralytics_paths()
    from ultralytics import YOLO  # only after configure_ultralytics_paths
    recipe = RECIPES[modality]
    model = YOLO(str(Path(checkpoint).resolve()))
    # conf=0.001 keeps low-score detections in the file; ``instances`` applies INSTANCE_SCORE
    options = dict(imgsz=recipe['imgsz'], conf=0.001, iou=0.70, max_det=300, device=0, retina_masks=True,
                   agnostic_nms=True, nms=True, verbose=False)
    if modality == 'IR':
        files = sorted(Path(image_dir).glob('*.jpg'))
        batches = (files[i:i + recipe['predict_batch']] for i in range(0, len(files), recipe['predict_batch']))
        results = ((f, r) for batch in batches
                   for f, r in zip(batch, model.predict(source=[ir_input(f) for f in batch], batch=len(batch),
                                                        **options)))
    else:
        results = ((Path(r.path), r) for r in model.predict(source=str(image_dir), batch=recipe['predict_batch'],
                                                             stream=True, **options))
    rows = []
    for path, result in results:
        if result.boxes is None or result.masks is None:
            continue
        scene = scene_id_from_stem(path.stem)
        for index, (score, polygon) in enumerate(zip(result.boxes.conf.detach().cpu().tolist(), result.masks.xy)):
            points = _simplify_polygon(np.asarray(polygon))
            if len(points) >= 3:
                rows.append({'image_id': scene, 'modality': modality, 'label': 'solar_panel', 'score': float(score),
                             'points': points, 'instance_id': f'{scene}:{modality}:yolo26:{index}'})
    write_jsonl(output, rows)
    return Path(output)


def yolo_directory(work: Path, modality: str, seed: int = SEED) -> Path:
    return Path(work) / (f'yolo_{modality.lower()}' if seed == SEED else f'yolo_{modality.lower()}_seed{seed}')


def run_job(view: Path, work: Path, modality: str, split: str = 'test', seed: int = SEED) -> Path:
    out = yolo_directory(work, modality, seed)
    dataset_yaml = prepare_yolo_dataset(view, out / 'adapter', modality)
    checkpoint = train_yolo(dataset_yaml, out / 'yolo26m-seg', modality, seed)
    return predict_yolo(checkpoint, Path(view) / split / modality / 'image', modality,
                        out / f'{split}_predictions.jsonl')


def raw_polygons(*predictions: Path) -> dict[str, np.ndarray]:
    contours = {}
    for path in predictions:
        with open(path, encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                contours[row['instance_id']] = np.asarray(row['points'], float)
    return contours


def instances(predictions: Path, modality: str) -> list[dict[str, Any]]:
    rows = []
    for line in open(predictions, encoding='utf-8'):
        row = json.loads(line)
        if row['modality'].upper() == modality and float(row.get('score', 1.0)) >= INSTANCE_SCORE:
            rows.append(dict(row, image_id=str(row['image_id']).zfill(4)))
    return rows


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def checkpoint_complete(path: Path) -> bool:
    """Whether ``path`` is a ``torch.save`` zip listing a ``data.pkl``; a truncated file has no central directory."""
    try:
        with zipfile.ZipFile(path) as archive:
            return any(name.endswith('data.pkl') for name in archive.namelist())
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def set_aside_unloadable(run_dir: Path, seed: int = SEED) -> Path | None:
    """Set aside a run that ``yolo_run_complete`` accepts without a marker but whose ``last.pt`` is truncated."""
    run_dir = Path(run_dir).resolve()
    if (run_dir / TRAIN_COMPLETE).is_file() or not yolo_run_complete(run_dir, seed):
        return None
    last = run_dir / 'weights/last.pt'
    # Ultralytics records an epoch in results.csv before saving last.pt: a run killed in its final save looks finished
    if checkpoint_complete(last):
        return None
    target = set_aside(run_dir)
    print(f'YOLO run {run_dir} has all epochs recorded but no loadable last.pt (interrupted while saving): '
          f'moved to {target}', flush=True)
    return target


def geometry_for_view(view: Path, work: Path, modality: str, split: str = 'test', seed: int = SEED) -> Path:
    """Return the predictions file of one job, first running ``main`` in a child Python process when it is missing.

    The job's DataLoader workers, pinned host memory and CUDA context end with the child, so this process stays small.
    """
    out = yolo_directory(work, modality, seed)
    predictions = out / f'{split}_predictions.jsonl'
    if predictions.exists():
        return predictions
    set_aside_unloadable(out / 'yolo26m-seg', seed)
    # Configure and import ultralytics here as in the child: the import sets process-wide state (for example
    # cv2.setNumThreads(0)) that the later stages of this process run under.
    from solarpanel.common.paths import configure_ultralytics_paths
    configure_ultralytics_paths()
    import ultralytics  # noqa: F401
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(PACKAGE_ROOT)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    sys.stdout.flush()
    sys.stderr.flush()
    child = 'import sys; from solarpanel.geometry.yolo import main; main(sys.argv[1:])'
    subprocess.run([sys.executable, '-B', '-c', child, str(view), str(work), modality, split, str(seed)], env=env,
                   check=True)
    if not predictions.exists():
        raise FileNotFoundError(f'{predictions}: the YOLO job finished without writing it')
    return predictions


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description='One YOLO26m-seg job: train or reuse on the view, predict a split '
                    '(the child of geometry_for_view).')
    parser.add_argument('view', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('modality', choices=('EO', 'IR'))
    parser.add_argument('split')
    parser.add_argument('seed', type=int)
    args = parser.parse_args(argv)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # deterministic cuBLAS; set before the first CUDA call
    run_job(args.view, args.work, args.modality, args.split, args.seed)
