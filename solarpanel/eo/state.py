"""EO crack state: three DINOv2-small crop classifiers and a per-frame relative rule, decided per module track.
Then, in pretrained DINOv2-small features, cracks far from the Training EO annotations are dropped, and a module's
cracks become ``solar_panel`` when no view has mean probability >= 0.5 or looks like a Training crack."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from solarpanel.common import tracks as common_tracks
from solarpanel.common.classifier import (BalancedStateBatchSampler, MaskedCropDataset, build_encoder, predict_logits,
                                          relative_scores, sampled_prior_offset, seed_everything, train_state_model)
from solarpanel.common.data import image_path, inner_assignment, label_files, scene_id_from_stem, write_text_atomic
from solarpanel.geometry import polygons, yolo


SEEDS = (20260920, 20260921, 20260922)
# square crop side (px); padding of the polygon's box on each side, as a fraction of the box width or height
CROP_SIZE, PADDING = 224, 0.10
RECIPE = dict(steps=1000, batch_size=8, accumulation=8, encoder_learning_rate=1e-5, head_learning_rate=1e-3,
              weight_decay=1e-4, warmup_steps=50)
ENCODER = 'dinov2'
RELATIVE_MARGIN = 12.0  # also crack when the mean probability's logit is at least this far above the frame median
RELATIVE_MIN_MODULES = 8  # the relative rule needs at least this many detections in the frame
MODULE_NEIGHBOURS = 10
MODULE_QUANTILE = 99.9  # percentile of the Training modules' held-out kNN distances beyond which a crack is dropped
# two crack claims are one module when their cosine similarity reaches this percentile of the Training normals'
# similarity to their nearest Training crack of another frame group
SAME_MODULE_QUANTILE = 99.0


def _attention_settings():
    """Process-wide setting: the later BERTScore uses it too."""
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def state_records(view: Path) -> list[dict[str, Any]]:
    records = []
    for path in label_files(view, 'train', 'EO'):
        scene = scene_id_from_stem(path.stem)
        image = str(Path(view) / 'train' / 'EO/image' / f'{path.stem}.jpg')
        for index, shape in enumerate(json.loads(path.read_text(encoding='utf-8'))['shapes']):
            records.append({'image_id': scene, 'instance_id': f'{scene}:EO:gt:{index}', 'points': shape['points'],
                            'image_path': image, 'state_target': int(shape['label'] == 'crack')})
    return records


def train(view: Path, output: Path, seed: int, *, workers: int = 2) -> Path:
    """Train one classifier on the Training EO annotations, save it to ``output`` and return ``output``.
    An existing ``output`` is returned untouched; the saved ``offset`` (logit) restores the Training crack prior."""
    if output.exists():
        return output
    seed_everything(seed)
    _attention_settings()
    records = state_records(view)
    targets = torch.tensor([float(r['state_target']) for r in records])
    offset = sampled_prior_offset(float(targets.mean()), 0.25)  # 0.25: the sampler's default positive_fraction
    model = build_encoder(ENCODER)
    sampler = BalancedStateBatchSampler(targets, batch_size=RECIPE['batch_size'],
                                        num_batches=RECIPE['steps'] * RECIPE['accumulation'], seed=seed)
    dataset = MaskedCropDataset(records, size=CROP_SIZE, padding_fraction=PADDING, train=True)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0,
                        generator=torch.Generator().manual_seed(seed))
    history = train_state_model(model, loader, steps=RECIPE['steps'], accumulation=RECIPE['accumulation'],
                                encoder_learning_rate=RECIPE['encoder_learning_rate'],
                                head_learning_rate=RECIPE['head_learning_rate'], weight_decay=RECIPE['weight_decay'],
                                warmup_steps=RECIPE['warmup_steps'], amp_dtype=torch.bfloat16)
    output.parent.mkdir(parents=True, exist_ok=True)
    # an existing output counts as finished: save under a temporary name, then rename
    partial = output.with_name(output.name + '.partial')
    payload = {'model': model.state_dict(), 'offset': offset, 'seed': seed, 'train_records': len(records),
               'recipe': RECIPE, 'encoder': ENCODER, 'history': history,
               'photometric_consistency': False}
    torch.save(payload, partial)
    partial.replace(output)
    return output


def probabilities(checkpoints: Sequence[Path], records: Sequence[dict[str, Any]], *,
                  workers: int = 4) -> list[list[float]]:
    """Prior-corrected crack probabilities: one list per record, one value per checkpoint."""
    _attention_settings()
    dataset = MaskedCropDataset(records, size=CROP_SIZE, padding_fraction=PADDING, train=False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=workers)
    per_model = []
    for path in checkpoints:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        model = build_encoder(payload.get('encoder', 'dinov2'))
        model.load_state_dict(payload['model'], strict=True)
        per_model.append(torch.sigmoid(predict_logits(model, loader, len(records),
                                                      torch.bfloat16) + float(payload['offset'])).tolist())
        del model
    return [list(p) for p in zip(*per_model)]


def decision_margin(probabilities: Sequence[float], relative: float) -> float:
    """Crack margin in logits: >= 0 when the mean probability is >= 0.5 or ``relative`` >= ``RELATIVE_MARGIN``."""
    p = min(max(sum(probabilities) / len(probabilities), 1e-7), 1 - 1e-7)
    margin = float(np.log(p / (1 - p)))
    return max(margin, relative - RELATIVE_MARGIN)


def track_consistent(records: Sequence[dict[str, Any]], probabilities: Sequence[Sequence[float]],
                     tracks: Sequence[Sequence[int]] | None = None) -> list[str]:
    """``crack`` or ``solar_panel`` per record from ``decision_margin``; ``consistent_flags`` decides whole tracks."""
    relative = relative_scores([r['image_id'] for r in records], probabilities, RELATIVE_MIN_MODULES)
    margins = [decision_margin(p, s) for p, s in zip(probabilities, relative)]
    flags = common_tracks.consistent_flags(margins, common_tracks.module_tracks(records) if tracks is None else tracks)
    return ['crack' if f else 'solar_panel' for f in flags]


@torch.inference_mode()
def module_embeddings(records: Sequence[dict[str, Any]], *, workers: int = 4, batch_size: int = 128) -> torch.Tensor:
    """L2-normalised features (CPU, one row per record) of the pretrained DINOv2-small on the state crops."""
    _attention_settings()
    model = build_encoder('dinov2').cuda().eval()
    loader = DataLoader(MaskedCropDataset(records, size=CROP_SIZE, padding_fraction=PADDING, train=False),
                        batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    out = torch.empty(len(records), model.feature_dim)
    for images, _, index in loader:
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            features = model.encode(images.cuda(non_blocking=True)).float()
        out[index.long()] = F.normalize(features, dim=1).cpu()
    del model
    return out


def knn_distance(query: torch.Tensor, reference: torch.Tensor, k: int = MODULE_NEIGHBOURS,
                 chunk: int = 4096) -> np.ndarray:
    """Per query row: 1 - mean cosine similarity to its ``k`` nearest ``reference`` rows (L2-normalised rows)."""
    reference = reference.cuda()
    out = [1 - (query[i:i + chunk].cuda() @ reference.T).topk(k, dim=1).values.mean(1).cpu()
           for i in range(0, len(query), chunk)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def unfamiliar_cracks(view: Path, records: Sequence[dict[str, Any]],
                      labels: Sequence[str]) -> tuple[set[int], dict[str, Any]]:
    """Indices of the ``crack`` records far from the Training modules (see ``MODULE_QUANTILE``), and a report."""
    cracks = [i for i, label in enumerate(labels) if label == 'crack']
    if not cracks:
        return set(), {'threshold': None, 'dropped': 0}
    reference_records = state_records(view)
    reference = module_embeddings(reference_records)
    inner = inner_assignment(view, 3)
    fold = np.array([inner[r['image_id']] for r in reference_records])
    held_out = np.concatenate([knn_distance(reference[torch.from_numpy(fold == f)],
                                            reference[torch.from_numpy(fold != f)])
                               for f in range(3)])
    threshold = float(np.percentile(held_out, MODULE_QUANTILE))
    distance = knn_distance(module_embeddings([records[i] for i in cracks]), reference)
    dropped = {i for i, d in zip(cracks, distance) if d > threshold}
    return dropped, {'threshold': threshold, 'crack_distances': [round(float(d), 4) for d in distance],
                     'dropped': len(dropped)}


def _components(view: Path, records: Sequence[dict[str, Any]], cache: Path | None) -> dict[str, str]:
    """Training frame -> representative of its group of frames joined by module tracks (tracks cached in ``cache``)."""
    if cache is not None and cache.exists():
        tracks = json.loads(cache.read_text(encoding='utf-8'))
    else:
        rows = [dict(r, image_path=image_path(Path(view) / 'train/EO/image', r['image_id'])) for r in records]
        tracks = [[rows[i]['image_id'] for i in t] for t in common_tracks.module_tracks(rows)]
        if cache is not None:
            write_text_atomic(cache, json.dumps(tracks))
    parent = {r['image_id']: r['image_id'] for r in records}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for frames in tracks:
        for f in frames[1:]:
            parent[find(f)] = find(frames[0])
    return {f: find(f) for f in parent}


def crack_type_veto(view: Path, records: Sequence[dict[str, Any]], labels: Sequence[str], probabilities,
                    tracks: Sequence[Sequence[int]] = (),
                    cache_dir: Path | None = None) -> tuple[set[int], dict[str, Any]]:
    """Indices of the ``crack`` records withdrawn as unlike Training cracks, and a report."""
    cracks = [i for i, label in enumerate(labels) if label == 'crack']
    if not cracks:
        return set(), {'withdrawn': 0}
    bank = state_records(view)
    feats = module_embeddings(bank).cuda()
    is_crack = np.array([r['state_target'] == 1 for r in bank])
    crack_idx = torch.from_numpy(np.where(is_crack)[0]).cuda()
    comp = _components(view, bank, None if cache_dir is None else Path(cache_dir) / 'eo_train_tracks.json')
    group = np.array([comp[r['image_id']] for r in bank])
    held = np.zeros(len(bank))
    for g in set(group[is_crack]) | set(group[~is_crack]):
        members = np.where(group == g)[0]
        s = feats[torch.from_numpy(members).cuda()] @ feats[crack_idx].T
        # below any cosine: the cracks of the same frame group do not count
        s[:, torch.from_numpy(np.isin(crack_idx.cpu().numpy(), members)).cuda()] = -2
        held[members] = s.max(1).values.cpu().numpy()
    tau = float(held[is_crack].min())
    rho = float(np.percentile(held[~is_crack], SAME_MODULE_QUANTILE))
    query = module_embeddings([records[i] for i in cracks]).cuda()
    evidence = (query @ feats[crack_idx].T).max(1).values.cpu().numpy()
    links = (query @ query.T).cpu().numpy()
    parent = list(range(len(cracks)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for a in range(len(cracks)):
        for b in range(a + 1, len(cracks)):
            if links[a, b] >= rho:
                parent[find(a)] = find(b)
    position = {i: k for k, i in enumerate(cracks)}
    for track in tracks:  # from all detections: module_tracks needs MIN_MATCHED matched views to link two frames
        members = [position[i] for i in track if i in position]
        for b in members[1:]:
            parent[find(b)] = find(members[0])
    modules: dict[int, list[int]] = {}
    for k in range(len(cracks)):
        modules.setdefault(find(k), []).append(k)
    withdrawn = set()
    for members in modules.values():
        supported = max(float(np.mean(probabilities[cracks[k]])) for k in members) >= 0.5
        if not supported and max(evidence[k] for k in members) < tau:
            withdrawn.update(cracks[k] for k in members)
    return withdrawn, {'tau': tau, 'rho': rho, 'withdrawn': len(withdrawn),
                       'evidence': {records[i]['instance_id']: round(float(e), 4) for i, e in zip(cracks, evidence)}}


def apply(view: Path, work: Path, eo_geometry: Path, checkpoints: Sequence[Path]) -> list[dict[str, Any]]:
    """EO prediction rows of the detections in ``eo_geometry``, except the ``crack`` ones far from the Training modules;
    withdrawn ``crack`` claims become ``solar_panel``. Writes ``eo_unfamiliar.json`` and ``eo_crack_type.json`` to
    ``work`` and caches the Training tracks there."""
    rows = yolo.instances(eo_geometry, 'EO')
    records = [dict(r, image_path=image_path(Path(view) / 'test' / 'EO/image', r['image_id'])) for r in rows]
    per_model = probabilities(checkpoints, records)
    tracks = common_tracks.module_tracks(records)
    labels = track_consistent(records, per_model, tracks)
    dropped, report = unfamiliar_cracks(view, records, labels)
    (Path(work) / 'eo_unfamiliar.json').write_text(json.dumps(report), encoding='utf-8')
    kept = [i for i in range(len(rows)) if i not in dropped]
    position = {i: k for k, i in enumerate(kept)}
    kept_tracks = [[position[i] for i in t if i in position] for t in tracks]
    withdrawn, type_report = crack_type_veto(view, [records[i] for i in kept], [labels[i] for i in kept],
                                             [per_model[i] for i in kept], tracks=kept_tracks,
                                             cache_dir=Path(work))
    withdrawn = {kept[i] for i in withdrawn}
    labels = ['solar_panel' if i in withdrawn else label for i, label in enumerate(labels)]
    (Path(work) / 'eo_crack_type.json').write_text(json.dumps(type_report), encoding='utf-8')
    return [{'image_id': r['image_id'], 'modality': 'EO', 'instance_id': r['instance_id'], 'score': float(r['score']),
             'points': polygons.module_polygon(r['points'], polygons.image_size(records[i]['image_path'])),
             'reason': None, 'label': label,
             'state_probabilities': p}
            for i, (r, p, label) in enumerate(zip(rows, per_model, labels)) if i not in dropped]
