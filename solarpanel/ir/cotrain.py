"""Test-time co-training for pseudo-colour IR: students choose the ``hotspot`` views, the teacher their number.

Students learn from the teacher's Training records, pseudo-labelled Testing tracks and a symmetric KL between two
views of a track; falsecolor/module_identity.py reads ``student_testing.json``, hotspot_relabel.py ``report.json``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from solarpanel.common import classifier, tracks as common_tracks
from solarpanel.common.data import inner_assignment
from solarpanel.common.paths import PRETRAINED_ROOT, file_sha256
from solarpanel.geometry import polygons as geometry_polygons, yolo
from solarpanel.ir import site_normal, state as ir_state

STUDENT_SEEDS = (20260920, 20260921, 20260922, 20260923, 20260924)
SPLIT_SEED = 20261004
# optimizer updates, supervised crops per update, crops per micro-batch, view pairs per update, DataLoader workers
STEPS, BATCH, MICRO, PAIRS, WORKERS = 1000, 64, 16, 16, 2
CROP_PX, CONTEXT_FRACTION = 128, .25  # context margin per side as a fraction of the box extent


def decision_margins(records, probabilities, threshold):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or len(p) != len(records) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid ensemble probabilities')
    relative = classifier.relative_scores([r['image_id'] for r in records], p.tolist(), ir_state.RELATIVE_MIN_MODULES)
    return np.asarray([ir_state.decision_margin(threshold, values, score) for values, score in zip(p, relative)])


def rules_in_force(*, budget_source) -> dict:
    return dict(budget_source=budget_source, decision_unit='view')


def rerank_per_view(teacher_flags, student_margins, tracks, encodings, source_encodings, *, external_budget, tie_keys):
    """Per-view rule: in each encoding not in ``source_encodings``, flag the views of highest ``student_margins``.

    As many are flagged as ``teacher_flags`` flags in that encoding; returns (flags, report).
    """
    margins = np.asarray(student_margins, dtype=float)
    if len(margins) != len(teacher_flags) or not np.isfinite(margins).all():
        raise ValueError('Invalid student margins')
    if set(encodings) <= set(source_encodings):
        raise ValueError('The per-view decision unit needs an adapted encoding; every encoding of the target is a '
                         'source encoding, so it would change nothing')
    if tie_keys is None or len(tie_keys) != len(margins):
        raise ValueError('The per-view decision unit orders equal margins by tie_keys (the instance ids): '
                         'one per record')
    flags = np.asarray(teacher_flags, dtype=bool).copy()
    natural = np.asarray(common_tracks.consistent_flags(margins, tracks), dtype=bool)
    report = {'domains': {}, 'student_natural_projected_total': int(natural.sum())}
    for encoding in sorted(set(encodings)):
        eligible = np.asarray([e == encoding for e in encodings])
        budget = int(flags[eligible].sum())
        item = dict(teacher_budget=budget, adapted=encoding not in source_encodings,
                    student_natural_raw=int(((margins >= 0) & eligible).sum()),
                    student_natural_projected=int((natural & eligible).sum()))
        report['domains'][encoding] = item
        if encoding in source_encodings:
            continue
        domain_tracks = [t for t in tracks if eligible[t[0]]]
        if any(not eligible[t].all() for t in domain_tracks):
            raise ValueError('Mixed encoding track')
        indices = np.flatnonzero(eligible)
        order = sorted(indices.tolist(), key=lambda i: (-float(margins[i]), tie_keys[i]))
        flags[indices] = False
        flags[order[:budget]] = True
        item.update(decision_unit='view', preprojection_count=budget, postprojection_count=budget,
                    projection='per_view', shortfall=0)
        if 0 < budget < len(order):
            high, low = float(margins[order[budget - 1]]), float(margins[order[budget]])
            item.update(cutoff=(high + low) / 2, cutoff_gap=high - low, tie_at_cutoff=high == low,
                        tie_broken_by='instance_id')
        else:
            item.update(cutoff=None, cutoff_gap=None, tie_at_cutoff=False, tie_broken_by='instance_id')
    try:
        base = np.asarray(whole_track_flags(teacher_flags, student_margins, tracks, encodings, source_encodings,
                                            external_budget=external_budget), dtype=bool)
        error = None
    except ValueError as problem:
        base, error = None, f'ValueError: {problem}'
    for encoding, item in report['domains'].items():
        if item['adapted']:
            eligible = np.asarray([e == encoding for e in encodings])
            item['against_track_base'] = (dict(error=error) if base is None else
                                          dict(base_flagged=int(base[eligible].sum()),
                                               view_flagged=int(flags[eligible].sum()),
                                               views_in=int((flags & ~base)[eligible].sum()),
                                               views_out=int((~flags & base)[eligible].sum())))
            if base is not None:
                item['track_only_ids'] = sorted(tie_keys[i] for i in np.flatnonzero(~flags & base & eligible))
    return flags.tolist(), report


def whole_track_flags(teacher_flags, student_margins, tracks, encodings, source_encodings, *, external_budget):
    """Whole-track rule: in each adapted encoding, flag whole tracks within the teacher's count; returns the flags."""
    margins = np.asarray(student_margins, dtype=float)
    if len(margins) != len(teacher_flags) or not np.isfinite(margins).all():
        raise ValueError('Invalid student margins')
    flags = np.asarray(teacher_flags, dtype=bool).copy()
    natural = np.asarray(common_tracks.consistent_flags(margins, tracks), dtype=bool)
    report = {'domains': {}, 'student_natural_projected_total': int(natural.sum())}
    for encoding in sorted(set(encodings)):
        eligible = np.asarray([e == encoding for e in encodings])
        budget = int(flags[eligible].sum())
        item = dict(teacher_budget=budget, adapted=encoding not in source_encodings,
                    student_natural_raw=int(((margins >= 0) & eligible).sum()),
                    student_natural_projected=int((natural & eligible).sum()))
        report['domains'][encoding] = item
        if encoding in source_encodings:
            continue
        domain_tracks = [t for t in tracks if eligible[t[0]]]
        if any(not eligible[t].all() for t in domain_tracks):
            raise ValueError('Mixed encoding track')
        indices = np.flatnonzero(eligible)
        ranked = indices[np.argsort(-margins[indices], kind='stable')]
        if budget in (0, len(indices)):
            flags[indices] = bool(budget)
            item.update(cutoff=None, cutoff_gap=None, preprojection_count=budget, postprojection_count=budget)
            continue
        high, low = margins[ranked[budget - 1]], margins[ranked[budget]]
        if not high > low:
            raise ValueError('Student cutoff tie: candidate unverified')
        cutoff = float((high + low) / 2)
        shifted = margins - cutoff
        if int((shifted[eligible] >= 0).sum()) != budget:
            raise ValueError('Cutoff cannot represent the teacher budget')
        if external_budget:
            projected, _ = common_tracks.project_tracks(shifted, domain_tracks, budget_exact=True)
            projected = np.asarray(projected, dtype=bool)
        else:
            projected = np.asarray(common_tracks.consistent_flags(shifted, domain_tracks), dtype=bool)
        count = int(projected[eligible].sum())
        if count != budget and not (external_budget and count < budget):
            raise ValueError(f'Whole-track projection changes {encoding} budget: {budget} -> {count}')
        flags[eligible] = projected[eligible]
        item.update(cutoff=cutoff, cutoff_gap=float(high - low), preprojection_count=budget, postprojection_count=count)
        if external_budget:
            item.update(projection='budget_exact', shortfall=budget - count)
    return flags.tolist()


def settings() -> dict:
    """Co-training options recorded in the run report and the student provenance; only ``seeds`` is read."""
    return dict(pseudo_source='consensus', consistency_only_region=True, seeds=[int(s) for s in STUDENT_SEEDS])


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def acquisition_encoding(path) -> str:
    """``'gray'`` when the three channels are equal at every pixel, else ``'FC'`` (pseudo-colour)."""
    return 'gray' if yolo.is_gray_image(Path(path)) else 'FC'


def acquisition_scope(view, records):
    """Encoding per record, the set of Training IR encodings, and the image counts per encoding (Training, target)."""
    training = sorted((Path(view) / 'train/IR/image').glob('*.jpg'))
    if not training:
        raise ValueError('Cannot determine source acquisition encodings without Training images')
    source = Counter(acquisition_encoding(p) for p in training)
    target = {r['image_path']: None for r in records}
    target = {p: acquisition_encoding(p) for p in target}
    encodings = [target[r['image_path']] for r in records]
    return encodings, set(source), {'training_images': dict(source), 'target_images': dict(Counter(target.values()))}


def track_records(records, selection):
    """Copies of ``records`` with the polygons used for tracking: the output polygon without its quadrilateral fit."""
    rows = []
    for record in records:
        points = record['points']
        if selection['offset_distance'] and geometry_polygons.short_side(points) < selection['offset_size']:
            points = geometry_polygons.correct_small_polygon(points, selection['offset_size'],
                                                             selection['offset_distance'])
        else:
            points = geometry_polygons.pixel_edge(points, geometry_polygons.PIXEL_EDGE_OFFSET)
        rows.append(dict(record, points=points))
    return rows


def pseudo_label(values):
    """Rule label of a track from its teacher margins: 1, 0 or None (no label)."""
    values = np.asarray(values)
    if np.median(values) >= 1 and 3 * int((values >= 0).sum()) >= 2 * len(values):
        return 1
    if values.max() <= -1:
        return 0
    return None


def polygon_hash(records, indices) -> str:
    """SHA-256 of the polygons of ``indices``, independent of their order and of any id: the last tie-break key."""
    parts = sorted(
        hashlib.sha256(json.dumps(np.asarray(records[i]['points'], dtype=float).tolist()).encode()).hexdigest()
        for i in indices)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def consensus_selection(records, tracks, teacher_margins, evidence, positives: int, negatives: int):
    """Pseudo-label tracks by the sum of the z-scored track medians of ``teacher_margins`` and ``evidence``.

    Returns (positive, negative, audit): the top ``positives`` and the bottom ``negatives`` positions in ``tracks``.
    """
    margins, evidence = np.asarray(teacher_margins, dtype=float), np.asarray(evidence, dtype=float)
    if margins.shape != evidence.shape:
        raise ValueError('Evidence must align with the teacher margins')
    if positives < 0 or negatives < 0 or positives + negatives > len(tracks):
        raise ValueError('Consensus quotas do not fit the eligible tracks')
    median_margin = np.array([np.median(margins[t]) for t in tracks])
    median_evidence = np.array([np.median(evidence[t]) for t in tracks])
    if not (np.isfinite(median_margin).all() and np.isfinite(median_evidence).all()):
        raise ValueError('Non-finite consensus evidence')
    spread = (float(median_margin.std()), float(median_evidence.std()))
    if min(spread) <= 1e-12:
        raise ValueError('Constant evidence cannot be standardised')
    score = (median_margin - median_margin.mean()) / spread[0] + (median_evidence - median_evidence.mean()) / spread[1]
    if not np.isfinite(score).all():
        raise ValueError('Non-finite consensus score')
    keys = [(float(score[j]), float(median_margin[j]), float(median_evidence[j]), polygon_hash(records, tracks[j]))
            for j in range(len(tracks))]
    order = sorted(range(len(tracks)), key=keys.__getitem__)
    boundaries = {}
    for name, cut in (('negative', negatives), ('positive', len(order) - positives)):
        if 0 < cut < len(order):
            low, high = order[cut - 1], order[cut]
            boundaries[name] = dict(score_below=keys[low][0], score_above=keys[high][0],
                                    gap=keys[high][0] - keys[low][0],
                                    score_tie=keys[low][0] == keys[high][0])
            if keys[low] == keys[high]:
                raise ValueError('Consensus tie at a pseudo-label quota boundary; no ID or order fallback')
    positive, negative = set(order[len(order) - positives:]), set(order[:negatives])
    return positive, negative, dict(eligible_tracks=len(tracks), positive_tracks=len(positive),
                                    negative_tracks=len(negative),
                                    abstaining_tracks=len(tracks) - len(positive) - len(negative),
                                    boundaries=boundaries,
                                    teacher_margin_mean_std=[float(median_margin.mean()), spread[0]],
                                    evidence_mean_std=[float(median_evidence.mean()), spread[1]])


def make_split(records, encodings, tracks, teacher_margins, consensus, report):
    """Split the tracks of each encoding 70/30 into ``train`` and ``held_out``; returns the manifest.

    The manifest key ``site`` holds the encoding. For an encoding in ``consensus``, ``consensus_selection`` picks the
    train labels with the rule's positive and negative counts and ``report['consensus']`` gets its audit.
    """
    if len({r['instance_id'] for r in records}) != len(records):
        raise ValueError('Duplicate instance IDs')
    seen = set()
    for track in tracks:
        if len(track) < 2 or seen.intersection(track) or len(set(track)) != len(track):
            raise ValueError('Tracks must be disjoint and contain distinct natural views')
        if len({records[i]['image_id'] for i in track}) != len(track) or len({encodings[i] for i in track}) != 1:
            raise ValueError('Ambiguous frame identity or mixed acquisition encodings in a track')
        seen.update(track)
    rng, manifest = np.random.default_rng(SPLIT_SEED), []
    # one generator serves both encodings, so this order fixes the permutation each encoding gets
    for encoding in ('FC', 'gray'):
        groups = sorted([t for t in tracks if encodings[t[0]] == encoding],
                        key=lambda t: tuple(sorted(records[i]['instance_id'] for i in t)))
        train = set(rng.permutation(len(groups))[:int(.7 * len(groups))].tolist())
        for k, track in enumerate(groups):
            ids = [records[i]['instance_id'] for i in track]
            values = np.asarray(teacher_margins)[track]
            manifest.append(dict(track_key=hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:20],
                                 instance_ids=ids, site=encoding, split='train' if k in train else 'held_out',
                                 pseudo_label=pseudo_label(values) if k in train else None,
                                 teacher_median_margin=float(np.median(values)), teacher_max_margin=float(values.max()),
                                 positive_views=int((values >= 0).sum())))
        if encoding in consensus:
            entries = manifest[len(manifest) - len(groups):]
            eligible = [k for k, entry in enumerate(entries) if entry['split'] == 'train']
            rule = {k: entries[k]['pseudo_label'] for k in eligible}
            positive, negative, audit = consensus_selection(
                records, [groups[k] for k in eligible], teacher_margins, consensus[encoding],
                sum(v == 1 for v in rule.values()), sum(v == 0 for v in rule.values()))
            rule_positive = {j for j, k in enumerate(eligible) if rule[k] == 1}
            audit.update(rule_positive_overlap=len(positive & rule_positive), rule_positive_tracks=len(rule_positive),
                         positive_views=sum(len(groups[eligible[j]]) for j in positive),
                         negative_views=sum(len(groups[eligible[j]]) for j in negative))
            for j, k in enumerate(eligible):
                entries[k]['pseudo_label'] = 1 if j in positive else 0 if j in negative else None
            report.setdefault('consensus', {})[encoding] = audit
    if len(manifest) != len(tracks):
        raise ValueError('Unsupported acquisition encoding')
    return manifest


def consistency_region(manifest, encodings):
    """Copy of ``manifest`` with the held-out tracks of ``encodings`` moved to ``train``, unlabelled (KL loss only)."""
    result = copy.deepcopy(manifest)
    for item in result:
        if item['site'] in encodings and item['split'] == 'held_out':
            if item['pseudo_label'] is not None:
                raise ValueError('A held-out track must not carry a pseudo-label')
            item['split'] = 'train'
    return result


def site_normal_evidence(records, selection, tracks, encodings, adapted):
    """Site-normal anomaly scores of the views of each ``adapted`` encoding on their output polygons, by encoding.

    Returns ({encoding: score per record}, {encoding: metadata}); each encoding's views form their own bank.
    """
    evidence, meta = {}, {}
    for encoding in adapted:
        indices = [i for i, e in enumerate(encodings) if e == encoding]
        polygons = [None] * len(records)
        for i in indices:
            polygons[i] = geometry_polygons.output_polygon(records[i], selection)
        evidence[encoding], meta[encoding] = site_normal.anomaly_scores(records, polygons, tracks, indices)
    return evidence, meta


def labelled_training(view, work):
    """The teacher's training records: every Training annotation plus the cross-fit boxes labelled by them."""
    scenes = sorted(inner_assignment(view))
    truth = {s: ir_state._train_records(view, s) for s in scenes}
    predicted = ir_state._geometry_records(Path(work) / 'crossfit_geometry.jsonl', Path(view) / 'train/IR/image')
    if not {r['image_id'] for r in predicted} <= set(scenes):
        raise ValueError('Crossfit geometry contains scenes outside Training')
    return [r for s in scenes for r in truth[s]] + ir_state._label_by_ground_truth(predicted, truth)


def pseudo_records(testing, manifest):
    by_id = {r['instance_id']: r for r in testing}
    forbidden = {i for t in manifest if t['split'] == 'held_out' for i in t['instance_ids']}
    result = [dict(by_id[i], state_target=t['pseudo_label']) for t in manifest if t['split'] == 'train'
              for i in t['instance_ids'] if t['pseudo_label'] is not None]
    if forbidden.intersection(r['instance_id'] for r in result):
        raise ValueError('Held-out view in pseudo-label training')
    return result


class PairDataset(Dataset):
    """Item ``k``: augmented crops of two distinct random views of train track ``k``, shape (2, 3, CROP_PX, CROP_PX)."""

    def __init__(self, testing, manifest):
        by_id = {r['instance_id']: r for r in testing}
        records, self.groups = [], []
        forbidden = {i for m in manifest if m['split'] == 'held_out' for i in m['instance_ids']}
        for m in manifest:
            if m['split'] != 'train':
                continue
            if forbidden.intersection(m['instance_ids']):
                raise ValueError('Held-out view in consistency training')
            self.groups.append(list(range(len(records), len(records) + len(m['instance_ids']))))
            records.extend(dict(by_id[i], state_target=0) for i in m['instance_ids'])
        if not self.groups or any(len(g) < 2 for g in self.groups):
            raise ValueError('Co-training requires train tracks with at least two natural views')
        self.dataset = classifier.ContextCropDataset(records, size=CROP_PX, train=True,
                                                     padding_fraction=CONTEXT_FRACTION)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        group = self.groups[index]
        a = int(torch.randint(len(group), ()))
        b = int(torch.randint(len(group) - 1, ()))
        b += int(b >= a)
        return torch.stack([self.dataset[group[a]][0], self.dataset[group[b]][0]])


class PairSampler:
    def __init__(self, count, seed):
        self.count, self.seed = count, seed

    def __len__(self):
        return STEPS

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(STEPS):
            yield torch.randint(self.count, (PAIRS,), generator=generator).tolist()


def symmetric_kl(a, b):
    """Batch mean of half the symmetric KL of Bernoulli logits a, b, using KL(p||q) + KL(q||p) = (p - q)(a - b)."""
    a, b = a.float(), b.float()
    return .5 * ((a.sigmoid() - b.sigmoid()) * (a - b)).mean()


def build_model(*, pretrained=True):
    """ImageNet ResNet-50 student; building the backbone before the heads fixes the random head weights of a seed."""
    from torchvision.models import ResNet50_Weights, resnet50  # deferred: importing this module skips torchvision
    weights = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=None)
    if pretrained:
        net.load_state_dict(torch.load(PRETRAINED_ROOT / 'torchvision/checkpoints/resnet50-11ad3fa6.pth',
                                       map_location='cpu', weights_only=True))
    return classifier.CropStateModel(classifier.ResNetFeatureBody(net), image_mean=weights.transforms().mean,
                               image_std=weights.transforms().std, feature_dim=net.fc.in_features,
                               freeze_batch_norm_stats=True, projection_dim=128)


@contextmanager
def deterministic_student(seed=None):
    """Deterministic algorithms and, given ``seed``, seeded RNGs in the block; restores the flags and RNG states."""
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    python_rng, numpy_rng, cpu_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous[2:]
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def loader_kwargs(seed, workers=WORKERS, device='cuda'):
    """DataLoader options; the generator seeded with ``seed`` fixes the base seed of the worker processes."""
    return dict(num_workers=workers, pin_memory=device == 'cuda', persistent_workers=bool(workers),
                generator=torch.Generator().manual_seed(seed))


def training_signature(records, manifest, seed):
    """What a stored student must match: seed, ``STEPS``, counts, and SHA-256 of the records and of the split file."""
    split_json = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    return dict(seed=seed, steps=STEPS, records=len(records), positive_records=sum(r['state_target'] for r in records),
                paired_tracks=sum(m['split'] == 'train' for m in manifest), records_sha256=_json_hash(records),
                split_sha256=hashlib.sha256(split_json.encode()).hexdigest())


def load_student(path, expected):
    """Load a stored student after checking it against ``expected``; returns (model, offset, signature)."""
    saved = torch.load(path, map_location='cpu', weights_only=False)
    signature = saved['signature']
    for key, value in expected.items():
        actual = signature.get(key)
        if actual != value:
            raise ValueError(f'Incompatible student checkpoint {path}: {key}')
    # float32 division, as train_student takes the mean of a float32 tensor: the offsets must agree to 1e-10
    prior = float(torch.tensor(expected['positive_records'], dtype=torch.float32) / expected['records'])
    offset = classifier.sampled_prior_offset(prior, .25)
    if not math.isfinite(float(saved['offset'])) or abs(float(saved['offset']) - offset) > 1e-10:
        raise ValueError(f'Incompatible student prior: {path}')
    model = build_model(pretrained=False)
    model.load_state_dict(saved['model'], strict=True)
    return model, float(saved['offset']), signature


def train_student(records, pairs, seed, *, device='cuda', workers=WORKERS):
    """Train one student for ``STEPS`` updates; returns (CPU model, logit prior offset, loss history)."""
    with deterministic_student(seed):
        targets = torch.tensor([float(r['state_target']) for r in records])
        offset = classifier.sampled_prior_offset(float(targets.mean()), .25)
        model = build_model().to(device).train()
        supervised = DataLoader(classifier.ContextCropDataset(records, size=CROP_PX, train=True,
                                                              padding_fraction=CONTEXT_FRACTION),
                                batch_sampler=classifier.BalancedStateBatchSampler(
                                    targets, batch_size=BATCH, num_batches=STEPS, seed=seed),
                                **loader_kwargs(seed, workers, device))
        pair_loader = DataLoader(pairs, batch_sampler=PairSampler(len(pairs), seed + 100000),
                                 **loader_kwargs(seed + 100000, workers, device))
        head = list(model.classifier.parameters()) + list(model.projection.parameters())
        optimizer = torch.optim.AdamW([dict(params=model.body.parameters(), lr=1e-4), dict(params=head, lr=1e-3)],
                                     weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
        iterator, pair_iterator = iter(supervised), iter(pair_loader)
        history, started, step, attempts = [], time.monotonic(), 0, 0
        while step < STEPS:
            attempts += 1
            if attempts > 2 * STEPS:
                raise RuntimeError('Too many AMP overflow updates; no completed checkpoint was saved')
            try:
                images, targets, _ = next(iterator)
            except StopIteration:
                iterator = iter(supervised)
                images, targets, _ = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            bce_total, kl_total = 0., 0.
            for begin in range(0, len(targets), MICRO):
                x = images[begin:begin + MICRO].to(device, non_blocking=True)
                y = targets[begin:begin + MICRO].to(device, non_blocking=True)
                with torch.amp.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                    loss = F.binary_cross_entropy_with_logits(model(x), y, reduction='sum') / len(targets)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite supervised loss')
                scaler.scale(loss).backward()
                bce_total += float(loss.detach())
            try:
                natural = next(pair_iterator)
            except StopIteration:
                pair_iterator = iter(pair_loader)
                natural = next(pair_iterator)
            for begin in range(0, len(natural), MICRO // 2):
                x = natural[begin:begin + MICRO // 2].to(device, non_blocking=True)
                with torch.amp.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                    z = model(x.flatten(0, 1)).view(-1, 2)
                    loss = symmetric_kl(z[:, 0], z[:, 1]) * len(x) / len(natural)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite consistency loss')
                scaler.scale(loss).backward()
                kl_total += float(loss.detach())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            nxt = step + 1
            factor = nxt / 50 if nxt <= 50 else .5 * (1 + math.cos(math.pi * min(1., (nxt - 50) / (STEPS - 50))))
            optimizer.param_groups[0]['lr'], optimizer.param_groups[1]['lr'] = 1e-4 * factor, 1e-3 * factor
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                continue  # an update skipped for AMP overflow does not count
            step += 1
            if step == 1 or step % 100 == 0 or step == STEPS:
                item = dict(step=step, bce=bce_total, symmetric_kl=kl_total, elapsed_seconds=time.monotonic() - started)
                history.append(item)
                print('ir_cotrain', seed, json.dumps(item), flush=True)
        return model.cpu(), offset, history


def predict_student(model, offset, records, *, device='cuda', workers=WORKERS):
    """Student probabilities in record order; the batch size, 32, is part of the recipe."""
    loader = DataLoader(classifier.ContextCropDataset(records, size=CROP_PX, train=False,
                                                      padding_fraction=CONTEXT_FRACTION),
                        batch_size=32, shuffle=False,
                        **loader_kwargs(SPLIT_SEED, workers, device))
    with deterministic_student(), torch.inference_mode():
        model.to(device).eval()
        logits = torch.empty(len(records), dtype=torch.float32)
        for images, _, indices in loader:
            batch = images.to(device, non_blocking=True)
            with torch.amp.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                logits[indices.long()] = model(batch).float().cpu()
        model.cpu()
    return torch.sigmoid(logits + offset).tolist()


def apply(view, records, teacher_margins, teacher_flags, tracks, *, state_dir, cotrain_dir, adapted_budget):
    """Final per-view flags: Training encodings keep ``teacher_flags``, the others are re-decided by the students.

    They flag as many views per encoding as ``adapted_budget['flags']`` (``teacher_flags`` when it is None). A stored
    student whose signature or provenance (inputs, this file, its dependencies) differs raises ValueError.
    """
    switches = settings()
    encodings, source, domain_report = acquisition_scope(view, records)
    if set(encodings) <= source:
        return teacher_flags
    cotrain_dir = Path(cotrain_dir).expanduser().resolve()
    cotrain_dir.mkdir(parents=True, exist_ok=True)
    # the teacher's tracks link the detector contours; co-training uses tracks of the corrected polygons
    teacher_track_count = len(tracks)
    selection = ir_state.load_selection(state_dir)
    tracks = common_tracks.module_tracks(track_records(records, selection))
    adapted = sorted(set(encodings) - source)
    consensus, evidence_meta = site_normal_evidence(records, selection, tracks, encodings, adapted)
    split_report = {}
    manifest = make_split(records, encodings, tracks, teacher_margins, consensus=consensus, report=split_report)
    joined = consistency_region(manifest, adapted)
    consistency_only = dict(tracks=sum(a['split'] != b['split'] for a, b in zip(manifest, joined)),
                            views=sum(len(a['instance_ids']) for a, b in zip(manifest, joined)
                                      if a['split'] != b['split']))
    manifest = joined
    _write_json(cotrain_dir / 'track_split.json', manifest)
    labelled = labelled_training(view, state_dir)
    combined = labelled + pseudo_records(records, manifest)
    pairs = PairDataset(records, manifest)
    image_paths = sorted({r['image_path'] for r in combined + records})
    provenance = dict(teacher_seeds=list(ir_state.SEEDS),
                      teacher_checkpoints={str(s): file_sha256(Path(state_dir) / f'state_{s}.pt')
                                           for s in ir_state.SEEDS},
                      teacher_margins_sha256=_json_hash(list(teacher_margins)),
                      selection=selection,
                      relative_margin=ir_state.RELATIVE_MARGIN, relative_min_modules=ir_state.RELATIVE_MIN_MODULES,
                      source_encodings=sorted(source), target_encodings_sha256=_json_hash(encodings),
                      input_images_sha256=_json_hash({p: file_sha256(p) for p in image_paths}),
                      pretrained_sha256=file_sha256(PRETRAINED_ROOT / 'torchvision/checkpoints/resnet50-11ad3fa6.pth'),
                      implementation_sha256=file_sha256(__file__), torch_version=str(torch.__version__),
                      dependency_sha256={m.__name__: file_sha256(m.__file__) for m in (
                          (classifier, yolo, geometry_polygons, common_tracks)
                          + ((site_normal,) if consensus else ()))},
                      options=switches,
                      deterministic=True, cudnn_deterministic=True, cudnn_benchmark=False,
                      supervised_batch=BATCH, microbatch=MICRO, pairs=PAIRS, workers=WORKERS,
                      symmetric_kl_weight=1, inference_batch=32)
    per_seed, checkpoints = [], []
    for seed in switches['seeds']:
        expected = training_signature(combined, manifest, seed)
        path = cotrain_dir / f'full_student_{seed}.pt'
        if path.exists():
            model, offset, signature = load_student(path, expected)
            if 'package_provenance' in signature and signature['package_provenance'] != provenance:
                raise ValueError(f'Stale package student provenance: {path} (trained with other package source '
                                 f'files, inputs or options than this run; delete the full_student_*.pt files '
                                 f'there to train the students again)')
            mode = 'load'
        else:
            model, offset, history = train_student(combined, pairs, seed)
            signature = dict(expected, package_provenance=provenance)
            partial = path.with_suffix('.pt.partial')
            torch.save(dict(model=model.state_dict(), offset=offset, signature=signature), partial)
            partial.replace(path)
            _write_json(cotrain_dir / f'training_{seed}.json',
                        dict(signature=signature, offset=offset, history=history, completed=True))
            mode = 'train'
        per_seed.append(predict_student(model, offset, records))
        checkpoints.append(dict(path=str(path.resolve()), sha256=file_sha256(path), mode=mode))
        del model
        torch.cuda.empty_cache()
    probabilities = np.asarray(per_seed).T.tolist()
    _write_json(cotrain_dir / 'student_testing.json',
                dict(seeds=switches['seeds'], instance_ids=[r['instance_id'] for r in records],
                     probabilities=probabilities, checkpoints=checkpoints))
    margins = decision_margins(records, probabilities, selection['threshold'])
    tie_keys = [r['instance_id'] for r in records]
    if adapted_budget is None:
        flags, report = rerank_per_view(teacher_flags, margins, tracks, encodings, source, external_budget=False,
                                        tie_keys=tie_keys)
        report['budget_source'] = dict(source='same')
    else:
        budget_flags = [t if e in source else b for t, b, e in zip(teacher_flags, adapted_budget['flags'], encodings)]
        flags, report = rerank_per_view(budget_flags, margins, tracks, encodings, source, external_budget=True,
                                        tie_keys=tie_keys)
        for encoding, item in report['domains'].items():
            if item['adapted']:
                item['teacher_budget_scalar_in_use'] = int(
                    sum(f for f, e in zip(teacher_flags, encodings) if e == encoding))
        report['budget_source'] = {k: v for k, v in adapted_budget.items() if k != 'flags'}
    inference = dict(implementation_sha256=file_sha256(__file__),
                     rules=rules_in_force(
                         budget_source='same' if adapted_budget is None else adapted_budget.get('source')))
    report.update(acquisition=domain_report, source_encodings=sorted(source), checkpoints=checkpoints,
                  teacher_tracks=teacher_track_count, cotrain_tracks=len(tracks),
                  training_records=len(labelled), supervised_records=len(combined), paired_tracks=len(pairs),
                  options=switches, consensus=split_report.get('consensus'), site_normal=evidence_meta,
                  consistency_only=consistency_only,
                  split_sha256=training_signature(combined, manifest, switches['seeds'][0])['split_sha256'],
                  provenance=provenance, inference=inference,
                  flags=[r['instance_id'] for r, flag, encoding in zip(records, flags, encodings)
                         if flag and encoding not in source])
    _write_json(cotrain_dir / 'report.json', report)
    return flags
