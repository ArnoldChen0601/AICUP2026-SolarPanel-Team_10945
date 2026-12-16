"""Root-cause sentences of predicted cracks and hotspots by minimum Bayes risk, and the final sentence policy.

Per bucket (modality, partner flag), a defect gets the candidate (token centroid or Training reason) of highest mean
BERTScore F1 against the bucket's Training reasons (in IR: of the K anomalies nearest in hot-region descriptor).
"""
from __future__ import annotations

import gc
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from solarpanel.common.classifier import cached_image
from solarpanel.common.data import (ANOMALY, PARTNER, image_path, inner_assignment, luma, rasterize_polygon,
                                    write_text_atomic)
from solarpanel.common.paths import make_bert_scorer


GENERIC_STARTS = {
    'EO': {
        'partner_IR_anomaly=false': '模組面板局部破裂，表面損傷。',
        'partner_IR_anomaly=true': '模組板破裂，導電路徑受損。',
    },
    'IR': {
        'partner_EO_anomaly=false': '模組內部隱裂或電性異常，使局部電阻上升並產生異常發熱。',
        'partner_EO_anomaly=true': '模組板破裂造成導電路徑受損與電阻上升，產生異常發熱。',
    },
}
IR_NEIGHBOUR_GRID = (None, 50, 20, 10, 5)  # IR neighbour counts tried (None: all); the earlier, larger count wins ties
MAX_LENGTH = {'EO': 52, 'IR': 88}  # maximum tokens of an edited sequence in the token-centroid search

# Fixed two-cause sentence of every EO crack, keyed by whether its IR frame holds a hotspot.
EO_STRINGS = {
    True: '該模組面板破損，裂損深及導電層。模組面板局部破裂，損傷位於表面。',
    False: '模組面板有局部實體損傷，表面已破損。模組板表面明顯開裂，疑似受外力衝擊而破損。',
}


IR_PARTNER_FALSE_STRING = ('可能為旁路二極體故障或電池串內部斷路，使該區工作異常。'
                           '可能係模組內部裂損或接觸不良，造成電阻增加並引發異常發熱。')


class PairScorer:
    """BERTScore F1 of each ``(candidate, reference)`` pair from ``backend``, cached per pair."""

    def __init__(self, backend):
        self.backend, self.cache = backend, {}

    def __call__(self, candidates, references):
        pairs = list(zip(candidates, references))
        missing = list(dict.fromkeys(p for p in pairs if p not in self.cache))
        if missing:
            values = self.backend.score([p[0] for p in missing], [p[1] for p in missing], batch_size=128,
                                        verbose=False)[2].detach().cpu().tolist()
            self.cache.update(zip(missing, map(float, values)))
        return [self.cache[p] for p in pairs]


class CachedBertscore:
    """BERTScore F1 (no idf, no rescaling) against references embedded once; moves ``backend``'s model to CUDA."""

    def __init__(self, backend: Any, references: Sequence[str]) -> None:
        from bert_score.utils import get_bert_embedding  # deferred: importing bert_score loads transformers

        self.backend = backend
        self.model = backend._model.cuda()
        self.tokenizer = backend._tokenizer
        self.idf = defaultdict(lambda: 1.0)
        self.idf[self.tokenizer.cls_token_id] = 0.0
        self.idf[self.tokenizer.sep_token_id] = 0.0
        embedding, mask, weights = get_bert_embedding(
            list(references),
            self.model,
            self.tokenizer,
            self.idf,
            batch_size=128,
            device='cuda',
            all_layers=False,
        )
        self.reference_embedding = F.normalize(
            embedding.float().cuda(), dim=-1
        )
        self.reference_mask = mask.bool().cuda()
        self.reference_weights = weights.float().cuda() * self.reference_mask

    def score(self, candidates: Sequence[str]) -> list[float]:
        """Mean F1 of each candidate over all references."""
        from bert_score.utils import get_bert_embedding

        embedding, mask, weights = get_bert_embedding(
            list(candidates),
            self.model,
            self.tokenizer,
            self.idf,
            batch_size=256,
            device='cuda',
            all_layers=False,
        )
        embedding = F.normalize(embedding.float().cuda(), dim=-1)
        mask = mask.bool().cuda()
        weights = weights.float().cuda() * mask
        output: list[float] = []
        for start in range(0, len(candidates), 32):
            candidate = embedding[start : start + 32]
            candidate_mask = mask[start : start + 32]
            candidate_weights = weights[start : start + 32]
            # similarity[b, r, l, t]: token l of candidate b against token t of reference r; padding is masked to -1e4
            similarity = torch.einsum(
                'bld,rtd->brlt', candidate, self.reference_embedding
            )
            similarity = similarity.masked_fill(
                ~self.reference_mask[None, :, None, :], -1e4
            )
            similarity = similarity.masked_fill(
                ~candidate_mask[:, None, :, None], -1e4
            )
            precision_tokens = similarity.max(dim=3).values.masked_fill(
                ~candidate_mask[:, None, :], 0.0
            )
            precision = (
                precision_tokens * candidate_weights[:, None, :]
            ).sum(dim=2) / candidate_weights.sum(dim=1)[:, None].clamp_min(1e-8)
            recall_tokens = similarity.max(dim=2).values.masked_fill(
                ~self.reference_mask[None, :, :], 0.0
            )
            recall = (
                recall_tokens * self.reference_weights[None, :, :]
            ).sum(dim=2) / self.reference_weights.sum(dim=1)[None, :].clamp_min(1e-8)
            f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
            output.extend(f1.mean(dim=1).tolist())
        return output


def optimize_token_centroid(
    backend: Any,
    references: Sequence[str],
    generic_start: str,
    *,
    iterations: int = 8,
    beam_width: int = 8,
    replacement_tokens: int = 45,
    insertion_tokens: int = 20,
    maximum_length: int = 52,
) -> str:
    """Sentence with the highest mean BERTScore F1 against ``references`` found by a token-level beam search."""
    engine = CachedBertscore(backend, references)
    tokenizer = engine.tokenizer
    frequency = Counter(
        token
        for text in references
        for token in tokenizer.encode(text, add_special_tokens=False)
    )
    blocked = {
        tokenizer.unk_token_id,
        tokenizer.pad_token_id,
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
    }
    allowed = [
        token
        for token, _ in frequency.most_common()
        if token not in blocked and tokenizer.decode([token]).strip()
    ][:replacement_tokens]
    original = sorted(set(references))
    original_scores = engine.score(original)
    ranked_originals = sorted(
        zip(original_scores, original), key=lambda row: (-row[0], len(row[1]), row[1])
    )
    initial_texts = [generic_start] + [text for _, text in ranked_originals[:3]]
    initial_ids = [
        tuple(tokenizer.encode(text, add_special_tokens=False))
        for text in initial_texts
    ]
    initial_values = engine.score(initial_texts)
    best_index = max(range(len(initial_values)), key=initial_values.__getitem__)
    best = (initial_values[best_index], initial_ids[best_index], 0)
    beam = list(dict.fromkeys(initial_ids))
    seen = set(beam)
    for iteration in range(1, iterations + 1):
        pool: list[tuple[int, ...]] = []
        for ids in beam:
            length = len(ids)
            for position in range(length):
                pool.append(ids[:position] + ids[position + 1 :])
                for token in allowed:
                    if token != ids[position]:
                        pool.append(ids[:position] + (token,) + ids[position + 1 :])
            for position in range(length + 1):
                for token in allowed[:insertion_tokens]:
                    pool.append(ids[:position] + (token,) + ids[position:])
        pool = [
            ids
            for ids in dict.fromkeys(pool)
            if ids not in seen and 8 <= len(ids) <= maximum_length
        ]
        seen.update(pool)
        texts = [
            tokenizer.decode(ids, skip_special_tokens=True).replace(' ', '')
            for ids in pool
        ]
        values = engine.score(texts)
        order = sorted(
            range(len(values)),
            key=lambda index: (-values[index], len(texts[index]), texts[index]),
        )[:beam_width]
        beam = [pool[index] for index in order]
        candidate = (values[order[0]], beam[0], iteration)
        if candidate[0] > best[0]:
            best = candidate
    text = tokenizer.decode(best[1], skip_special_tokens=True).replace(' ', '')
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return text


def bucket_name(modality: str, partner_flag: bool) -> str:
    return f'partner_{PARTNER[modality]}_anomaly={str(bool(partner_flag)).lower()}'


def ir_descriptor(image_path: str, polygon, normal_polygons) -> list[float]:
    """``[hot fraction, elongation, p99 excess, mean excess]`` of a module in an IR frame, from its luma."""
    image = luma(cached_image(image_path)).astype(np.float64)
    h, w = image.shape
    module = rasterize_polygon(polygon, w, h).astype(bool)
    if module.sum() == 0:
        return [0.0, 0.0, 0.0, 0.0]
    normal = np.zeros_like(module)
    for p in normal_polygons:
        normal |= rasterize_polygon(p, w, h).astype(bool)
    normal &= ~module
    reference_pixels = image[normal] if normal.sum() > 50 else image[module]
    reference = float(np.median(reference_pixels))
    spread = float(np.median(np.abs(reference_pixels - reference))) + 1.0
    excess = image[module] - reference
    hot = (image - reference > max(3 * spread, 8.0)) & module
    ys, xs = np.nonzero(hot)
    elongation = 0.0
    if len(xs) > 5:
        values = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]))))
        elongation = float(np.sqrt(values[1] / max(values[0], 1e-3)))
    return [float(hot.sum() / module.sum()), elongation, float(np.percentile(excess, 99)), float(excess.mean())]


class MbrReasoner:
    """Minimum-Bayes-risk sentence per bucket ``(modality, bucket_name)``; a candidate is not scored against itself."""

    def __init__(self, backend, scorer, neighbours: dict[str, int | None]):
        self.backend, self.scorer, self.neighbours = backend, scorer, neighbours
        self.buckets: dict[tuple[str, str], dict] = {}

    def fit(self, records: list[dict], centroid_cache: dict):
        """Build the buckets from Training anomaly records; new token centroids are added to ``centroid_cache``."""
        cache = centroid_cache
        for modality in ('EO', 'IR'):
            for flag in (False, True):
                group = [r for r in records if r['modality'] == modality and bool(r['partner_flag']) == flag]
                if not group:
                    continue
                refs = [r['reason'] for r in group]
                name = bucket_name(modality, flag)
                # the cache key omits the search settings: a changed search takes effect only with a new cache file
                key = json.dumps([modality, name, sorted(refs)], ensure_ascii=False)
                if key not in cache:
                    initial = optimize_token_centroid(self.backend, refs, GENERIC_STARTS[modality][name],
                                                      maximum_length=MAX_LENGTH[modality])
                    cache[key] = optimize_token_centroid(self.backend, refs, initial,
                                                         maximum_length=MAX_LENGTH[modality])
                candidates = [cache[key]] + sorted(set(refs) - {cache[key]})
                utility = np.array(
                    self.scorer([c for c in candidates for _ in refs], [r for _ in candidates for r in refs]),
                    dtype=float).reshape(len(candidates), len(refs))
                same = np.array([[c == r for r in refs] for c in candidates], dtype=bool)
                descriptors = np.array([r.get('descriptor') or [] for r in group], dtype=float)
                scale = (descriptors.mean(0), descriptors.std(0) + 1e-6) if descriptors.size else None
                self.buckets[(modality, name)] = {'candidates': candidates, 'utility': utility, 'same': same,
                                                  'descriptors': descriptors, 'scale': scale}
        return self

    def predict(self, query: list[dict]) -> list[str]:
        """Sentence per query (``modality``, ``partner_flag``, ``descriptor``)."""
        out = []
        for q in query:
            modality = q['modality']
            name = bucket_name(modality, q['partner_flag'])
            bucket = (self.buckets.get((modality, name))
                      or self.buckets[(modality, bucket_name(modality, not q['partner_flag']))])
            utility = bucket['utility']
            k = self.neighbours.get(modality)
            if k and bucket['scale'] is not None and q.get('descriptor') and k < utility.shape[1]:
                mean, std = bucket['scale']
                distance = np.linalg.norm(
                    (bucket['descriptors'] - mean) / std - (np.asarray(q['descriptor']) - mean) / std, axis=1)
                columns = np.argsort(distance, kind='stable')[:k]
            else:
                columns = np.arange(utility.shape[1])
            sub = utility[:, columns]
            keep = ~bucket['same'][:, columns]
            expected = np.where(keep.sum(1) > 0, (sub * keep).sum(1) / np.maximum(keep.sum(1), 1), -np.inf)
            out.append(bucket['candidates'][int(np.argmax(expected))])
        return out


def training_anomalies(view: Path) -> list[dict[str, Any]]:
    """One record per Training ``crack`` and ``hotspot``."""
    inner = inner_assignment(view)
    out = []
    for scene in sorted(inner):
        shapes = {m: json.loads((Path(view) / 'train' / m / 'label' / f'train_{scene}.json')
                                .read_text(encoding='utf-8'))['shapes']
                  for m in ('EO', 'IR')}
        has = {m: any(s['label'] == ANOMALY[m] for s in shapes[m]) for m in ('EO', 'IR')}
        for m in ('EO', 'IR'):
            normals = [s['points'] for s in shapes[m] if s['label'] == 'solar_panel']
            for s in shapes[m]:
                if s['label'] != ANOMALY[m]:
                    continue
                descriptor = (ir_descriptor(image_path(Path(view) / 'train/IR/image', scene), s['points'], normals)
                              if m == 'IR' else None)
                out.append(dict(scene=scene, inner=inner[scene], modality=m, reason=s['reason'],
                                partner_flag=has[PARTNER[m]], descriptor=descriptor))
    return out


def select_neighbours(records, backend, scorer, cache) -> tuple[int | None, dict[str, float]]:
    """IR neighbour count of best mean F1 on held-out inner-fold IR anomalies, and the mean F1 per ``str(count)``."""
    totals = {k: [] for k in IR_NEIGHBOUR_GRID}
    for fold in range(3):
        fit = [r for r in records if r['inner'] != fold]
        query = [r for r in records if r['inner'] == fold and r['modality'] == 'IR']
        for k in IR_NEIGHBOUR_GRID:
            model = MbrReasoner(backend, scorer, {'EO': None, 'IR': k}).fit(fit, cache)
            totals[k] += scorer(model.predict([dict(r, reason=None) for r in query]), [r['reason'] for r in query])
    table = {str(k): float(np.mean(v)) for k, v in totals.items()}
    # Means that agree after rounding to 12 decimals tie.
    return max(IR_NEIGHBOUR_GRID, key=lambda k: round(table[str(k)], 12)), table


def add_reasons(view: Path, work: Path, predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Set ``reason`` of each predicted ``crack`` and ``hotspot`` in place; writes ``<work>/text_centroids.json``."""
    backend = make_bert_scorer(batch_size=128, device='cuda')
    scorer = PairScorer(backend)
    cache_path = Path(work) / 'text_centroids.json'
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    records = training_anomalies(view)
    k_ir, table = select_neighbours(records, backend, scorer, cache)
    model = MbrReasoner(backend, scorer, {'EO': None, 'IR': k_ir}).fit(records, cache)
    write_text_atomic(cache_path, json.dumps(cache, ensure_ascii=False))
    by_scene: dict[tuple[str, str], list] = {}
    for r in predictions:
        by_scene.setdefault((str(r['image_id']).zfill(4), r['modality']), []).append(r)
    query, index = [], []
    for i, r in enumerate(predictions):
        m = r['modality']
        if r['label'] != ANOMALY[m]:
            continue
        scene = str(r['image_id']).zfill(4)
        flag = any(p['label'] == ANOMALY[PARTNER[m]] for p in by_scene.get((scene, PARTNER[m]), []))
        descriptor = None
        if m == 'IR':
            normals = [p['points'] for p in by_scene[(scene, 'IR')] if p['label'] == 'solar_panel']
            descriptor = ir_descriptor(image_path(Path(view) / 'test' / 'IR/image', scene), r['points'], normals)
        query.append(dict(modality=m, partner_flag=flag, descriptor=descriptor))
        index.append(i)
    for i, reason in zip(index, model.predict(query)):
        predictions[i]['reason'] = reason
    return {'ir_neighbours': k_ir, 'inner_ir_text': table}


def fit_reasoner(view: Path, work: Path, ir_neighbours: int | None) -> MbrReasoner:
    """The reasoner of ``add_reasons`` refitted with ``ir_neighbours`` (``None``: all); writes new cache entries."""
    backend = make_bert_scorer(batch_size=128, device='cuda')
    scorer = PairScorer(backend)
    cache_path = Path(work) / 'text_centroids.json'
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    size = len(cache)
    records = training_anomalies(view)
    model = MbrReasoner(backend, scorer, {'EO': None, 'IR': ir_neighbours}).fit(records, cache)
    if len(cache) != size:
        write_text_atomic(cache_path, json.dumps(cache, ensure_ascii=False))
    return model


def _image_key(modality: str, name: str) -> str:
    return f'test/{modality}/image/{name}'


def hotspot_sentences(view: Path, built: dict[str, list[dict[str, Any]]], chosen: list[tuple[str, int]],
                      reasoner) -> dict[tuple[str, int], str]:
    """``{(key, index): sentence}`` of the chosen IR objects, as if every chosen object were a ``hotspot``."""
    labels = {k: [o['label'] for o in objs] for k, objs in built.items()}
    for k, i in chosen:
        labels[k][i] = 'hotspot'
    queries = []
    for k, i in chosen:
        name = Path(k).name
        partner = any(o['label'] == 'crack' for o in built.get(_image_key('EO', name), []))
        normals = [o['points'] for o, label in zip(built[k], labels[k]) if label == 'solar_panel']
        queries.append(dict(modality='IR', partner_flag=partner,
                            descriptor=ir_descriptor(str(Path(view) / k), built[k][i]['points'], normals)))
    return dict(zip(chosen, reasoner.predict(queries))) if queries else {}


def modality_of(key: str) -> str:
    return 'EO' if '/EO/' in key else 'IR'


def partner_key(key: str) -> str:
    modality = modality_of(key)
    other = 'IR' if modality == 'EO' else 'EO'
    return key.replace(f'/{modality}/', f'/{other}/', 1)


def partner_flag(built: dict[str, list[dict[str, Any]]], key: str) -> bool:
    other = PARTNER[modality_of(key)]
    return any(o['label'] == ANOMALY[other] for o in built.get(partner_key(key), []))


def defects(built: dict[str, list[dict[str, Any]]]):
    for key, objects in built.items():
        modality = modality_of(key)
        indices = [i for i, o in enumerate(objects) if o['label'] == ANOMALY[modality]]
        if indices:
            flag = partner_flag(built, key)
            for i in indices:
                yield key, i, modality, flag


def _candidates(reasoner, modality: str, flag: bool) -> set[str]:
    """Candidates of the bucket ``MbrReasoner.predict`` uses for ``(modality, flag)``."""
    bucket = (reasoner.buckets.get((modality, bucket_name(modality, flag)))
              or reasoner.buckets[(modality, bucket_name(modality, not flag))])
    return set(bucket['candidates'])


def refresh(view, built: dict[str, list[dict[str, Any]]],
            reasoner) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Re-choose every defect sentence that is missing or not a candidate of its bucket under the final labels."""
    view = Path(view)
    todo = list(defects(built))
    if not todo:  # the factory, which loads BERT, is not called
        return dict(built), dict(defects=0, buckets={}, stale=0, changed=0, changed_by_bucket={}, details=[])
    if callable(reasoner):
        reasoner = reasoner()
    found: list[tuple[str, int, str, bool]] = []
    counts: Counter = Counter()
    cache: dict[tuple[str, bool], set[str]] = {}
    for key, i, modality, flag in todo:
        counts[f'{modality}_partner_{str(flag).lower()}'] += 1
        if (modality, flag) not in cache:
            cache[(modality, flag)] = _candidates(reasoner, modality, flag)
        reason = built[key][i].get('reason')
        if not isinstance(reason, str) or reason not in cache[(modality, flag)]:
            found.append((key, i, modality, flag))
    queries = []
    for key, i, modality, flag in found:
        descriptor = None
        if modality == 'IR':
            normals = [o['points'] for o in built[key] if o['label'] == 'solar_panel']
            descriptor = ir_descriptor(str(view / key), built[key][i]['points'], normals)
        queries.append(dict(modality=modality, partner_flag=flag, descriptor=descriptor))
    sentences = reasoner.predict(queries) if queries else []
    out = dict(built)
    changed: Counter = Counter()
    details = []
    for (key, i, modality, flag), sentence in zip(found, sentences):
        if out[key] is built[key]:
            out[key] = list(built[key])
        details.append(dict(key=key, index=i, bucket=f'{modality}_partner_{str(flag).lower()}',
                            before=built[key][i].get('reason'), after=sentence))
        if built[key][i].get('reason') != sentence:
            out[key][i] = dict(built[key][i], reason=sentence)
            changed[f'{modality}_partner_{str(flag).lower()}'] += 1
    report = dict(defects=sum(v for k, v in counts.items()), buckets=dict(sorted(counts.items())),
                  stale=len(found), changed=sum(changed.values()),
                  changed_by_bucket=dict(sorted(changed.items())), details=details)
    return out, report


def eo_two_cause(built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    out = dict(built)
    assigned: Counter = Counter()
    changed = 0
    for key, i, modality, flag in defects(built):
        if modality != 'EO':
            continue
        assigned[f'EO_partner_{str(flag).lower()}'] += 1
        if out[key] is built[key]:
            out[key] = list(built[key])
        if built[key][i].get('reason') != EO_STRINGS[flag]:
            out[key][i] = dict(built[key][i], reason=EO_STRINGS[flag])
            changed += 1
    return out, dict(assigned=dict(sorted(assigned.items())), changed=changed)


def ir_partner_false(
        built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    out = dict(built)
    assigned: Counter = Counter()
    changed = 0
    for key, i, modality, flag in defects(built):
        if modality != 'IR':
            continue
        assigned[f'IR_partner_{str(flag).lower()}'] += 1
        if flag:
            continue
        if out[key] is built[key]:
            out[key] = list(built[key])
        if built[key][i].get('reason') != IR_PARTNER_FALSE_STRING:
            out[key][i] = dict(built[key][i], reason=IR_PARTNER_FALSE_STRING)
            changed += 1
    return out, dict(assigned=dict(sorted(assigned.items())), changed=changed)


def apply_policy(view, built: dict[str, list[dict[str, Any]]],
                 reasoner: Callable | Any) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """The final sentence policy; returns ``(submission, report)`` and does not mutate ``built``."""
    out, refresh_report = refresh(view, built, reasoner)
    out, eo_report = eo_two_cause(out)
    out, ir_report = ir_partner_false(out)
    report = dict(refresh=refresh_report, eo_two_cause=eo_report, ir_partner_false=ir_report)
    report['reasons_changed'] = sum(1 for key, objects in out.items()
                                    for a, b in zip(built[key], objects) if a.get('reason') != b.get('reason'))
    return out, report
