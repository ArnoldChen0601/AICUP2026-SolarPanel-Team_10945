"""Tests of solarpanel.ir.cotrain: consensus pseudo-labels, track split, decision rules and a tiny CPU ``apply``."""
import json
import statistics
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from solarpanel.common import classifier, tracks as common_tracks
from solarpanel.ir import cotrain
from solarpanel.ir import state as ir_state

ROOT = Path(__file__).resolve().parents[2]


def tiny_model(**kwargs):
    return classifier.CropStateModel(torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4)),
                                image_mean=[0., 0., 0.], image_std=[1., 1., 1.], feature_dim=4,
                                freeze_batch_norm_stats=True, projection_dim=2)


def image_records(directory, count):
    records = []
    for i in range(count):
        pixels = np.tile(np.arange(32, dtype=np.uint8)[None, :, None], (32, 1, 3)) + (i % 20) * 10
        path = Path(directory) / f'view{i}.png'
        Image.fromarray(pixels).save(path)
        records.append(dict(image_id=str(i), instance_id=f'view{i}', image_path=str(path),
                            points=[[2, 2], [29, 2], [29, 29], [2, 29]], state_target=i % 2))
    return records


def contrast_records(directory, records):
    out = []
    for i, record in enumerate(records):
        frame = np.full((32, 32, 3), 100, np.uint8)
        frame[10:12, 8:24] = 140 + 20 * (i % 6)
        path = Path(directory) / f'hot{i}.png'
        Image.fromarray(frame).save(path)
        out.append(dict(record, image_path=str(path)))
    return out


def synthetic_split(tracks_per_encoding=10):
    n = tracks_per_encoding
    records = [dict(instance_id=f'v{i:03}', image_id=f'img{i:03}', points=[[i, 0], [i + 6, 0], [i + 6, 11], [i, 11]])
               for i in range(4 * n)]
    tracks = [[2 * k, 2 * k + 1] for k in range(2 * n)]
    encodings = ['FC'] * (2 * n) + ['gray'] * (2 * n)
    rng = np.random.default_rng(11)
    level = rng.normal(-3.0, 3.5, 2 * n)
    # levels 2.5-8 with view noise of SD 0.3: both views >= 0 and the median >= 1, so the rule labels these positive
    level[:n:3] = rng.uniform(2.5, 8.0, len(level[:n:3]))
    level[n::4] = rng.uniform(2.5, 8.0, len(level[n::4]))
    margins = np.repeat(level, 2) + rng.normal(0, 0.3, 4 * n)
    evidence = np.full(4 * n, np.nan)
    evidence[:2 * n] = np.repeat(rng.normal(0.1, 0.03, n), 2) + rng.normal(0, 0.005, 2 * n)
    return records, tracks, encodings, margins, evidence


def reference_selection(margins, evidence, tracks, positives, negatives):
    m = np.array([np.median(margins[t]) for t in tracks])
    e = np.array([np.median(evidence[t]) for t in tracks])
    s = (m - m.mean()) / m.std() + (e - e.mean()) / e.std()
    order = np.argsort(s, kind='stable')
    return set(order[len(order) - positives:].tolist()), set(order[:negatives].tolist())


class ConsensusTests(unittest.TestCase):
    def test_selection_matches_an_independent_reference_and_ignores_track_order(self):
        records, tracks, _, margins, evidence = synthetic_split()
        fc = tracks[:10]
        positive, negative, audit = cotrain.consensus_selection(records, fc, margins, np.nan_to_num(evidence), 2, 5)
        self.assertEqual((positive, negative), reference_selection(margins, np.nan_to_num(evidence), fc, 2, 5))
        self.assertEqual((audit['positive_tracks'], audit['negative_tracks'], audit['abstaining_tracks']), (2, 5, 3))
        order = list(reversed(range(len(fc))))
        p2, n2, _ = cotrain.consensus_selection(records, [fc[j] for j in order], margins, np.nan_to_num(evidence), 2, 5)
        self.assertEqual({order[j] for j in p2}, positive)
        self.assertEqual({order[j] for j in n2}, negative)
        none, only, _ = cotrain.consensus_selection(records, fc, margins, np.nan_to_num(evidence), 0, 4)
        self.assertEqual(none, set())
        self.assertEqual(len(only), 4)

    def test_consensus_needs_both_evidences_to_agree_on_the_top(self):
        # track 0 leads on the teacher margin only, track 1 on the evidence only, track 2 is high on both
        records = [dict(instance_id=f'v{i}', image_id=f'i{i}', points=[[i, 0], [i + 5, 0], [i + 5, 9], [i, 9]])
                   for i in range(16)]
        tracks = [[2 * k, 2 * k + 1] for k in range(8)]
        margins = np.repeat([9., 1., 6., 0., 0., 0., 0., 0.], 2) - np.repeat(np.arange(8), 2) * 0.01
        evidence = np.repeat([0., 9., 6., 0., 0., 0., 0., 0.], 2) + np.repeat(np.arange(8), 2) * 0.01
        positive, negative, _ = cotrain.consensus_selection(records, tracks, margins, evidence, 1, 1)
        self.assertEqual(positive, {2})
        self.assertEqual(len(negative), 1)

    def test_make_split_consensus_keeps_the_rule_counts_and_changes_nothing_else(self):
        records, tracks, encodings, margins, evidence = synthetic_split()
        default = cotrain.make_split(records, encodings, tracks, margins, {}, {})
        report = {}
        chosen = cotrain.make_split(records, encodings, tracks, margins, {'FC': evidence}, report)
        self.assertEqual(default, cotrain.make_split(records, encodings, tracks, margins, {}, {}))
        for before, after in zip(default, chosen):
            self.assertEqual({k: v for k, v in before.items() if k != 'pseudo_label'},
                             {k: v for k, v in after.items() if k != 'pseudo_label'})
            if before['site'] == 'gray' or before['split'] == 'held_out':
                self.assertEqual(before['pseudo_label'], after['pseudo_label'])
        fc_train = lambda manifest: [t for t in manifest if t['site'] == 'FC' and t['split'] == 'train']
        for label in (0, 1, None):
            self.assertEqual(sum(t['pseudo_label'] == label for t in fc_train(default)),
                             sum(t['pseudo_label'] == label for t in fc_train(chosen)))
        self.assertGreater(sum(t['pseudo_label'] == 1 for t in fc_train(chosen)), 0)
        self.assertTrue(any(a['pseudo_label'] != b['pseudo_label']
                            for a, b in zip(fc_train(default), fc_train(chosen))))
        audit = report['consensus']['FC']
        self.assertEqual(audit['eligible_tracks'], len(fc_train(chosen)))
        self.assertEqual(audit['positive_tracks'], sum(t['pseudo_label'] == 1 for t in fc_train(chosen)))
        self.assertEqual(audit['rule_positive_tracks'], sum(t['pseudo_label'] == 1 for t in fc_train(default)))
        index = {r['instance_id']: i for i, r in enumerate(records)}
        eligible = [[index[i] for i in t['instance_ids']] for t in fc_train(chosen)]
        positive, negative = reference_selection(margins, evidence, eligible, audit['positive_tracks'],
                                                 audit['negative_tracks'])
        self.assertEqual({j for j, t in enumerate(fc_train(chosen)) if t['pseudo_label'] == 1}, positive)
        self.assertEqual({j for j, t in enumerate(fc_train(chosen)) if t['pseudo_label'] == 0}, negative)
        self.assertEqual(chosen, cotrain.make_split(records, encodings, list(reversed(tracks)), margins,
                                                    {'FC': evidence}, {}))

    def test_consensus_fails_closed(self):
        records, tracks, _, margins, evidence = synthetic_split()
        fc = tracks[:10]
        good = np.nan_to_num(evidence)
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            # the gray tracks, whose evidence is NaN
            cotrain.consensus_selection(records, tracks[10:], margins, evidence, 2, 5)
        broken = good.copy()
        broken[3] = np.nan
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            cotrain.consensus_selection(records, fc, margins, broken, 2, 5)
        with self.assertRaisesRegex(ValueError, 'Constant'):
            cotrain.consensus_selection(records, fc, margins, np.zeros_like(good), 2, 5)
        with self.assertRaisesRegex(ValueError, 'quotas'):
            cotrain.consensus_selection(records, fc, margins, good, 6, 6)
        # tracks [0, 1] and [2, 3] share polygon, margins and evidence: they tie on the whole sort key
        shape = [[0, 0], [5, 0], [5, 9], [0, 9]]
        twins = [dict(instance_id=f'v{i}', image_id=f'i{i}',
                      points=shape if i < 4 else [[i, 0], [i + 5, 0], [i + 5, 9], [i, 9]])
                 for i in range(8)]
        tied_tracks = [[0, 1], [2, 3], [4, 5], [6, 7]]
        values = np.array([5., 5., 5., 5., 1., 1., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'tie'):
            cotrain.consensus_selection(twins, tied_tracks, values, values, 1, 1)
        positive, negative, _ = cotrain.consensus_selection(twins, tied_tracks, values, values, 2, 1)
        # two positives take both twins: the tie is not at a quota boundary
        self.assertEqual((positive, negative), ({0, 1}, {3}))

    def test_consensus_never_looks_at_instance_ids(self):
        records, tracks, _, margins, evidence = synthetic_split()
        fc = tracks[:10]
        good = np.nan_to_num(evidence)
        renamed = [dict(r, instance_id=f'zz{len(records) - i}', image_id=f'q{i}') for i, r in enumerate(records)]
        self.assertEqual(cotrain.consensus_selection(records, fc, margins, good, 2, 5)[:2],
                         cotrain.consensus_selection(renamed, fc, margins, good, 2, 5)[:2])


class ConsistencyRegionTests(unittest.TestCase):
    def test_held_out_tracks_of_adapted_encodings_join_the_kl_only(self):
        records, tracks, encodings, margins, _ = synthetic_split()
        manifest = cotrain.make_split(records, encodings, tracks, margins, {}, {})
        joined = cotrain.consistency_region(manifest, ['FC'])
        for before, after in zip(manifest, joined):
            self.assertEqual({k: v for k, v in before.items() if k != 'split'},
                             {k: v for k, v in after.items() if k != 'split'})
            if before['site'] == 'FC':
                self.assertEqual(after['split'], 'train')
            else:
                self.assertEqual(after['split'], before['split'])
        held = {i for m in manifest if m['site'] == 'FC' and m['split'] == 'held_out' for i in m['instance_ids']}
        self.assertTrue(held)
        self.assertTrue(held.isdisjoint(r['instance_id'] for r in cotrain.pseudo_records(records, joined)))
        self.assertEqual(cotrain.pseudo_records(records, joined), cotrain.pseudo_records(records, manifest))
        pairs = cotrain.PairDataset(records, joined)
        self.assertTrue(held <= {r['instance_id'] for r in pairs.dataset.records})
        gray_held = {i for m in joined if m['site'] == 'gray' and m['split'] == 'held_out' for i in m['instance_ids']}
        self.assertTrue(gray_held and gray_held.isdisjoint(r['instance_id'] for r in pairs.dataset.records))
        self.assertEqual(len(cotrain.PairDataset(records, manifest))
                         + sum(m['site'] == 'FC' and m['split'] == 'held_out' for m in manifest), len(pairs))
        bad = [dict(m) for m in manifest]
        next(m for m in bad if m['split'] == 'held_out')['pseudo_label'] = 1
        with self.assertRaises(ValueError):
            cotrain.consistency_region(bad, ['FC', 'gray'])


class MechanismTests(unittest.TestCase):
    def test_pseudo_boundaries(self):
        self.assertEqual(cotrain.pseudo_label([1, 1, -4]), 1)
        self.assertEqual(cotrain.pseudo_label([-1, -2]), 0)
        self.assertIsNone(cotrain.pseudo_label([2, 2, -1, -1]))
        self.assertIsNone(cotrain.pseudo_label([-1, -.9]))

    def test_track_split_holds_out_both_losses_and_is_order_stable(self):
        records = [dict(instance_id=f'v{i:02}', image_id=str(i)) for i in range(20)]
        tracks = [list(range(i, i + 2)) for i in range(0, 20, 2)]
        encodings = ['FC'] * 10 + ['gray'] * 10
        manifest = cotrain.make_split(records, encodings, tracks, [2.] * 20, {}, {})
        self.assertEqual(manifest, cotrain.make_split(records, encodings, list(reversed(tracks)), [2.] * 20, {}, {}))
        self.assertEqual(sum(m['split'] == 'train' for m in manifest), 6)  # int(0.7 x 5) = 3 per encoding
        held = {i for m in manifest if m['split'] == 'held_out' for i in m['instance_ids']}
        self.assertTrue(held.isdisjoint(r['instance_id'] for r in cotrain.pseudo_records(records, manifest)))
        pairs = cotrain.PairDataset(records, manifest)
        self.assertTrue(held.isdisjoint(r['instance_id'] for r in pairs.dataset.records))
        # crops replaced by their index, so a pair shows which two views it drew
        pairs.dataset = [(torch.tensor(float(i)), None) for i in range(len(pairs.dataset))]
        for index in range(len(pairs)):
            for _ in range(10):
                a, b = pairs[index]
                self.assertNotEqual(a, b)
        with self.assertRaises(ValueError):
            cotrain.make_split(records, encodings, [[0, 10]], [2.] * 20, {}, {})

    def test_encoding_scope_depends_on_source_not_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            view = Path(directory)
            source = view / 'train/IR/image'
            source.mkdir(parents=True)
            gray = np.full((4, 4, 3), 100, np.uint8)
            palette = gray.copy(); palette[:, :, 1] = 20
            Image.fromarray(gray).save(source / 'source.jpg')
            target = view / 'target.png'; Image.fromarray(palette).save(target)
            records = [dict(image_path=str(target))]
            encoding, seen, _ = cotrain.acquisition_scope(view, records)
            self.assertEqual(encoding, ['FC']); self.assertEqual(seen, {'gray'})
            Image.fromarray(palette).save(source / 'other.jpg')
            _, seen, _ = cotrain.acquisition_scope(view, records)
            self.assertEqual(seen, {'gray', 'FC'})

    def test_teacher_budget_not_student_natural_count(self):
        flags = cotrain.whole_track_flags([True, False, True, True], [-1, 2, .5, -3], [], ['FC', 'FC', 'FC', 'gray'],
                                          {'gray'}, external_budget=False)
        self.assertEqual(flags, [False, True, True, True])
        flags = cotrain.whole_track_flags([True, False, True, True], [-1, 2, .5, -3], [], ['FC', 'FC', 'FC', 'gray'],
                                          {'gray', 'FC'}, external_budget=False)
        self.assertEqual(flags, [True, False, True, True])
        flags = cotrain.whole_track_flags([True, False, True], [-2, -1, -3], [], ['FC'] * 3, {'gray'},
                                          external_budget=False)
        self.assertEqual(sum(flags), 2)

    def test_projection_tie_and_overshoot_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'tie'):
            cotrain.whole_track_flags([True, False], [1, 1], [], ['FC', 'FC'], {'gray'}, external_budget=False)
        with self.assertRaisesRegex(ValueError, 'budget'):
            cotrain.whole_track_flags([True, False, False], [2, -1, -3], [[0, 1]], ['FC'] * 3, {'gray'},
                                      external_budget=False)
        for flags in ([False] * 3, [True] * 3):
            actual = cotrain.whole_track_flags(flags, [3, 2, 1], [[0, 1]], ['FC'] * 3, {'gray'}, external_budget=False)
            self.assertEqual(actual, flags)

    def test_external_budget_never_exceeds_and_reports_the_shortfall(self):
        tracks, encodings = [[0, 1], [2, 3], [4, 5]], ['FC'] * 6
        # a budget of 3 that two-view tracks cannot fill exactly
        margins, teacher = [5., 4., 3., 2., 1., 0.], [True, True, True, False, False, False]
        with self.assertRaisesRegex(ValueError, 'budget'):
            cotrain.whole_track_flags(teacher, margins, tracks, encodings, {'gray'}, external_budget=False)
        flags = cotrain.whole_track_flags(teacher, margins, tracks, encodings, {'gray'}, external_budget=True)
        self.assertEqual(flags, [True, True, False, False, False, False])
        teacher = [True, True, False, False, False, False]
        exact = cotrain.whole_track_flags(teacher, margins, tracks, encodings, {'gray'}, external_budget=True)
        self.assertEqual(
            exact, cotrain.whole_track_flags(teacher, margins, tracks, encodings, {'gray'}, external_budget=False))
        self.assertEqual(sum(exact), 2)
        flags = cotrain.whole_track_flags([True, False, True, True], [-1, 2, .5, -3], [], ['FC', 'FC', 'FC', 'gray'],
                                          {'gray'}, external_budget=True)
        self.assertEqual(flags, [False, True, True, True])
        with self.assertRaisesRegex(ValueError, 'tie'):
            cotrain.whole_track_flags([True, False], [1, 1], [], ['FC', 'FC'], {'gray'}, external_budget=True)

    def test_symmetric_kl_and_gradients(self):
        a, b = torch.tensor([-.8, 1.2], requires_grad=True), torch.tensor([1., -2.], requires_grad=True)
        p, q = torch.distributions.Bernoulli(logits=a), torch.distributions.Bernoulli(logits=b)
        explicit = .5 * (torch.distributions.kl_divergence(p, q) + torch.distributions.kl_divergence(q, p)).mean()
        loss = cotrain.symmetric_kl(a, b)
        self.assertTrue(torch.allclose(loss, explicit, atol=1e-6))
        self.assertTrue(torch.equal(loss, cotrain.symmetric_kl(b, a)))
        loss.backward()
        self.assertTrue((a.grad != 0).all() and (b.grad != 0).all())
        self.assertTrue(torch.isfinite(cotrain.symmetric_kl(torch.tensor([-1000.]), torch.tensor([1000.]))))

    def test_checkpoint_rejects_wrong_training_contract(self):
        expected = dict(seed=7, records=10, positive_records=1)
        with patch.object(torch, 'load', return_value=dict(signature=dict(expected, seed=8), offset=0)):
            with self.assertRaisesRegex(ValueError, 'seed'):
                cotrain.load_student('unused.pt', expected)


class ViewDecisionUnitTests(unittest.TestCase):
    # Pseudo-colour views 0-13 with tracks A=[0, 1], B=[2, 3], C=[4, 5, 6], D=[10, 11] (medians 8.5, 5.5, 3.5, 1.75)
    # and singles 7, 8, 9, 12, 13; budget 3 (views 0, 1, 7). Gray views 14-17 keep the teacher's decisions.
    MARGINS = [9.0, 8.0, 6.0, 5.0, 4.0, 3.5, 3.0, 7.0, 4.5, 2.5, 6.5, -3.0, 0.5, -1.0,
               5.0, 4.0, -2.0, 1.0]
    TRACKS = [[0, 1], [2, 3], [4, 5, 6], [10, 11], [14, 15]]
    ENCODINGS = ['FC'] * 14 + ['gray'] * 4
    TEACHER = [True, True, False, False, False, False, False, True, False, False, False, False, False, False,
               True, True, False, True]
    KEYS = [f'id{i:02}' for i in range(18)]
    BASE = {0, 1, 7}

    def rerank(self, margins=None, teacher=None, **kwargs):
        kwargs.setdefault('tie_keys', self.KEYS)
        return cotrain.rerank_per_view(teacher or self.TEACHER, margins or self.MARGINS, self.TRACKS, self.ENCODINGS,
                                       {'gray'}, external_budget=True, **kwargs)

    def track(self, margins=None, teacher=None):
        return cotrain.whole_track_flags(teacher or self.TEACHER, margins or self.MARGINS, self.TRACKS, self.ENCODINGS,
                                         {'gray'}, external_budget=True)

    @staticmethod
    def fc(flags):
        return {i for i in range(14) if flags[i]}


    def test_the_per_view_top_k_replaces_the_whole_track_projection(self):
        teacher = list(self.TEACHER)
        teacher[8] = True                        # budget 4
        flags, report = self.rerank(teacher=teacher)
        item = report['domains']['FC']
        # the four highest views; view 10 belongs to track D, which the whole-track rule leaves out
        self.assertEqual(self.fc(flags), {0, 1, 7, 10})
        self.assertEqual((item['preprojection_count'], item['postprojection_count'], item['shortfall'],
                          item['projection'], item['decision_unit']),
                         (4, 4, 0, 'per_view', 'view'))
        # the whole-track base: track A takes 2 of the in-track budget of 3, no other track fits; single view 7 stays
        self.assertEqual(item['against_track_base'], dict(base_flagged=3, view_flagged=4, views_in=1, views_out=0))
        self.assertEqual(flags[14:], teacher[14:])
        self.assertEqual((item['cutoff'], item['cutoff_gap'], item['tie_at_cutoff']), ((6.5 + 6.0) / 2, 0.5, False))
        plain = self.track(teacher=teacher)
        self.assertEqual(self.fc(plain), {0, 1, 7})


    def test_equal_margins_at_the_cut_are_ordered_by_the_instance_id(self):
        margins = list(self.MARGINS)
        # views 9 and 12 tie; with budget 11 the cut falls between them (ranks: 0 1 7 10 2 3 8 4 5 6, then the tie)
        margins[9] = margins[12] = 2.0
        teacher = [False] * 18
        for i in (14, 15, 17):
            teacher[i] = True
        for i in (0, 1, 7, 10, 2, 3, 8, 4, 5, 6, 9):
            teacher[i] = True
        flags, report = self.rerank(margins=margins, teacher=teacher)
        self.assertEqual(self.fc(flags) - {0, 1, 2, 3, 4, 5, 6, 7, 8, 10}, {9})
        self.assertTrue(report['domains']['FC']['tie_at_cutoff'])
        self.assertEqual(report['domains']['FC']['tie_broken_by'], 'instance_id')
        flags, _ = self.rerank(margins=margins, teacher=teacher, tie_keys=self.KEYS[:9] + ['z'] + self.KEYS[10:])
        # key 'z' sorts view 9 after view 12
        self.assertEqual(self.fc(flags) - {0, 1, 2, 3, 4, 5, 6, 7, 8, 10}, {12})

    def test_the_base_that_cannot_be_formed_is_reported_not_raised(self):
        flags, report = cotrain.rerank_per_view([True, False, False], [2, -1, -3], [[0, 1]], ['FC'] * 3, {'gray'},
                                                external_budget=False, tie_keys=['a', 'b', 'c'])
        self.assertEqual(flags, [True, False, False])
        # the whole-track rule would flag track [0, 1] whole: 1 -> 2 views
        self.assertIn('budget', report['domains']['FC']['against_track_base']['error'])

    def test_the_views_only_the_whole_track_rule_flags_are_listed_by_instance_id(self):
        # budget 3: the track [0, 1, 2] does not fit the in-track budget of 2, so the whole-track rule takes [3, 4]
        margins, teacher, tracks = ([-1.8, 4.6, 3.9, -0.7, 1.5, 1.0, 2.9, 4.1],
                                    [True, True, False, True, False, False, False, False], [[0, 1, 2], [3, 4]])
        keys = [f'id{i}' for i in range(8)]
        view, report = cotrain.rerank_per_view(teacher, margins, tracks, ['FC'] * 8, set(), external_budget=True,
                                               tie_keys=keys)
        track = cotrain.whole_track_flags(teacher, margins, tracks, ['FC'] * 8, set(), external_budget=True)
        item = report['domains']['FC']
        self.assertEqual(([i for i in range(8) if view[i]], [i for i in range(8) if track[i]]), ([1, 2, 7], [3, 4, 7]))
        self.assertEqual(item['track_only_ids'], ['id3', 'id4'])
        self.assertEqual(item['track_only_ids'], sorted(keys[i] for i in range(8) if track[i] and not view[i]))
        self.assertEqual(item['against_track_base']['views_out'], len(item['track_only_ids']))
        self.assertEqual(sorted(item['against_track_base']), ['base_flagged', 'view_flagged', 'views_in', 'views_out'])
        _, refused = cotrain.rerank_per_view([True, False, False], [2, -1, -3], [[0, 1]], ['FC'] * 3, {'gray'},
                                             external_budget=False, tie_keys=['a', 'b', 'c'])
        self.assertNotIn('track_only_ids', refused['domains']['FC'])

    def test_k_beyond_the_views_and_missing_keys_are_errors_and_all_or_none_is_allowed(self):
        with self.assertRaisesRegex(ValueError, 'tie_keys'):
            self.rerank(tie_keys=None)
        with self.assertRaisesRegex(ValueError, 'tie_keys'):
            self.rerank(tie_keys=self.KEYS[:5])
        with self.assertRaisesRegex(ValueError, 'adapted encoding'):
            cotrain.rerank_per_view([True], [1.], [], ['gray'], {'gray'}, external_budget=False, tie_keys=['a'])
        flags, report = self.rerank(teacher=[True] * 14 + [False] * 4)    # budget 14: every pseudo-colour view
        self.assertEqual(self.fc(flags), set(range(14)))
        self.assertIsNone(report['domains']['FC']['cutoff'])

    def test_the_non_external_budget_works_for_the_per_view_rule(self):
        flags, report = cotrain.rerank_per_view(self.TEACHER, self.MARGINS, self.TRACKS, self.ENCODINGS, {'gray'},
                                                external_budget=False, tie_keys=self.KEYS)
        self.assertEqual(self.fc(flags), self.BASE)
        self.assertEqual(report['domains']['FC']['against_track_base'],
                         dict(base_flagged=3, view_flagged=3, views_in=0, views_out=0))


class TinyApplyTests(unittest.TestCase):
    def run_apply(self, directory, records, tracks, encodings, teacher_flags, margins, **kwargs):
        selection = dict(threshold=.1, offset_distance=0, offset_size=0)
        labelled = [dict(r, instance_id='source_' + r['instance_id']) for r in records[:6]]
        train_cpu = partial(cotrain.train_student, device='cpu', workers=0)
        predict_cpu = partial(cotrain.predict_student, device='cpu', workers=0)
        patches = [patch.multiple(cotrain, STEPS=2, BATCH=4, MICRO=2, PAIRS=2),
                   patch.object(cotrain, 'build_model', side_effect=tiny_model),
                   patch.object(cotrain, 'file_sha256', return_value='small-cpu-fixture'),
                   patch.object(cotrain, 'acquisition_scope', return_value=(encodings, {'gray'}, {})),
                   patch.object(cotrain, 'labelled_training', return_value=labelled),
                   patch.object(common_tracks, 'module_tracks', return_value=tracks),
                   patch.object(ir_state, 'load_selection', return_value=selection),
                   patch.object(cotrain, 'predict_student', side_effect=predict_cpu)]
        training = patch.object(cotrain, 'train_student', side_effect=train_cpu)
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        mock = training.start()
        self.addCleanup(training.stop)
        return mock

    def fixture(self, directory):
        records, tracks, encodings, margins, evidence = synthetic_split(tracks_per_encoding=6)
        images = image_records(directory, len(records))
        records = [dict(image_record, instance_id=r['instance_id'], image_id=r['image_id'])
                   for image_record, r in zip(images, records)]
        teacher_flags = [bool(m >= 0) for m in margins]
        return records, tracks, encodings, margins, evidence, teacher_flags


    def test_adapted_budget_replaces_the_fc_budget_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            records, tracks, encodings, margins, evidence, teacher = self.fixture(directory)
            self.run_apply(directory, records, tracks, encodings, teacher, margins)
            fc = [i for i, e in enumerate(encodings) if e == 'FC']
            # a palette-index budget of 6 pseudo-colour views; its gray rows are not used
            other = [i < 6 for i in range(len(records))]
            budget = dict(flags=other, source='palette_index', palette=dict(method='rgb_arc'))
            self.assertNotEqual(sum(other[i] for i in fc), sum(teacher[i] for i in fc))
            with patch.object(cotrain, 'site_normal_evidence', return_value=({'FC': evidence}, {'FC': {}})), \
                    patch.object(cotrain, 'STUDENT_SEEDS', (3,)):
                flags = cotrain.apply(directory, records, margins, teacher, tracks, state_dir=directory,
                                      cotrain_dir=directory / 'a', adapted_budget=budget)
                cotrain.apply(directory, records, margins, teacher, tracks, state_dir=directory,
                              cotrain_dir=directory / 'b', adapted_budget=None)
            report = json.loads((directory / 'a/report.json').read_text())
            item = report['domains']['FC']
            self.assertEqual(item['teacher_budget'], 6)
            self.assertEqual(item['teacher_budget_scalar_in_use'], sum(teacher[i] for i in fc))
            self.assertEqual((item['projection'], item['postprojection_count'], item['shortfall']), ('per_view', 6, 0))
            self.assertEqual(sum(flags[i] for i in fc), 6)
            self.assertEqual(item['decision_unit'], 'view')
            self.assertEqual(report['inference']['rules'], dict(budget_source='palette_index', decision_unit='view'))
            self.assertEqual(report['budget_source'], dict(source='palette_index', palette=dict(method='rgb_arc')))
            self.assertEqual(flags[len(fc):], teacher[len(fc):])
            self.assertNotIn('fc_scalar', report)  # the students read frames as luma: no frame scalar is recorded
            default = json.loads((directory / 'b/report.json').read_text())
            self.assertEqual(default['budget_source'], dict(source='same'))
            self.assertNotIn('teacher_budget_scalar_in_use', default['domains']['FC'])
            self.assertEqual(default['domains']['FC']['teacher_budget'], sum(teacher[i] for i in fc))
            self.assertEqual((directory / 'a/track_split.json').read_text(),
                             (directory / 'b/track_split.json').read_text())
            self.assertEqual(report['split_sha256'], default['split_sha256'])


    def test_a_target_of_source_encodings_only_keeps_the_teacher_flags_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            records, tracks, encodings, margins, evidence, teacher = self.fixture(directory)
            self.run_apply(directory, records, tracks, ['gray'] * len(records), teacher, margins)
            flags = cotrain.apply(directory, records, margins, teacher, tracks, state_dir=directory,
                                  cotrain_dir=directory / 'none', adapted_budget=None)
            self.assertIs(flags, teacher)
            self.assertFalse((directory / 'none').exists())


def reference_decision(scores, tracks, views, budget):
    order = sorted(views, key=lambda i: -scores[i])
    cutoff = (scores[order[budget - 1]] + scores[order[budget]]) / 2
    flags = {i: scores[i] - cutoff >= 0 for i in views}
    tracked = {i for track in tracks for i in track}
    allowance = sum(flags[i] for i in tracked)
    for i in tracked:
        flags[i] = False
    used = 0
    for track in sorted(tracks, key=lambda t: -statistics.median([scores[i] - cutoff for i in t])):
        if used >= allowance:
            break
        if used + len(track) > allowance:
            continue
        for i in track:
            flags[i] = True
        used += len(track)
    return {i for i, flag in flags.items() if flag}


class RerankTests(unittest.TestCase):
    # FC views 0-10 and gray views 11-12. P=[0, 1, 2] (9, 1, -9) and Q=[3, 4, 5] (3.0, 3.1, 2.9) are tracks,
    # R=[9, 10] a cold track, 6/7/8 views outside any track (4, -2, 0.5); the gray track [11, 12] keeps the teacher.
    MARGINS = [9., 1., -9., 3., 3.1, 2.9, 4., -2., .5, -1., -1.5, 5., 4.]
    TRACKS = [[0, 1, 2], [3, 4, 5], [9, 10], [11, 12]]
    ENCODINGS = ['FC'] * 11 + ['gray'] * 2
    # budget: four FC views; the gray rows are the source decisions
    TEACHER = [True, True, True, True] + [False] * 7 + [True, True]
    FC = range(11)

    def rerank(self, margins=None, teacher=None):
        return cotrain.whole_track_flags(teacher or self.TEACHER, margins or self.MARGINS, self.TRACKS, self.ENCODINGS,
                                         {'gray'}, external_budget=True)

    def flagged(self, flags):
        return {i for i in self.FC if flags[i]}

    def test_the_whole_track_rule_flags_the_budget_by_median_and_the_source_keeps_the_teacher(self):
        flags = self.rerank()
        self.assertEqual(self.flagged(flags), {3, 4, 5, 6})
        self.assertEqual(flags[11:], [True, True])

    def test_random_instances_follow_the_reference(self):
        rng = np.random.default_rng(21)
        for _ in range(120):
            views = 44
            pool = rng.permutation(views).tolist()
            tracks = []
            while len(pool) > 6 and rng.random() < 0.92:
                size = int(rng.integers(2, 5))
                tracks.append(sorted(pool[:size]))
                pool = pool[size:]
            margins = rng.normal(0, 3, views)
            budget = int(rng.integers(5, 30))
            teacher = np.zeros(views, bool)
            teacher[:budget] = True
            flags = cotrain.whole_track_flags(teacher.tolist(), margins, tracks, ['FC'] * views, {'gray'},
                                              external_budget=True)
            expected = reference_decision(margins.tolist(), tracks, list(range(views)), budget)
            self.assertEqual({i for i in range(views) if flags[i]}, expected)
            self.assertLessEqual(sum(flags), budget)


class InferenceRecordTests(unittest.TestCase):
    def test_the_rules_in_force_name_the_budget_source_and_the_decision_unit(self):
        self.assertEqual(cotrain.rules_in_force(budget_source='palette_index'),
                         dict(budget_source='palette_index', decision_unit='view'))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
