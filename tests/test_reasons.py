"""Tests of ``solarpanel.reasons``: minimum-Bayes-risk choice, IR hot-region descriptor and sentence policy."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from solarpanel import reasons
from solarpanel.reasons import MbrReasoner, bucket_name, ir_descriptor

EO = 'test/EO/image/test_001.jpg'
IR = 'test/IR/image/test_001.jpg'
EO2 = 'test/EO/image/test_002.jpg'
IR2 = 'test/IR/image/test_002.jpg'
BOARD, INTERNAL, DEEP, SURFACE = 'board', 'internal', 'deep sentence', 'surface sentence'


def obj(label, reason=None):
    out = dict(label=label, points=[[0, 0], [1, 0], [1, 1], [0, 1]])
    if reason is not None:
        out['reason'] = reason
    return out


class FakeReasoner:
    def __init__(self):
        self.buckets = {('IR', bucket_name('IR', True)): dict(candidates=[BOARD]),
                        ('IR', bucket_name('IR', False)): dict(candidates=[INTERNAL, 'bypass']),
                        ('EO', bucket_name('EO', True)): dict(candidates=[DEEP]),
                        ('EO', bucket_name('EO', False)): dict(candidates=[SURFACE])}
        self.queries = []

    def predict(self, queries):
        self.queries += queries
        return [{('IR', True): BOARD, ('IR', False): INTERNAL, ('EO', True): DEEP, ('EO', False): SURFACE}[
                    (q['modality'], q['partner_flag'])] for q in queries]


def built():
    return {
        # partner True (IR holds a hotspot); DEEP is a candidate of its bucket
        EO: [obj('solar_panel'), obj('crack', DEEP)],
        # partner True (EO holds a crack); INTERNAL is a partner-False candidate: stale
        IR: [obj('solar_panel'), obj('hotspot', INTERNAL)],
        # partner False (IR2 holds no hotspot); DEEP is a partner-True candidate: stale
        EO2: [obj('solar_panel'), obj('crack', DEEP)],
        IR2: [obj('solar_panel'), obj('solar_panel')],
    }


class BucketTests(unittest.TestCase):
    def test_partner_flag_reads_the_other_modality_of_the_same_file_name_in_the_final_labels(self):
        b = built()
        self.assertTrue(reasons.partner_flag(b, EO))
        self.assertTrue(reasons.partner_flag(b, IR))
        self.assertFalse(reasons.partner_flag(b, EO2))
        b[IR2][0] = obj('hotspot', INTERNAL)
        self.assertTrue(reasons.partner_flag(b, EO2))
        self.assertTrue(reasons.partner_flag(b, IR2))

    def test_a_missing_partner_image_is_partner_false(self):
        self.assertFalse(reasons.partner_flag({EO: [obj('crack', DEEP)]}, EO))

    def test_defects_lists_only_crack_in_eo_and_hotspot_in_ir(self):
        b = built()
        b[EO][0] = obj('hotspot', 'x')
        self.assertEqual([(k, i, m, f) for k, i, m, f in reasons.defects(b)],
                         [(EO, 1, 'EO', True), (IR, 1, 'IR', True), (EO2, 1, 'EO', False)])


class RefreshTests(unittest.TestCase):
    def run_refresh(self, b):
        reasoner = FakeReasoner()
        with mock.patch.object(reasons, 'ir_descriptor', return_value=[0.0] * 4):
            return reasons.refresh('.', b, reasoner), reasoner

    def test_only_sentences_outside_their_final_bucket_are_replaced(self):
        b = built()
        (out, report), reasoner = self.run_refresh(b)
        self.assertEqual(out[IR][1]['reason'], BOARD)
        self.assertEqual(out[EO2][1]['reason'], SURFACE)
        self.assertEqual(out[EO][1]['reason'], DEEP)
        self.assertEqual(report['stale'], 2)
        self.assertEqual(report['changed_by_bucket'], {'EO_partner_false': 1, 'IR_partner_true': 1})
        self.assertEqual(report['buckets'], {'EO_partner_false': 1, 'EO_partner_true': 1, 'IR_partner_true': 1})
        self.assertEqual([(q['modality'], q['partner_flag']) for q in reasoner.queries], [('IR', True), ('EO', False)])

    def test_a_sentence_of_the_right_bucket_is_kept_even_if_it_is_not_the_one_the_reasoner_would_pick(self):
        # IR: no EO frame of its name, partner False; IR2: EO2 holds a crack, partner True
        b = {IR: [obj('hotspot', 'bypass')], IR2: [obj('hotspot', 'bypass')], EO2: [obj('crack', DEEP)]}
        (out, report), reasoner = self.run_refresh(b)
        self.assertEqual(out[IR][0]['reason'], 'bypass')
        self.assertEqual(out[IR2][0]['reason'], BOARD)
        self.assertEqual(report['stale'], 1)
        self.assertEqual(len(reasoner.queries), 1)

    def test_labels_points_order_and_untouched_images_are_unchanged_and_the_input_is_not_mutated(self):
        b = built()
        snapshot = {k: [dict(o) for o in v] for k, v in b.items()}
        (out, _), _ = self.run_refresh(b)
        self.assertEqual(b, snapshot)
        self.assertIs(out[EO], b[EO])
        for key in b:
            self.assertEqual([(o['label'], o['points']) for o in out[key]], [(o['label'], o['points']) for o in b[key]])
        self.assertEqual(list(out[IR][1]), ['label', 'points', 'reason'])

    def test_the_reasoner_is_asked_only_for_stale_objects_and_a_factory_is_called_once(self):
        calls = []
        reasoner = FakeReasoner()

        def factory():
            calls.append(1)
            return reasoner

        with mock.patch.object(reasons, 'ir_descriptor', return_value=[0.0] * 4):
            reasons.refresh('.', built(), factory)
        self.assertEqual(len(calls), 1)

    def test_without_defects_the_reasoner_is_not_fitted(self):
        calls = []
        out, report = reasons.refresh('.', {EO: [obj('solar_panel')]}, lambda: calls.append(1))
        self.assertEqual((calls, report['stale']), ([], 0))
        self.assertEqual(list(out), [EO])

    def test_a_defect_without_a_sentence_gets_one(self):
        b = {EO: [obj('crack')], IR: [obj('hotspot')]}
        (out, report), _ = self.run_refresh(b)
        self.assertEqual((out[EO][0]['reason'], out[IR][0]['reason']), (DEEP, BOARD))
        self.assertEqual(report['stale'], 2)


class EoStringTests(unittest.TestCase):
    def test_the_two_strings_follow_the_partner_flag_and_ir_is_unchanged(self):
        b = built()
        out, report = reasons.eo_two_cause(b)
        self.assertEqual(out[EO][1]['reason'], reasons.EO_STRINGS[True])
        self.assertEqual(out[EO2][1]['reason'], reasons.EO_STRINGS[False])
        self.assertIs(out[IR], b[IR])
        self.assertEqual(out[IR][1]['reason'], INTERNAL)
        self.assertEqual(report, dict(assigned={'EO_partner_false': 1, 'EO_partner_true': 1}, changed=2))

    def test_the_strings_are_the_first_entries_of_the_minimum_risk_table(self):
        self.assertTrue(reasons.EO_STRINGS[True].startswith('該模組面板破損，裂損深及導電層。'))
        self.assertTrue(reasons.EO_STRINGS[False].startswith('模組面板有局部實體損傷，表面已破損。'))
        self.assertEqual(len(set(reasons.EO_STRINGS.values())), 2)

    def test_solar_panel_objects_get_no_reason(self):
        out, _ = reasons.eo_two_cause(built())
        self.assertNotIn('reason', out[EO][0])


class ApplyTests(unittest.TestCase):
    def test_both_steps_count_the_changed_objects_against_the_input(self):
        reasoner = FakeReasoner()
        with mock.patch.object(reasons, 'ir_descriptor', return_value=[0.0] * 4):
            out, report = reasons.apply_policy('.', built(), reasoner)
        self.assertEqual((out[IR][1]['reason'], out[EO][1]['reason'], out[EO2][1]['reason']),
                         (BOARD, reasons.EO_STRINGS[True], reasons.EO_STRINGS[False]))
        self.assertEqual(report['reasons_changed'], 3)


class IrPartnerFalseTests(unittest.TestCase):
    def test_only_partner_false_hotspots_get_the_fixed_string(self):
        b = built()
        b[IR2] = [obj('solar_panel'), obj('hotspot', 'old')]
        # EO2 has no crack, so IR2's hotspot is partner False; EO has one, so IR's is partner True
        b[EO2] = [obj('solar_panel')]
        b[EO] = [obj('solar_panel'), obj('crack', DEEP)]
        out, report = reasons.ir_partner_false(b)
        self.assertEqual(out[IR][1]['reason'], INTERNAL)
        self.assertEqual(out[IR2][1]['reason'], reasons.IR_PARTNER_FALSE_STRING)
        self.assertEqual(out[EO][1]['reason'], DEEP)
        self.assertEqual(report, dict(assigned=dict(IR_partner_false=1, IR_partner_true=1), changed=1))
        self.assertEqual(b[IR2][1]['reason'], 'old')

    def test_apply_ends_with_the_fixed_string_of_the_partner_false_hotspots(self):
        b = built()
        b[EO2] = [obj('solar_panel')]
        b[IR2] = [obj('solar_panel'), obj('hotspot', 'x')]
        with mock.patch.object(reasons, 'ir_descriptor', return_value=[0.0] * 4):
            out, rep = reasons.apply_policy('.', b, FakeReasoner())
        self.assertEqual(out[IR2][1]['reason'], reasons.IR_PARTNER_FALSE_STRING)
        self.assertEqual(list(rep), ['refresh', 'eo_two_cause', 'ir_partner_false', 'reasons_changed'])


def _reasoner():
    # Utility rows: candidates centroid, A, B; columns: references A, A2 (descriptor near 0), B, B2 (near 5).
    model = MbrReasoner(backend=None, scorer=None, neighbours={'EO': None, 'IR': 2})
    candidates, refs = ['centroid', 'A', 'B'], ['A', 'A2', 'B', 'B2']
    utility = np.array([[0.83, 0.83, 0.70, 0.70], [1.00, 0.80, 0.60, 0.60], [0.60, 0.60, 1.00, 0.79]])
    model.buckets[('IR', bucket_name('IR', False))] = {
        'candidates': candidates, 'utility': utility, 'same': np.array([[c == r for r in refs] for c in candidates]),
        'descriptors': np.array([[0.0], [0.1], [5.0], [5.1]]), 'scale': (np.array([0.0]), np.array([1.0]))}
    return model


class ReasonTests(unittest.TestCase):
    def test_bucket_names_follow_partner_modality(self):
        self.assertEqual(bucket_name('EO', True), 'partner_IR_anomaly=true')
        self.assertEqual(bucket_name('IR', False), 'partner_EO_anomaly=false')

    def test_leave_one_out_prevents_memorized_paraphrase_from_winning(self):
        common = dict(modality='IR', partner_flag=False, descriptor=[0.05])
        # neighbours A, A2: without leave-one-out 'A' would win, (1.00 + 0.80) / 2 > 0.83
        self.assertEqual(_reasoner().predict([common]), ['centroid'])

    def test_rare_family_neighbours_switch_to_that_family(self):
        self.assertEqual(_reasoner().predict([dict(modality='IR', partner_flag=False, descriptor=[5.05])]), ['B'])

    def test_missing_bucket_falls_back_to_other_partner_bucket(self):
        self.assertEqual(_reasoner().predict([dict(modality='IR', partner_flag=True, descriptor=[0.05])]), ['centroid'])

    def test_hot_region_descriptor_sees_a_hot_strip(self):
        image = np.full((40, 40, 3), 100, np.uint8)
        image[10:30, 10:14] = 220
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'ir.png')
            Image.fromarray(image).save(path)
            module = [[5, 5], [30, 5], [30, 35], [5, 35]]
            fraction, elongation, peak, mean = ir_descriptor(path, module, [[[32, 0], [39, 0], [39, 39], [32, 39]]])
        self.assertGreater(fraction, 0.05)
        self.assertGreater(elongation, 2.0)
        self.assertGreater(peak, 100)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class NumberedReasoner:
    def __init__(self):
        self.queries = []

    def predict(self, queries):
        self.queries += queries
        return [f'reason {i}' for i in range(len(queries))]


class HotspotSentenceTests(unittest.TestCase):
    def test_sentences_use_the_solar_panels_left_after_the_relabelling_and_the_partner_flag(self):
        built = {'test/EO/image/test_001.jpg': [dict(label='crack', points=rect(0, 0, 5, 5), reason='r')],
                 'test/IR/image/test_001.jpg': [dict(label='solar_panel', points=rect(0, 0, 10, 10)),
                                                dict(label='solar_panel', points=rect(20, 0, 30, 10)),
                                                dict(label='hotspot', points=rect(40, 0, 50, 10), reason='r')]}
        seen = []
        with mock.patch('solarpanel.reasons.ir_descriptor',
                        lambda path, polygon, normals: seen.append((path, polygon, normals)) or [0.0] * 4):
            reasoner = NumberedReasoner()
            text = reasons.hotspot_sentences(Path('/v'), built, [('test/IR/image/test_001.jpg', 0)], reasoner)
        self.assertEqual(text, {('test/IR/image/test_001.jpg', 0): 'reason 0'})
        self.assertEqual(reasoner.queries[0]['partner_flag'], True)
        # the relabelled module itself and the hotspot are not normal modules
        self.assertEqual(seen[0][2], [rect(20, 0, 30, 10)])
        self.assertEqual(seen[0][0], '/v/test/IR/image/test_001.jpg')


if __name__ == '__main__':
    unittest.main()
