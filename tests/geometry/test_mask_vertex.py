"""Tests of ``mask_vertex``: inverting the PIL fill, the fit gate, the guards, the IR side shifts and ``apply``."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from solarpanel.geometry import mask_vertex


def _mask(polygons, size=(400, 300)):
    """Non-black mask as the dataset makes it: PIL fill with floored vertices; ``size`` is (width, height)."""
    image = Image.new('1', size, 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        draw.polygon([(int(np.floor(x)), int(np.floor(y))) for x, y in polygon], fill=1)
    return np.array(image, dtype=bool)


TRUE = np.array([[100.37, 80.81], [221.64, 83.22], [219.12, 161.55], [97.93, 159.18]])


def _line_error(polygon, truth):
    out = []
    for i in range(4):
        a, b = truth[i], truth[(i + 1) % 4]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        for s in (0.3, 0.7):
            p = a + s * (b - a)
            c, d = polygon[i], polygon[(i + 1) % 4]
            m = np.array([n, -(d - c) / np.linalg.norm(d - c)]).T
            out.append(abs(np.linalg.solve(m, c - p)[0]))
    return float(np.mean(out))


class MaskVertexTest(unittest.TestCase):
    def test_inverts_the_pil_forward_model(self):
        mask = _mask([TRUE])
        start = TRUE + np.array([[0.6, -0.7], [-0.5, 0.8], [0.7, 0.6], [-0.8, -0.5]])
        q, ends = mask_vertex.recover(start, mask)
        self.assertEqual(sorted(ends), [0, 1, 2, 3])
        self.assertTrue(all(v[2] == 1.0 for v in ends.values()))
        self.assertLessEqual(np.abs(q - np.floor(TRUE)).max(), 1)
        new, moved, fit = mask_vertex.refine_polygon(start, mask, 'EO')
        self.assertEqual(moved, 4)
        self.assertLess(_line_error(new, TRUE), 0.35)
        self.assertLess(_line_error(new, TRUE), _line_error(start, TRUE))

    def test_hidden_edge_keeps_its_line(self):
        # The neighbour (TRUE shifted by its top edge) abuts TRUE's right edge (edge 1) with no black between them.
        neighbour = TRUE + [TRUE[1, 0] - TRUE[0, 0], TRUE[1, 1] - TRUE[0, 1]]
        mask = _mask([TRUE, neighbour])
        start = TRUE + 0.4
        q, ends = mask_vertex.recover(start, mask)
        self.assertNotIn(1, ends)
        new, _, _ = mask_vertex.refine_polygon(start, mask, 'EO')
        a, b = start[1], start[2]
        n = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        self.assertAlmostEqual(float(n @ (new[1] - a)), 0.0, places=6)
        self.assertAlmostEqual(float(n @ (new[2] - a)), 0.0, places=6)

    def test_fit_gate_leaves_a_noisy_edge(self):
        mask = _mask([TRUE])
        # Isolated 1 px steps below every third column of the bottom edge (edge 2), which no quadrilateral fill has.
        for x in range(110, 210, 3):
            y = int(np.flatnonzero(mask[150:170, x]).max()) + 150
            mask[y + 1, x] = True
        start = TRUE + 0.3
        _, ends = mask_vertex.recover(start, mask)
        noisy = [e for e, v in ends.items() if v[2] < mask_vertex.FIT_MIN]
        self.assertIn(2, noisy)
        new, moved, _ = mask_vertex.refine_polygon(start, mask, 'EO')
        self.assertEqual(moved, len(ends) - len(noisy))
        a, b = start[2], start[3]
        n = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        self.assertAlmostEqual(float(n @ (new[2] - a)), 0.0, places=6)

    def test_guards(self):
        mask = _mask([TRUE])
        concave = np.array([[100, 80], [220, 83], [150, 120], [98, 159]], float)
        self.assertIsNone(mask_vertex.refine_polygon(concave, mask, 'EO')[0])
        self.assertIsNone(mask_vertex.refine_polygon(TRUE[:3], mask, 'EO')[0])
        # Beyond the HALF px scan: no edge shows a transition.
        far = TRUE + 8.0
        self.assertIsNone(mask_vertex.refine_polygon(far, mask, 'EO')[0])
        ir_mid = np.array([[100.2, 80.3], [180.6, 80.9], [180.1, 160.4], [99.7, 159.8]])
        self.assertIsNotNone(mask_vertex.refine_polygon(ir_mid + 0.4, _mask([ir_mid]), 'EO')[0])

    def test_apply_changes_only_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = Path(tmp)
            (view / 'test/EO/image').mkdir(parents=True)
            rgb = np.zeros((300, 400, 3), np.uint8)
            rgb[_mask([TRUE])] = 200
            Image.fromarray(rgb).save(view / 'test/EO/image/test_001.png')
            key = 'test/EO/image/test_001.png'
            submission = {key: [dict(label='solar_panel', points=(TRUE + 0.4).tolist()),
                                dict(label='crack', points=[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0]], reason='r')]}
            before = json.dumps(submission)
            out, report = mask_vertex.apply(view, submission)
            self.assertEqual(json.dumps(submission), before)
            self.assertEqual(list(out), list(submission))
            self.assertEqual([(o['label'], o.get('reason')) for o in out[key]],
                             [(o['label'], o.get('reason')) for o in submission[key]])
            self.assertEqual(out[key][1], submission[key][1])
            self.assertNotEqual(out[key][0]['points'], submission[key][0]['points'])
            self.assertEqual(report['counts']['EO']['moved'], 1)


IR_SMALL = np.array([[100.37, 80.81], [150.64, 82.22], [149.12, 121.55], [98.93, 120.18]])


class ConventionAndSideShiftTests(unittest.TestCase):
    def test_side_shift_moves_every_edge_of_an_unrecovered_polygon(self):
        box = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0]])
        black = np.zeros((100, 100), bool)
        new, moved, _ = mask_vertex.refine_polygon(box, black, 'IR')
        s = mask_vertex.IR_SIDE_SHIFTS
        expected = np.array([[10 + s['L'], 10 + s['T']], [50 + s['R'], 10 + s['T']],
                             [50 + s['R'], 40 + s['B']], [10 + s['L'], 40 + s['B']]])
        np.testing.assert_allclose(new, expected, atol=1e-9)
        self.assertEqual(moved, 4)
        self.assertIsNone(mask_vertex.refine_polygon(box, black, 'EO')[0])
        with mock.patch.object(mask_vertex, 'IR_SIDE_SHIFTS', {}):
            self.assertIsNone(mask_vertex.refine_polygon(box, black, 'IR')[0])

    def test_side_shift_keeps_the_recovered_edges_and_shifts_the_hidden_one(self):
        # A neighbour on the right, as in test_hidden_edge_keeps_its_line, hides edge 1.
        neighbour = IR_SMALL + [IR_SMALL[1, 0] - IR_SMALL[0, 0], IR_SMALL[1, 1] - IR_SMALL[0, 1]]
        mask, start = _mask([IR_SMALL, neighbour]), IR_SMALL + 0.4
        _, ends = mask_vertex.recover(start, mask)
        self.assertNotIn(1, ends)
        with mock.patch.object(mask_vertex, 'IR_SIDE_SHIFTS', {}):
            plain, _, _ = mask_vertex.refine_polygon(start, mask, 'IR')
        shifted, _, _ = mask_vertex.refine_polygon(start, mask, 'IR')
        a, b = start[1], start[2]
        n = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
        a_shift = a + [mask_vertex.IR_SIDE_SHIFTS['R'], 0.0]
        self.assertAlmostEqual(float(n @ (shifted[1] - a_shift)), 0.0, places=6)
        self.assertAlmostEqual(float(n @ (shifted[2] - a_shift)), 0.0, places=6)
        for i in (0, 3):
            c, d = plain[3], plain[0]
            m = np.array([(d - c)[1], -(d - c)[0]]) / np.linalg.norm(d - c)
            self.assertAlmostEqual(float(m @ (shifted[i] - c)), 0.0, places=6)

class ConvexTests(unittest.TestCase):
    def test_a_quadrilateral_is_strictly_convex_when_every_turn_goes_the_same_way(self):
        self.assertTrue(mask_vertex.is_strictly_convex(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)))
        self.assertFalse(mask_vertex.is_strictly_convex(np.array([[0, 0], [10, 10], [10, 0], [0, 10]], float)))


class ApplyReportTests(unittest.TestCase):
    def test_apply_reports_the_counts_per_modality(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = Path(tmp)
            (view / 'test/IR/image').mkdir(parents=True)
            rgb = np.zeros((300, 400, 3), np.uint8)
            rgb[_mask([IR_SMALL])] = 200
            Image.fromarray(rgb).save(view / 'test/IR/image/test_001.png')
            key = 'test/IR/image/test_001.png'
            sub, report = mask_vertex.apply(view, {key: [dict(label='solar_panel', points=(IR_SMALL + 0.3).tolist())]})
            self.assertEqual(list(report), ['counts'])
            self.assertEqual((report['counts']['IR']['polygons'], report['counts']['IR']['moved']), (1, 1))
            self.assertNotEqual(sub[key][0]['points'], (IR_SMALL + 0.3).tolist())


if __name__ == '__main__':
    unittest.main()
