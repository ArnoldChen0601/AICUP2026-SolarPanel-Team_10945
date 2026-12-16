"""Tests of solarpanel.ir.state: decision rule and threshold, box labels, checkpoints, teacher decisions and rows."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import numpy as np
import torch

from solarpanel.common import palette
from solarpanel.common import tracks as common_tracks
from solarpanel.geometry import polygons
from solarpanel.ir import state as ir_state


class DecisionTests(unittest.TestCase):
    def test_mean_probability_decision(self):
        self.assertTrue(ir_state._decide(0.2, [0.1, 0.1, 0.5]))
        self.assertFalse(ir_state._decide(0.3, [0.1, 0.1, 0.5]))

    def test_threshold_tie_break_prefers_recall_within_one_error(self):
        counts = {'0.5': [435, 3, 9], '0.4': [439, 3, 5], '0.3': [439, 5, 5], '0.2': [440, 7, 4],
                  '0.1': [442, 7, 2]}
        self.assertEqual(ir_state.choose_threshold(counts), 0.1)       # fp + fn 9 against the best 8
        counts['0.1'] = [442, 12, 2]
        self.assertEqual(ir_state.choose_threshold(counts), 0.4)       # 14: more than one above the best

    def test_the_stored_selection_is_read_as_it_was_written(self):
        selection = dict(threshold=0.1, threshold_counts={'0.1': [1, 2, 3]}, offset_size=64, offset_distance=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'selection.json').write_text(json.dumps(selection))
            self.assertEqual(ir_state.load_selection(Path(tmp)), selection)

    def test_decision_margin_reproduces_the_per_view_rule(self):
        for p, s in (([0.2, 0.05, 0.1], 0.0), ([0.01, 0.02, 0.0], 11.0), ([0.01, 0.0, 0.02], 9.9),
                     ([0.1, 0.1, 0.1], -5)):
            expected = ir_state._decide(0.1, p) or s >= ir_state.RELATIVE_MARGIN
            self.assertEqual(ir_state.decision_margin(0.1, p, s) >= 0, expected)

    def test_training_geometry_inherits_best_ground_truth_state(self):
        truth = {'0001': [dict(points=[[0, 0], [10, 0], [10, 10], [0, 10]], state_target=1)]}
        near = dict(image_id='0001', points=[[1, 0], [10, 0], [10, 10], [1, 10]], state_target=0)
        far = dict(image_id='0001', points=[[30, 30], [40, 30], [40, 40], [30, 40]], state_target=0)
        labelled = ir_state._label_by_ground_truth([near, far], truth)
        self.assertEqual([r['state_target'] for r in labelled], [1])


class CheckpointTests(unittest.TestCase):
    def test_state_checkpoints_are_saved_through_a_partial_file(self):
        records = [dict(state_target=t, image_id=str(i), points=[[0, 0], [1, 0], [1, 1]])
                   for i, t in enumerate((1, 0, 0, 0))]

        def dying_save(obj, path, *args, **kwargs):
            Path(path).write_bytes(b'truncated')
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            ir_work = Path(tmp) / 'ir'
            ir_work.mkdir()
            patches = [mock.patch.object(ir_state, 'inner_assignment', return_value={'0001': 0}),
                       mock.patch.object(ir_state, '_train_records', return_value=records),
                       mock.patch.object(ir_state, '_geometry_records', return_value=[]),
                       mock.patch.object(ir_state, '_label_by_ground_truth', return_value=[]),
                       mock.patch.object(ir_state, 'SEEDS', (1,)),
                       mock.patch.object(ir_state, 'fit', side_effect=lambda r, s: (torch.nn.Linear(2, 2), 0.0))]
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            final = ir_work / 'state_1.pt'
            with mock.patch.object(torch, 'save', dying_save), self.assertRaises(KeyboardInterrupt):
                ir_state.train(Path(tmp), ir_work)
            self.assertFalse(final.exists())
            ir_state.train(Path(tmp), ir_work)
            self.assertTrue(final.is_file())
            self.assertEqual([p.name for p in final.parent.iterdir() if p.suffix == '.partial'], [])
            self.assertIn('model', torch.load(final, weights_only=False))


def tiny_palette():
    return palette.Palette(np.array([[0, 0, 0], [100, 0, 100], [200, 100, 0], [255, 255, 255]], float),
                           np.array([0, 85, 170, 255.0]), frames=1)


class TeacherTests(unittest.TestCase):
    # Frame 0 (records 0-3) stands for a gray frame, frame 1 (records 4-7) for a pseudo-colour one. Read as luma only
    # record 2 is confident; read as the palette index records 4-6 are too. Tracks: [0, 1] and [4, 5].

    def setUp(self):
        self.records = [dict(image_id=f'test_{i // 4:03}', instance_id=f'test_{i // 4:03}:IR:yolo26:{i % 4}',
                             score=0.9, points=[[1, 1], [9, 1], [9, 9], [1, 9]], image_path=f'frame{i // 4}.jpg')
                        for i in range(8)]
        self.passes = []
        self.fitted = tiny_palette()
        self.selection = dict(threshold=0.1, offset_distance=0, offset_size=0)

    def run_teacher(self, *, fit=True):
        def fake_probabilities(work, records):
            reading = palette.active()
            self.passes.append(reading)
            p = np.full((len(records), 3), 0.001)
            p[2] = 0.5
            if reading is not None:
                p[4:7] = 0.5
            return [tuple(row) for row in p]

        with patch.object(ir_state, '_geometry_records', return_value=self.records), \
                patch.object(ir_state, 'load_selection', return_value=self.selection), \
                patch.object(ir_state, 'teacher_probabilities', side_effect=fake_probabilities), \
                patch.object(common_tracks, 'module_tracks', return_value=[[0, 1], [4, 5]]), \
                patch.object(palette, 'frame_paths', return_value=['frame0.jpg', 'frame1.jpg']), \
                patch.object(palette.Palette, 'fit', return_value=self.fitted if fit else None) as fitting:
            teacher = ir_state.teacher_decisions(Path('view'), Path('work'), Path('geometry.jsonl'))
        return teacher, fitting

    LUMA_FLAGS = [False, False, True, False, False, False, False, False]
    PALETTE_FLAGS = [False, False, True, False, True, True, True, False]

    def test_the_budget_source_is_the_palette_teachers_count_and_the_decisions_stay_luma(self):
        teacher, fitting = self.run_teacher()
        self.assertEqual(self.passes, [None, self.fitted])
        fitting.assert_called_once()
        self.assertEqual(list(fitting.call_args.args[0]), ['frame0.jpg', 'frame1.jpg'])
        budget = teacher['adapted_budget']
        self.assertEqual((budget['source'], budget['flags'], budget['palette']),
                         ('palette_index', self.PALETTE_FLAGS, self.fitted.describe()))
        self.assertEqual(teacher['flags'], self.LUMA_FLAGS)
        self.assertEqual(teacher['records'], self.records)
        self.assertEqual(teacher['tracks'], [[0, 1], [4, 5]])
        self.assertEqual(teacher['selection'], self.selection)
        self.assertEqual(len(teacher['margins']), 8)

    def test_a_target_without_pseudo_colour_frames_has_no_palette_and_no_budget(self):
        teacher, _ = self.run_teacher(fit=False)
        self.assertEqual(self.passes, [None])
        self.assertIsNone(teacher['adapted_budget'])
        self.assertEqual(teacher['flags'], self.LUMA_FLAGS)

    def test_the_rows_carry_the_final_flags_the_teachers_probabilities_and_the_output_polygon(self):
        teacher, _ = self.run_teacher()
        final = [False, False, True, False, True, True, False, False]
        with patch.object(polygons, 'output_polygon', return_value=[[1, 1], [9, 1], [9, 9]]) as output:
            rows = ir_state.prediction_rows(teacher, final)
        self.assertEqual([r['label'] for r in rows], ['hotspot' if f else 'solar_panel' for f in final])
        self.assertEqual(rows[5]['state_probabilities'], [0.001] * 3)
        self.assertEqual(rows[4]['state_probabilities'], [0.001] * 3)
        self.assertEqual(rows[2]['state_probabilities'], [0.5] * 3)
        self.assertEqual(rows[0]['points'], [[1, 1], [9, 1], [9, 9]])
        output.assert_any_call(self.records[0], self.selection)
        self.assertEqual(set(rows[0]), {'image_id', 'modality', 'instance_id', 'score', 'points', 'reason', 'label',
                                        'state_probabilities', 'relative_score'})


if __name__ == '__main__':
    unittest.main()
