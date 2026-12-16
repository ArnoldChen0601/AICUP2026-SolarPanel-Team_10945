"""Tests of solarpanel.submission (assembly, exact-duplicate removal, official check) and of polygons.output_ring."""
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from geometry import ridge_only
from solarpanel import submission
from solarpanel.geometry import polygons


def _view(tmp):
    view = Path(tmp)
    for modality in ('EO', 'IR'):
        for name in ('test_001.jpg', 'test_002.jpg'):
            path = view / 'test' / modality / 'image' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (8, 8)).save(path)
    return view


_RIDGE_ONLY = []


def setUpModule():
    # inner_edges takes its offsets from the ridge regression instead of the edge CNN, which needs trained networks.
    for patch in ridge_only.patches():
        patch.start()
        _RIDGE_ONLY.append(patch)


def tearDownModule():
    for patch in _RIDGE_ONLY:
        patch.stop()
    _RIDGE_ONLY.clear()


class SubmissionTests(unittest.TestCase):
    def test_every_image_is_listed_and_reasons_follow_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{'image_id': 'test_001', 'modality': 'IR', 'label': 'hotspot', 'reason': '局部過熱。',
                     'points': [[0, 0], [4, 0], [4, 4]]},
                    {'image_id': 'test_001', 'modality': 'EO', 'label': 'solar_panel', 'reason': None,
                     'points': [[0, 0], [4, 0], [4, 4]]}]
            result = submission.assemble(_view(tmp), rows)
        self.assertEqual(sorted(result), ['test/EO/image/test_001.jpg', 'test/EO/image/test_002.jpg',
                                          'test/IR/image/test_001.jpg', 'test/IR/image/test_002.jpg'])
        self.assertEqual(result['test/IR/image/test_001.jpg'][0]['reason'], '局部過熱。')
        self.assertNotIn('reason', result['test/EO/image/test_001.jpg'][0])
        self.assertEqual(result['test/EO/image/test_002.jpg'], [])

    def test_anomaly_without_reason_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{'image_id': 'test_002', 'modality': 'EO', 'label': 'crack', 'reason': ' ',
                     'points': [[0, 0], [4, 0], [4, 4]]}]
            with self.assertRaises(ValueError):
                submission.assemble(_view(tmp), rows)

    def test_long_polygons_are_simplified_to_at_most_100_vertices(self):
        circle = [[50 + 40 * math.cos(2 * math.pi * i / 300), 50 + 40 * math.sin(2 * math.pi * i / 300)]
                  for i in range(300)]
        points = polygons.output_ring(circle)
        self.assertLessEqual(len(points), 100)
        self.assertGreaterEqual(len(points), 3)

    def test_polygons_are_clipped_to_the_image_without_repeats(self):
        repeated = polygons.output_ring([[1, 1], [1, 1], [5, 1], [5, 5], [1, 1]], (8, 8))
        self.assertEqual(repeated, [[1.0, 1.0], [5.0, 1.0], [5.0, 5.0]])
        outside = polygons.output_ring([[-0.5, 1], [4, 1], [4, 9.5], [-0.5, 9.5]], (8, 8))
        self.assertEqual(outside, [[0.0, 1.0], [4.0, 1.0], [4.0, 8.0], [0.0, 8.0]])


class OfficialCheckTests(unittest.TestCase):
    def test_missing_checker_or_image_list_returns_one_and_writes_nothing(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            checker, images, out = Path(tmp) / 'make_submission.py', Path(tmp) / 'test_images.csv', Path(tmp) / 'out'
            out.mkdir()
            for have_checker, have_images in ((False, False), (True, False), (False, True)):
                checker.unlink(missing_ok=True)
                images.unlink(missing_ok=True)
                if have_checker:
                    checker.write_text('import sys; sys.exit(0)')
                if have_images:
                    images.write_text('filename\n')
                with patch.object(submission, 'OFFICIAL_CHECKER', checker), \
                        patch.object(submission, 'OFFICIAL_TEST_IMAGES', images):
                    self.assertEqual(submission.official_check(out / 's.json'), 1)
            self.assertEqual(list(out.iterdir()), [])

    def test_the_organizer_list_is_passed_to_the_checker(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            checker, images = Path(tmp) / 'make_submission.py', Path(tmp) / 'test_images.csv'
            checker.write_text('import sys; sys.exit(0)')
            images.write_text('filename\n')
            with patch.object(submission, 'OFFICIAL_CHECKER', checker), \
                    patch.object(submission, 'OFFICIAL_TEST_IMAGES', images), \
                    patch.object(submission.subprocess, 'run') as run:
                run.return_value.returncode = 0
                self.assertEqual(submission.official_check(Path(tmp) / 's.json'), 0)
            self.assertEqual(run.call_args.args[0][-2:], ['--test-images', str(images)])



UNIT = [[0, 0], [1, 0], [1, 1], [0, 1]]


class ExactDedupTests(unittest.TestCase):
    def test_identical_label_and_points_keep_the_first(self):
        a = dict(label='solar_panel', points=UNIT)
        s = {'k': [a, dict(label='solar_panel', points=[[0, 0], [1, 0], [1, 1], [0, 1]]),
                   dict(label='hotspot', points=UNIT, reason='r'),
                   dict(label='solar_panel', points=[[0, 0], [1, 0], [1, 1], [0, 2]])], 'j': [a]}
        out, rep = submission.dedup_exact(s)
        self.assertEqual(len(out['k']), 3)
        self.assertIs(out['k'][0], a)
        self.assertEqual([o['label'] for o in out['k']], ['solar_panel', 'hotspot', 'solar_panel'])
        self.assertIs(out['j'], s['j'])
        self.assertEqual(rep['removed'], 1)
        self.assertEqual(len(s['k']), 4)

    def test_no_duplicates_is_identity(self):
        s = {'k': [dict(label='solar_panel', points=UNIT)]}
        out, rep = submission.dedup_exact(s)
        self.assertEqual(out, s)
        self.assertEqual(rep['removed'], 0)


if __name__ == '__main__':
    unittest.main()
