"""Tests of solarpanel.common.metrics: one-to-one matching, false positives and refusal of invalid instances."""
import math
import unittest

from solarpanel.common import metrics


def square(x, y, size=10):
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]


class MetricsTests(unittest.TestCase):

    def test_duplicate_prediction_is_a_false_positive(self):
        truth = [{'image_id': '0001', 'modality': 'IR', 'label': 'solar_panel', 'points': square(0, 0)}]
        predictions = [dict(truth[0], score=0.9), dict(truth[0], score=0.8)]
        group = metrics.evaluate_localization(
            predictions, truth, evaluation_groups=(('IR', 'solar_panel'),))['per_group']['IR/solar_panel']
        self.assertEqual((group['tp'], group['fp'], group['fn']), (1, 1, 0))

    def test_iou_below_threshold_is_not_matched(self):
        truth = [{'image_id': '0001', 'modality': 'IR', 'label': 'solar_panel', 'points': square(0, 0)}]
        predictions = [{'image_id': '0001', 'modality': 'IR', 'label': 'solar_panel', 'points': square(6, 0)}]
        group = metrics.evaluate_localization(
            predictions, truth, evaluation_groups=(('IR', 'solar_panel'),))['per_group']['IR/solar_panel']
        self.assertEqual((group['tp'], group['fp'], group['fn']), (0, 1, 1))

    def test_wrong_state_counts_in_both_groups(self):
        truth = [{'image_id': '0001', 'modality': 'IR', 'label': 'hotspot', 'points': square(0, 0), 'reason': 'x'}]
        predictions = [{'image_id': '0001', 'modality': 'IR', 'label': 'solar_panel', 'points': square(0, 0)}]
        result = metrics.evaluate_localization(
            predictions, truth, evaluation_groups=(('IR', 'solar_panel'), ('IR', 'hotspot')))
        self.assertEqual(result['per_group']['IR/hotspot']['fn'], 1)
        self.assertEqual(result['per_group']['IR/solar_panel']['fp'], 1)
        self.assertTrue(math.isclose(result['per_group']['IR/hotspot']['recall'], 0.0))

    def test_invalid_instances_are_refused_before_matching(self):
        row = {'image_id': '0001', 'modality': 'IR', 'label': 'solar_panel', 'points': square(0, 0)}
        for bad, message in ((dict(row, label='crack'), 'not allowed for modality IR'),
                             (dict(row, points=[[0, 0], [1, 1], [2, 2]] + [[3, 3]] * metrics.MAX_VERTICES), 'vertices'),
                             (dict(row, points=square(metrics.COORDINATE_ABS_LIMIT + 1, 0)), 'absolute limit')):
            with self.assertRaisesRegex(ValueError, message):
                metrics.evaluate_localization([bad], [row])

    def test_a_polygon_bounding_box_above_the_raster_limit_is_refused(self):
        row = {'image_id': '0001', 'modality': 'IR', 'label': 'solar_panel', 'points': square(0, 0, 6000)}
        with self.assertRaisesRegex(ValueError, 'Polygon raster would contain'):
            metrics.evaluate_localization([row], [row])


if __name__ == '__main__':
    unittest.main()
