"""Tests of solarpanel.common.data: ground-truth rows, polygon IoU, grouped folds, atomic writes and luma."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from solarpanel.common.data import ground_truth_instances, luma, polygon_iou, write_jsonl, write_text_atomic
from solarpanel.common.data import grouped_folds, inner_assignment, train_rows
from solarpanel.common.paths import FOLDS_CSV


class DataTests(unittest.TestCase):
    def test_polygon_iou_is_symmetric_and_bounded(self):
        a = [[0, 0], [10, 0], [10, 10], [0, 10]]
        b = [[5, 0], [15, 0], [15, 10], [5, 10]]
        self.assertEqual(polygon_iou(a, a), 1.0)
        self.assertEqual(polygon_iou(a, b), polygon_iou(b, a))
        self.assertTrue(0.0 < polygon_iou(a, b) < 1.0)
        self.assertEqual(polygon_iou(a, [[50, 50], [60, 50], [60, 60]]), 0.0)

    def test_ground_truth_rows_keep_order_and_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = Path(tmp) / 'test/IR/label/train_0007.json'
            label.parent.mkdir(parents=True)
            shapes = [{'label': 'solar_panel', 'points': [[0, 0], [4, 0], [4, 4]]},
                      {'label': 'hotspot', 'points': [[5, 5], [9, 5], [9, 9]], 'reason': 'r'}]
            label.write_text(json.dumps({'shapes': shapes, 'imageWidth': 10, 'imageHeight': 10}))
            rows = ground_truth_instances(Path(tmp), 'test', 'IR')
        self.assertEqual([r['instance_id'] for r in rows], ['0007:IR:gt:0', '0007:IR:gt:1'])
        self.assertEqual(rows[1]['reason'], 'r')


class FoldTests(unittest.TestCase):
    def _rows(self):
        rows = []
        for i in range(40):
            component = f'C{i // 2:03d}'
            rows.append({'scene_id': f'{i:04d}', 'component_id': component,
                         'anomaly_stratum': ['none', 'eo', 'ir'][i % 3], 'eo_crack': str(i % 2),
                         'ir_hotspot': '1' if i % 3 == 0 else '0'})
        return rows

    def test_grouped_folds_are_deterministic_and_never_split_components(self):
        rows = self._rows()
        first, second = grouped_folds(rows, 5), grouped_folds(rows, 5)
        self.assertEqual(first.tolist(), second.tolist())
        by_component = {}
        for row, fold in zip(rows, first):
            by_component.setdefault(row['component_id'], set()).add(int(fold))
        self.assertTrue(all(len(folds) == 1 for folds in by_component.values()))

    def test_inner_assignment_without_manifest_uses_folds_csv_as_all_train(self):
        with open(FOLDS_CSV, newline='', encoding='utf-8') as handle:
            rows = [dict(r, split='train') for r in csv.DictReader(handle)]
        expected = {r['scene_id'].zfill(4): int(f)
                    for r, f in zip(rows, grouped_folds(rows, fold_count=3, seed=20260927))}
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(inner_assignment(Path(tmp), 3), expected)
            self.assertEqual(train_rows(Path(tmp)), rows)
            with open(Path(tmp) / 'manifest.csv', 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self.assertEqual(train_rows(Path(tmp)), rows)
            self.assertEqual(inner_assignment(Path(tmp), 3), expected)


class AtomicWriteTests(unittest.TestCase):
    def test_text_is_replaced_whole_and_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sub/cache.json'
            write_text_atomic(path, '{"a": "\u592a\u967d"}')
            write_text_atomic(path, '{"b": 1}')
            self.assertEqual(path.read_text(encoding='utf-8'), '{"b": 1}')
            write_jsonl(Path(tmp) / 'rows.jsonl', [{'x': '\u6a21\u7d44'}])
            self.assertEqual((Path(tmp) / 'rows.jsonl').read_text(encoding='utf-8'), '{"x": "\u6a21\u7d44"}\n')
            self.assertEqual(sorted(p.name for p in Path(tmp).rglob('*') if p.is_file()), ['cache.json', 'rows.jsonl'])

    def test_a_write_that_dies_midway_leaves_the_old_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'selection.json'
            write_text_atomic(path, 'old')
            with mock.patch.object(Path, 'replace', side_effect=KeyboardInterrupt), \
                    self.assertRaises(KeyboardInterrupt):
                write_text_atomic(path, 'new')
            self.assertEqual(path.read_text(encoding='utf-8'), 'old')


class LumaTests(unittest.TestCase):
    def test_luma_matches_pil_and_is_identity_on_gray_images(self):
        rng = np.random.default_rng(0)
        colour = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(luma(colour), np.asarray(Image.fromarray(colour).convert('L'))))
        gray = np.repeat(rng.integers(0, 256, (16, 16, 1), dtype=np.uint8), 3, axis=2)
        self.assertTrue(np.array_equal(luma(gray), gray[..., 0]))


if __name__ == '__main__':
    unittest.main()
