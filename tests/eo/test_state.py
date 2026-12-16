"""Tests of solarpanel.eo.state: atomic checkpoint saving, and the rows that ``apply`` drops and relabels."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from solarpanel.common import tracks as common_tracks
from solarpanel.eo import state as eo_state
from solarpanel.geometry import polygons, yolo

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


class CheckpointTests(unittest.TestCase):
    def test_state_checkpoints_are_saved_through_a_partial_file(self):
        # the prior offset needs both states among the records
        records = [dict(state_target=t, image_id=str(i), points=[[0, 0], [1, 0], [1, 1]])
                   for i, t in enumerate((1, 0, 0, 0))]

        def dying_save(obj, path, *args, **kwargs):
            Path(path).write_bytes(b'truncated')
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'eo_state/1.pt'
            patches = [mock.patch.object(eo_state, 'seed_everything'),
                       mock.patch.object(eo_state, '_attention_settings'),
                       mock.patch.object(eo_state, 'state_records', return_value=records),
                       mock.patch.object(eo_state, 'build_encoder', return_value=torch.nn.Linear(2, 2)),
                       mock.patch.object(eo_state, 'BalancedStateBatchSampler'),
                       mock.patch.object(eo_state, 'MaskedCropDataset'),
                       mock.patch.object(eo_state, 'DataLoader'),
                       mock.patch.object(eo_state, 'train_state_model', return_value=[])]
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            with mock.patch.object(torch, 'save', dying_save), self.assertRaises(KeyboardInterrupt):
                eo_state.train(Path(tmp), output, 1)
            self.assertFalse(output.exists())
            eo_state.train(Path(tmp), output, 1)
            self.assertTrue(output.is_file())
            self.assertEqual([p.name for p in output.parent.iterdir() if p.suffix == '.partial'], [])
            self.assertIn('model', torch.load(output, weights_only=False))


class ApplyTests(unittest.TestCase):
    def test_unfamiliar_detections_leave_the_rows_and_withdrawn_cracks_become_solar_panel(self):
        rows = [dict(image_id='1', instance_id=f'1:EO:yolo26:{i}', score=0.9 - i / 10, points=SQUARE) for i in range(3)]
        seen = {}

        def veto(view, records, labels, probabilities, tracks, cache_dir):
            seen.update(records=[r['instance_id'] for r in records], labels=list(labels),
                        probabilities=list(probabilities), tracks=tracks, cache_dir=cache_dir)
            # index 0 of the kept records: detection 1, since detection 0 is dropped as unfamiliar
            return {0}, {'withdrawn': 1}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(yolo, 'instances', return_value=rows) as instances, \
                mock.patch.object(eo_state, 'image_path',
                                  side_effect=lambda directory, scene: f'{directory}/{scene}.jpg'), \
                mock.patch.object(eo_state, 'probabilities', return_value=[[0.9], [0.8], [0.1]]), \
                mock.patch.object(common_tracks, 'module_tracks', return_value=[[0, 1, 2]]), \
                mock.patch.object(eo_state, 'track_consistent', return_value=['crack', 'crack', 'solar_panel']), \
                mock.patch.object(eo_state, 'unfamiliar_cracks', return_value=({0}, {'dropped': 1})), \
                mock.patch.object(eo_state, 'crack_type_veto', side_effect=veto), \
                mock.patch.object(polygons, 'image_size', return_value=(100, 100)):
            out = eo_state.apply(Path('view'), Path(tmp), Path('geometry.jsonl'), [Path('a.pt')])
            self.assertEqual(json.loads((Path(tmp) / 'eo_unfamiliar.json').read_text(encoding='utf-8')),
                             {'dropped': 1})
            self.assertEqual(json.loads((Path(tmp) / 'eo_crack_type.json').read_text(encoding='utf-8')),
                             {'withdrawn': 1})
        instances.assert_called_once_with(Path('geometry.jsonl'), 'EO')
        self.assertEqual(seen['records'], ['1:EO:yolo26:1', '1:EO:yolo26:2'])
        self.assertEqual((seen['labels'], seen['probabilities'], seen['tracks']),
                         (['crack', 'solar_panel'], [[0.8], [0.1]], [[0, 1]]))
        self.assertEqual(seen['cache_dir'], Path(tmp))
        self.assertEqual([(r['instance_id'], r['label'], r['state_probabilities']) for r in out],
                         [('1:EO:yolo26:1', 'solar_panel', [0.8]), ('1:EO:yolo26:2', 'solar_panel', [0.1])])
        self.assertEqual(set(out[0]), {'image_id', 'modality', 'instance_id', 'score', 'points', 'reason', 'label',
                                       'state_probabilities'})


if __name__ == '__main__':
    unittest.main()
