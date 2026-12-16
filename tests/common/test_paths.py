"""Tests of solarpanel.common.paths: offline Ultralytics set-up, ultralytics import boundary, BERT path check."""
import importlib.abc
import importlib.machinery
import os
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

from solarpanel.common import paths

ROOT = Path(__file__).resolve().parents[2]


class StandInUltralytics(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stand-in ``ultralytics`` modules; records YOLO_OFFLINE and YOLO_CONFIG_DIR at the first import."""

    def __init__(self, config, online):
        self.environment = None
        self.settings = types.SimpleNamespace(updates=[], update=lambda values: self.settings.updates.append(values))
        self.modules = {'ultralytics': types.ModuleType('ultralytics'),
                        'ultralytics.utils': types.ModuleType('ultralytics.utils')}
        self.modules['ultralytics.utils'].__dict__.update(ONLINE=online, SETTINGS=self.settings, USER_CONFIG_DIR=config,
                                                          WEIGHTS_DIR=None, RUNS_DIR=None)

    def find_spec(self, name, path=None, target=None):
        if name not in self.modules:
            return None
        if self.environment is None:
            self.environment = {k: os.environ.get(k) for k in ('YOLO_OFFLINE', 'YOLO_CONFIG_DIR')}
        return importlib.machinery.ModuleSpec(name, self, is_package=name == 'ultralytics')

    def create_module(self, spec):
        return self.modules[spec.name]

    def exec_module(self, module):
        pass


class OfflineUltralyticsTests(unittest.TestCase):
    def configure(self, tmp, online=False, font=None):
        outputs, weights, config = Path(tmp) / 'outputs', Path(tmp) / 'weights', Path(tmp) / 'config/Ultralytics'
        weights.mkdir()
        config.mkdir(parents=True)
        (weights / 'yolo26n.pt').write_bytes(b'amp check weights')
        if font is not None:
            (config / 'Arial.ttf').write_bytes(font)
        finder = StandInUltralytics(config, online)
        without_ultralytics = {k: v for k, v in sys.modules.items()
                               if k != 'ultralytics' and not k.startswith('ultralytics.')}
        with mock.patch.dict(sys.modules, without_ultralytics, clear=True), \
                mock.patch.object(sys, 'meta_path', [finder, *sys.meta_path]), \
                mock.patch.dict(os.environ, {'YOLO_OFFLINE': '0'}), \
                mock.patch.object(paths, 'CACHE_ROOT', outputs / 'cache'), \
                mock.patch.object(paths, 'OUTPUT_ROOT', outputs), \
                mock.patch.object(paths, 'PRETRAINED_ROOT', weights), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            paths.configure_ultralytics_paths()
        return finder, config, weights, outputs, caught

    def test_offline_before_the_import_no_sync_local_directories_and_a_font_stand_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            finder, config, weights, outputs, caught = self.configure(tmp)
            self.assertEqual(finder.environment,
                             {'YOLO_OFFLINE': '1', 'YOLO_CONFIG_DIR': str(outputs / 'cache/ultralytics/settings')})
            update = finder.settings.updates[-1]
            self.assertIs(update['sync'], False)
            self.assertEqual((update['weights_dir'], update['runs_dir']), (str(weights), str(outputs / 'ultralytics')))
            self.assertEqual(finder.modules['ultralytics.utils'].WEIGHTS_DIR, weights)
            font = config / 'Arial.ttf'
            # a real TrueType font (sfnt version 0x00010000), so Ultralytics never fetches Arial.ttf
            self.assertGreater(font.stat().st_size, 100_000)
            self.assertEqual(font.read_bytes()[:4], b'\x00\x01\x00\x00')
            self.assertEqual(caught, [])

    def test_an_existing_font_is_kept_and_a_late_configuration_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, config, _, _, caught = self.configure(tmp, online=True, font=b'my own font')
            self.assertEqual((config / 'Arial.ttf').read_bytes(), b'my own font')
            self.assertTrue(any('imported before' in str(w.message) for w in caught))

    def test_importing_the_package_never_imports_ultralytics(self):
        code = ('import sys, solarpanel.pipeline, solarpanel.submission, solarpanel.geometry.yolo, '
                'solarpanel.eo.state, solarpanel.ir.state, solarpanel.ir.cotrain, solarpanel.reasons, '
                'solarpanel.eo.crack_recall, solarpanel.common.paths; '
                'sys.exit("ultralytics" in sys.modules)')
        done = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


class BertScorerTests(unittest.TestCase):
    def test_a_weights_path_containing_t5_is_refused(self):
        bert = Path('/data/art5/bert-base-chinese')  # "t5" inside a directory name
        with mock.patch.object(paths, 'BERT_DIR', bert):
            for check in (paths.check_bert_dir, paths.make_bert_scorer):
                with self.assertRaises(SystemExit) as caught:
                    check()
                self.assertIn('"t5"', str(caught.exception))
        with mock.patch.object(paths, 'BERT_DIR', Path('/data/art/bert-base-chinese')):
            paths.check_bert_dir()


if __name__ == '__main__':
    unittest.main()
