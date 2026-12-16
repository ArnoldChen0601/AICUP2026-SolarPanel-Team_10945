from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

from solarpanel.geometry import yolo


class DetectorDataTests(unittest.TestCase):
    def test_raw_polygons_are_keyed_by_instance_id_across_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, instance in (('a.jsonl', 'x:EO:0'), ('b.jsonl', 'y:IR:3')):
                (Path(tmp) / name).write_text(
                    json.dumps({'instance_id': instance, 'points': [[0, 0], [2, 0], [2, 1]]}) + '\n')
            contours = yolo.raw_polygons(Path(tmp) / 'a.jsonl', Path(tmp) / 'b.jsonl')
        self.assertEqual(sorted(contours), ['x:EO:0', 'y:IR:3'])
        self.assertEqual(contours['x:EO:0'].shape, (3, 2))

    def test_yolo_labels_are_normalized_one_class_polygons(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = Path(tmp) / 'view'
            (view / 'train/IR/label').mkdir(parents=True)
            (view / 'train/IR/image').mkdir(parents=True)
            Image.new('RGB', (20, 10)).save(view / 'train/IR/image/train_0001.jpg')
            shapes = [{'label': 'hotspot', 'points': [[0, 0], [10, 0], [10, 5], [0, 5]]}]
            (view / 'train/IR/label/train_0001.json').write_text(
                json.dumps({'shapes': shapes, 'imageWidth': 20, 'imageHeight': 10}))
            yaml_path = yolo.prepare_yolo_dataset(view, Path(tmp) / 'adapter', 'IR')
            line = (Path(tmp) / 'adapter/labels/train/train_0001.txt').read_text().split()
            self.assertIn("val: images/train", yaml_path.read_text())
        self.assertEqual(line[0], '0')
        self.assertEqual([float(v) for v in line[1:]], [0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5])


class DeterministicDepthwiseTests(unittest.TestCase):
    def test_cpu_and_grad_free_calls_use_the_stock_convolution(self):
        import torch
        layer = torch.nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)
        x = torch.randn(2, 4, 8, 8)
        expected = layer(x)
        with yolo.deterministic_depthwise_convolutions():
            self.assertTrue(torch.equal(layer(x), expected))
        self.assertEqual(torch.nn.Conv2d._conv_forward.__name__, '_conv_forward')

    @unittest.skipUnless(__import__('torch').cuda.is_available(), 'needs a GPU')
    def test_depthwise_replacement_matches_stock_values_and_gradients_under_autocast(self):
        import torch
        torch.manual_seed(0)
        layer = torch.nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False).cuda()
        x = torch.randn(2, 16, 32, 32, device='cuda', requires_grad=True)

        def run():
            layer.zero_grad(set_to_none=True)
            x.grad = None
            with torch.autocast('cuda', dtype=torch.float16):
                y = layer(x)
            y.float().square().sum().backward()
            return y.detach().float(), x.grad.clone(), layer.weight.grad.clone()

        stock = run()
        with yolo.deterministic_depthwise_convolutions():
            first, second = run(), run()
        for a, b, c in zip(stock, first, second):
            self.assertEqual(b.dtype, a.dtype)
            self.assertTrue(torch.allclose(a, b, rtol=2e-2, atol=2e-2 * float(a.abs().max())))
            self.assertTrue(torch.equal(b, c))


def make_run(parent, epochs=3, marker=False, name='yolo26m-seg'):
    directory = Path(parent) / name
    (directory / 'weights').mkdir(parents=True)
    (directory / 'results.csv').write_text('epoch,time\n' + ''.join(f'{e},{e}.5\n' for e in range(1, epochs + 1)),
                                           encoding='utf-8')
    if marker:
        (directory / yolo.TRAIN_COMPLETE).write_text('{"seed": %d}' % yolo.SEED, encoding='utf-8')
    return directory


class GuardTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(yolo, 'EPOCHS', 3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def checkpoint(self, path):
        torch.save({'model': torch.zeros(1000)}, path)

    def test_a_truncated_zip_is_set_aside(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp)
            self.checkpoint(run / 'weights/last.pt')
            data = (run / 'weights/last.pt').read_bytes()
            (run / 'weights/last.pt').write_bytes(data[:len(data) // 2])
            with contextlib.redirect_stdout(io.StringIO()):
                moved = yolo.set_aside_unloadable(run, yolo.SEED)
            self.assertEqual(moved, Path(tmp).resolve() / 'yolo26m-seg.incomplete')
            self.assertFalse(run.exists())
            self.assertTrue(moved.is_dir())

    def test_an_empty_last_is_set_aside_and_a_missing_one_is_left_to_train_yolo(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp)
            (run / 'weights/last.pt').write_bytes(b'')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNotNone(yolo.set_aside_unloadable(run, yolo.SEED))
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp)
            self.assertIsNone(yolo.set_aside_unloadable(run, yolo.SEED))
            self.assertTrue(run.is_dir())

    def test_a_complete_zip_is_untouched_also_through_a_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp)
            self.checkpoint(Path(tmp) / 'stored.pt')
            (run / 'weights/last.pt').symlink_to(Path(tmp) / 'stored.pt')
            self.assertIsNone(yolo.set_aside_unloadable(run, yolo.SEED))
            self.assertTrue(run.is_dir())
            self.assertTrue(yolo.checkpoint_complete(run / 'weights/last.pt'))

    def test_a_dangling_symlink_a_marker_missing_epochs_a_draw_are_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp)
            (run / 'weights/last.pt').symlink_to(Path(tmp) / 'gone.pt')
            self.assertIsNone(yolo.set_aside_unloadable(run, yolo.SEED))
            self.assertTrue(run.is_dir())
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp, marker=True)
            (run / 'weights/last.pt').write_bytes(b'truncated')
            self.assertIsNone(yolo.set_aside_unloadable(run, yolo.SEED))
            self.assertTrue(run.is_dir())
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp, epochs=2)
            (run / 'weights/last.pt').write_bytes(b'truncated')
            self.assertIsNone(yolo.set_aside_unloadable(run, yolo.SEED))
            self.assertTrue(run.is_dir())
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(tmp)
            (run / 'weights/last.pt').write_bytes(b'truncated')
            self.assertIsNone(yolo.set_aside_unloadable(run, 20260921))
            self.assertTrue(run.is_dir())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(yolo.set_aside_unloadable(Path(tmp) / 'absent', yolo.SEED))

    def test_checkpoint_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            good, plain, other = Path(tmp) / 'a.pt', Path(tmp) / 'b.pt', Path(tmp) / 'c.pt'
            self.checkpoint(good)
            plain.write_bytes(b'x' * 10)
            with zipfile.ZipFile(other, 'w') as z:
                z.writestr('a/b.txt', 'x')
            self.assertTrue(yolo.checkpoint_complete(good))
            self.assertFalse(yolo.checkpoint_complete(plain))
            self.assertFalse(yolo.checkpoint_complete(other))
            self.assertFalse(yolo.checkpoint_complete(Path(tmp) / 'missing.pt'))


class WrapperTests(unittest.TestCase):
    def run_wrapper(self, *args, side_effect=None, **kwargs):
        calls = []

        def fake(command, **options):
            calls.append((command, options))
            if side_effect is not None:
                raise side_effect
            return subprocess.CompletedProcess(command, 0)
        with mock.patch.object(yolo.subprocess, 'run', side_effect=fake), \
                mock.patch('solarpanel.common.paths.configure_ultralytics_paths'), \
                mock.patch.dict(sys.modules, {'ultralytics': mock.MagicMock()}), \
                mock.patch.object(yolo, 'train_yolo') as train, mock.patch.object(yolo, 'predict_yolo') as predict, \
                mock.patch.object(yolo, 'run_job') as job:
            try:
                result = yolo.geometry_for_view(*args, **kwargs)
            finally:
                self.assertFalse(train.called or predict.called or job.called)
        return result, calls

    def test_the_command_and_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'PYTHONPATH': '/elsewhere'}):
            out = yolo.yolo_directory(Path(tmp), 'IR', 20260921)
            out.mkdir(parents=True)

            def make(command, **options):
                (out / 'test_predictions.jsonl').write_text('', encoding='utf-8')
                return subprocess.CompletedProcess(command, 0)
            with mock.patch.object(yolo.subprocess, 'run', side_effect=make) as run, \
                    mock.patch('solarpanel.common.paths.configure_ultralytics_paths') as configure, \
                    mock.patch.dict(sys.modules, {'ultralytics': mock.MagicMock()}):
                result = yolo.geometry_for_view(Path('v'), Path(tmp), 'IR', 'test', 20260921)
            self.assertEqual(result, out / 'test_predictions.jsonl')
            command, options = run.call_args.args[0], run.call_args.kwargs
            self.assertEqual(command, [sys.executable, '-B', '-c',
                                       'import sys; from solarpanel.geometry.yolo import main; main(sys.argv[1:])',
                                       'v', tmp, 'IR', 'test', '20260921'])
            self.assertTrue(options['check'])
            self.assertEqual(options['env']['PYTHONPATH'].split(os.pathsep), [str(yolo.PACKAGE_ROOT), '/elsewhere'])
            configure.assert_called_once_with()

    def test_existing_predictions_are_returned_without_a_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = yolo.yolo_directory(Path(tmp), 'EO')
            out.mkdir(parents=True)
            (out / 'test_predictions.jsonl').write_text('', encoding='utf-8')
            result, calls = self.run_wrapper(Path('v'), Path(tmp), 'EO')
            self.assertEqual(result, out / 'test_predictions.jsonl')
            self.assertEqual(calls, [])

    def test_a_failed_child_propagates_and_a_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_wrapper(Path('v'), Path(tmp), 'EO', side_effect=subprocess.CalledProcessError(1, 'x'))
            with self.assertRaises(FileNotFoundError):
                self.run_wrapper(Path('v'), Path(tmp), 'EO')  # the child "succeeds" and writes nothing

    def test_an_unloadable_run_is_set_aside_before_the_child(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(yolo, 'EPOCHS', 3):
            run = make_run(yolo.yolo_directory(Path(tmp), 'EO'))
            (run / 'weights/last.pt').write_bytes(b'cut')
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(FileNotFoundError):
                self.run_wrapper(Path('v'), Path(tmp), 'EO')
            self.assertFalse(run.exists())
            self.assertTrue(run.with_name('yolo26m-seg.incomplete').is_dir())


class ChildTests(unittest.TestCase):
    def test_main_runs_the_job_with_parsed_arguments(self):
        with mock.patch.object(yolo, 'run_job') as job:
            yolo.main(['v', 'w', 'IR', 'test', '20260921'])
        job.assert_called_once_with(Path('v'), Path('w'), 'IR', 'test', 20260921)

    def test_main_rejects_an_unknown_modality(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            yolo.main(['v', 'w', 'RGB', 'test', '1'])


def results_csv(directory, epochs):
    (Path(directory) / 'results.csv').write_text(
        'epoch,time,train/box_loss\n' + ''.join(f'{e},{10 * e}.5,0.{e}\n' for e in range(1, epochs + 1)),
        encoding='utf-8')


def run_dir(parent, epochs=None, weights=True, marker=False):
    directory = Path(parent) / 'yolo26m-seg'
    (directory / 'weights').mkdir(parents=True)
    if weights:
        (directory / 'weights/last.pt').write_bytes(b'checkpoint')
    if epochs is not None:
        results_csv(directory, epochs)
    if marker:  # a marker without a seed, which the reference seed accepts
        (directory / yolo.TRAIN_COMPLETE).write_text('{}', encoding='utf-8')
    return directory


class YoloCompletenessTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(yolo, 'EPOCHS', 3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_only_finished_runs_count_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(yolo.yolo_run_complete(Path(tmp) / 'missing'))
            cases = {'killed after 2 of 3 epochs': (run_dir(Path(tmp) / 'a', epochs=2), False),
                     'all epochs, no marker': (run_dir(Path(tmp) / 'b', epochs=3), True),
                     'marker': (run_dir(Path(tmp) / 'c', marker=True), True),
                     'marker but no weights': (run_dir(Path(tmp) / 'd', weights=False, marker=True), False),
                     'all epochs but no weights': (run_dir(Path(tmp) / 'e', epochs=3, weights=False), False),
                     'weights without any results': (run_dir(Path(tmp) / 'f'), False)}
            for name, (directory, expected) in cases.items():
                self.assertEqual(yolo.yolo_run_complete(directory), expected, name)

    def test_unreadable_results_count_zero_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = run_dir(Path(tmp))
            self.assertEqual(yolo.trained_epochs(directory), 0)
            for text in ('epoch,time\n', 'epoch,time\nnot-a-number,1\n'):
                (directory / 'results.csv').write_text(text, encoding='utf-8')
                self.assertEqual(yolo.trained_epochs(directory), 0)
            results_csv(directory, 5)
            self.assertEqual(yolo.trained_epochs(directory), 5)

    def test_set_aside_never_overwrites_an_earlier_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = []
            for i in range(3):
                directory = run_dir(tmp, epochs=i)
                (directory / 'weights/last.pt').write_bytes(f'run {i}'.encode())
                names.append(yolo.set_aside(directory).name)
                self.assertFalse(directory.exists())
            self.assertEqual(names,
                             ['yolo26m-seg.incomplete', 'yolo26m-seg.incomplete.1', 'yolo26m-seg.incomplete.2'])
            kept = [(Path(tmp) / n / 'weights/last.pt').read_bytes() for n in names]
            self.assertEqual(kept, [b'run 0', b'run 1', b'run 2'])


class TrainYoloResumeTests(unittest.TestCase):
    def setUp(self):
        self.trainings, self.patched = [], []
        outer = self

        class FakeYOLO:
            def __init__(self, weights):
                self.weights = weights

            def train(self, **kwargs):
                outer.trainings.append(kwargs)
                # the depthwise patch installs a function named ``forward``
                outer.patched.append(torch.nn.Conv2d._conv_forward.__name__ == 'forward')
                directory = Path(kwargs['project']) / kwargs['name']
                (directory / 'weights').mkdir(parents=True, exist_ok=True)
                (directory / 'weights/last.pt').write_bytes(b'trained')
                results_csv(directory, kwargs['epochs'])

        fake = types.ModuleType('ultralytics')
        fake.YOLO, fake.__version__ = FakeYOLO, yolo.YOLO_PACKAGE_VERSION
        for patcher in (mock.patch.dict(sys.modules, {'ultralytics': fake}), mock.patch.object(yolo, 'EPOCHS', 3),
                        mock.patch.object(yolo, 'configure_ultralytics_paths'),
                        mock.patch.object(yolo, 'file_sha256', return_value=yolo.YOLO_INIT_SHA256)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def train(self, directory):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            last = yolo.train_yolo(Path('dataset.yaml'), directory, 'IR')
        return last, out.getvalue()

    def test_fresh_training_writes_the_completion_marker_and_is_then_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve() / 'yolo26m-seg'
            last, _ = self.train(directory)
            self.assertEqual(last, directory / 'weights/last.pt')
            self.assertEqual(len(self.trainings), 1)
            self.assertTrue((directory / yolo.TRAIN_COMPLETE).is_file())
            self.assertFalse((directory / (yolo.TRAIN_COMPLETE + '.tmp')).exists())
            again, _ = self.train(directory)
            self.assertEqual(again, last)
            self.assertEqual(len(self.trainings), 1)

    def test_depthwise_convolution_patch_is_active_for_eo_training_only(self):
        original = torch.nn.Conv2d._conv_forward
        for modality in ('EO', 'IR'):
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                yolo.train_yolo(Path('dataset.yaml'), Path(tmp).resolve() / 'yolo26m-seg', modality)
        self.assertEqual(self.patched, [True, False])
        self.assertIs(torch.nn.Conv2d._conv_forward, original)

    def test_interrupted_run_is_moved_aside_and_trained_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            killed = run_dir(Path(tmp).resolve(), epochs=2)  # last.pt and 2 of the 3 (patched) EPOCHS
            (killed / 'weights/last.pt').write_bytes(b'half trained')
            last, output = self.train(killed)
            self.assertEqual(len(self.trainings), 1)
            self.assertEqual(last.read_bytes(), b'trained')
            self.assertEqual((Path(tmp) / 'yolo26m-seg.incomplete/weights/last.pt').read_bytes(), b'half trained')
            self.assertIn('2 of 3 epochs', output)
            self.assertIn('yolo26m-seg.incomplete', output)
            self.assertTrue(yolo.yolo_run_complete(killed))
            # interrupted again: the second set-aside takes the next free name
            (killed / yolo.TRAIN_COMPLETE).unlink()
            results_csv(killed, 1)
            self.train(killed)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             ['yolo26m-seg', 'yolo26m-seg.incomplete', 'yolo26m-seg.incomplete.1'])

    def test_directory_without_weights_is_replaced_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve() / 'yolo26m-seg'
            directory.mkdir()
            (directory / 'args.yaml').write_text('epochs: 3\n', encoding='utf-8')
            self.train(directory)
            self.assertEqual(len(self.trainings), 1)
            self.assertTrue((Path(tmp) / 'yolo26m-seg.incomplete/args.yaml').is_file())

    def test_older_finished_run_without_marker_is_reused_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            finished = run_dir(Path(tmp).resolve(), epochs=3)
            before = sorted(p.name for p in finished.iterdir())
            last, output = self.train(finished)
            self.assertEqual((last, self.trainings, output), (finished / 'weights/last.pt', [], ''))
            self.assertEqual(sorted(p.name for p in finished.iterdir()), before)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ['yolo26m-seg'])


if __name__ == '__main__':
    unittest.main()
