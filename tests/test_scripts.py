"""Tests of the scripts in scripts/ and the data locations."""
import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from solarpanel.common import paths

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_data_paths(script, root: Path) -> dict:
    official = root / 'inputs/official'
    layout = dict(OFFICIAL_ZIP=official / '9_16_train_set.zip',
                 OFFICIAL_TESTING_ZIP=official / '9_30_test_set.zip',
                 SUPPLEMENT_ZIP=official / 'supplement.zip',
                 EVALUATION_KIT_ZIP=official / 'evaluation_kit.zip',
                 TRAINING_SET_ROOT=official / '9_16_train_set', TRAINING_IMAGES_ROOT=official / '9_16_train_set/train',
                 TESTING_SET_ROOT=official / '9_30_test_set',
                 SUPPLEMENT_ROOT=official / 'SolarDefectDataset_supplement',
                 EVALUATION_KIT_ROOT=official / 'evaluation_kit', FULL_VIEW_ROOT=root / 'inputs/view')
    official.mkdir(parents=True, exist_ok=True)
    return layout


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        self.script = load_script('prepare_data')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = prepare_data_paths(self.script, Path(self.tmp.name))
        for name, value in self.paths.items():
            patcher = patch.object(self.script, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(self.script, 'require_folds_csv')
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_missing_training_zip_stops_with_the_expected_path(self):
        with self.assertRaises(SystemExit) as caught:
            self.script.prepare_official()
        message = str(caught.exception)
        self.assertIn(str(self.paths['OFFICIAL_ZIP']), message)
        self.assertIn('docs/reproduction.md', message)
        self.assertFalse(self.paths['TRAINING_SET_ROOT'].exists())

    def test_missing_testing_zip_stops_with_the_expected_path(self):
        self.paths['TRAINING_IMAGES_ROOT'].mkdir(parents=True)
        with self.assertRaises(SystemExit) as caught:
            self.script.prepare_official()
        self.assertIn(str(self.paths['OFFICIAL_TESTING_ZIP']), str(caught.exception))
        self.assertIn('docs/reproduction.md', str(caught.exception))

    def test_missing_evaluation_kit_stops_with_the_expected_path(self):
        with self.assertRaises(SystemExit) as caught:
            self.script.prepare_evaluation_kit()
        self.assertIn(str(self.paths['EVALUATION_KIT_ZIP']), str(caught.exception))
        self.assertIn('docs/reproduction.md', str(caught.exception))
        self.assertFalse(self.paths['FULL_VIEW_ROOT'].exists())

    def test_training_zip_is_unzipped_as_shipped_under_its_own_folder_name(self):
        with zipfile.ZipFile(self.paths['OFFICIAL_ZIP'], 'w') as archive:
            for name in ('make_submission.py', 'sample_submission.json', 'train/EO/image/train_0001.jpg'):
                archive.writestr(f'9_16_train_set/{name}', b'x')
        with contextlib.redirect_stdout(io.StringIO()):
            self.script.sync_archive(self.paths['OFFICIAL_ZIP'], '9_16_train_set/', self.paths['TRAINING_SET_ROOT'], 3)
        self.assertEqual(sorted(str(p.relative_to(self.paths['TRAINING_SET_ROOT']))
                                for p in self.paths['TRAINING_SET_ROOT'].rglob('*') if p.is_file()),
                         ['make_submission.py', 'sample_submission.json', 'train/EO/image/train_0001.jpg'])

    def test_no_warning_when_the_test_images_are_already_there(self):
        (self.paths['TESTING_SET_ROOT'] / 'test').mkdir(parents=True)
        self.paths['TRAINING_IMAGES_ROOT'].mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.script.prepare_official()
        self.assertEqual(out.getvalue(), '')

    def make_targets(self):
        for name in ('TRAINING_IMAGES_ROOT', 'SUPPLEMENT_ROOT'):
            self.paths[name].mkdir(parents=True)
        (self.paths['TESTING_SET_ROOT'] / 'test').mkdir(parents=True)

    def test_full_view_gets_three_relative_links_and_a_second_run_changes_nothing(self):
        self.make_targets()
        with contextlib.redirect_stdout(io.StringIO()) as first:
            self.script.link_full_view()
        view = self.paths['FULL_VIEW_ROOT']
        self.assertEqual(sorted(p.name for p in view.iterdir()), ['supplement', 'test', 'train'])
        self.assertEqual(os.readlink(view / 'train'), '../official/9_16_train_set/train')
        self.assertEqual(os.readlink(view / 'test'), '../official/9_30_test_set/test')
        self.assertEqual(os.readlink(view / 'supplement'), '../official/SolarDefectDataset_supplement')
        self.assertTrue((view / 'train').is_dir())
        self.assertIn('linked', first.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as second:
            self.script.link_full_view()
        self.assertEqual(second.getvalue(), '')

    def test_full_view_replaces_a_link_with_another_target(self):
        self.make_targets()
        self.paths['FULL_VIEW_ROOT'].mkdir(parents=True)
        os.symlink('/nonexistent', self.paths['FULL_VIEW_ROOT'] / 'train')
        with contextlib.redirect_stdout(io.StringIO()):
            self.script.link_full_view()
        self.assertEqual(os.readlink(self.paths['FULL_VIEW_ROOT'] / 'train'), '../official/9_16_train_set/train')

    def test_full_view_refuses_a_real_directory_in_place_of_a_link(self):
        self.make_targets()
        (self.paths['FULL_VIEW_ROOT'] / 'train').mkdir(parents=True)
        with self.assertRaises(SystemExit) as caught:
            self.script.link_full_view()
        self.assertIn(str(self.paths['FULL_VIEW_ROOT'] / 'train'), str(caught.exception))
        self.assertFalse((self.paths['FULL_VIEW_ROOT'] / 'train').is_symlink())


class PrepareSupplementTests(unittest.TestCase):
    def setUp(self):
        self.script = load_script('prepare_data')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = prepare_data_paths(self.script, Path(self.tmp.name))
        for name, value in self.paths.items():
            patcher = patch.object(self.script, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_zips(self, groups=b'component_id,group\nC001,1\n'):
        with zipfile.ZipFile(self.paths['SUPPLEMENT_ZIP'], 'w') as archive:
            archive.writestr('SolarDefectDataset_supplement/train_groups.csv', groups)
            archive.writestr('SolarDefectDataset_supplement/README.md', b'readme')
        with zipfile.ZipFile(self.paths['EVALUATION_KIT_ZIP'], 'w') as archive:
            for name in ('README.md', 'make_submission.py', 'test_images.csv', 'sample_submission.json'):
                archive.writestr(f'author-kit_1012/{name}', name.encode())

    def run_quietly(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.script.prepare_supplement()
            self.script.prepare_evaluation_kit()
            self.script.link_full_view()
            self.script.require_train_groups()
        return out.getvalue()

    def test_archives_are_extracted_without_their_top_level_folder(self):
        self.write_zips()
        self.run_quietly()
        self.assertEqual((self.paths['SUPPLEMENT_ROOT'] / 'train_groups.csv').read_bytes(),
                         b'component_id,group\nC001,1\n')
        self.assertTrue((self.paths['SUPPLEMENT_ROOT'] / 'README.md').is_file())
        self.assertEqual(sorted(p.name for p in self.paths['EVALUATION_KIT_ROOT'].iterdir()),
                         ['README.md', 'make_submission.py', 'sample_submission.json', 'test_images.csv'])

    def test_rerun_leaves_identical_files_untouched(self):
        self.write_zips()
        self.run_quietly()
        target = self.paths['SUPPLEMENT_ROOT'] / 'train_groups.csv'
        os.utime(target, (1_000_000, 1_000_000))
        text = self.run_quietly()
        self.assertEqual(target.stat().st_mtime, 1_000_000)
        self.assertNotIn('WARNING', text)
        self.assertIn('0 written', text)

    def test_differing_file_is_replaced_and_reported(self):
        self.write_zips()
        target = self.paths['SUPPLEMENT_ROOT'] / 'train_groups.csv'
        target.parent.mkdir(parents=True)
        target.write_bytes(b'stale')
        text = self.run_quietly()
        self.assertIn('WARNING', text)
        self.assertEqual(target.read_bytes(), b'component_id,group\nC001,1\n')

    def test_existing_files_without_archives_pass(self):
        self.paths['EVALUATION_KIT_ROOT'].mkdir(parents=True)
        target = self.paths['SUPPLEMENT_ROOT'] / 'train_groups.csv'
        target.parent.mkdir(parents=True)
        target.write_bytes(b'x')
        self.run_quietly()
        self.assertEqual(target.read_bytes(), b'x')

    def test_missing_train_groups_stops_with_the_expected_path(self):
        self.paths['EVALUATION_KIT_ROOT'].mkdir(parents=True)
        with self.assertRaises(SystemExit) as caught:
            self.run_quietly()
        message = str(caught.exception)
        self.assertIn(str(self.paths['SUPPLEMENT_ROOT'] / 'train_groups.csv'), message)
        self.assertIn(str(self.paths['SUPPLEMENT_ZIP']), message)
        self.assertIn('gray IR local-peak rule', message)

    def test_unsafe_member_is_rejected(self):
        with zipfile.ZipFile(self.paths['SUPPLEMENT_ZIP'], 'w') as archive:
            archive.writestr('SolarDefectDataset_supplement/../evil.csv', b'x')
            archive.writestr('SolarDefectDataset_supplement/train_groups.csv', b'x')
        with self.assertRaises(ValueError):
            self.run_quietly()
        self.assertFalse((self.paths['SUPPLEMENT_ROOT'].parent / 'evil.csv').exists())


class Server:
    """Local HTTP server answering request i with ``plan[i]``, the last entry repeating."""

    def __init__(self, plan):
        self.plan, self.hits = list(plan), 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                step = outer.plan[min(outer.hits, len(outer.plan) - 1)]
                outer.hits += 1
                kind, body = step if isinstance(step, tuple) else (step, b'')
                if kind == 'stall':
                    threading.Event().wait(1.0)
                if isinstance(kind, int):
                    self.send_error(kind)
                    return
                self.send_response(200)
                self.send_header('Content-Length', str(len(body) + (50 if kind == 'short' else 0)))
                self.end_headers()
                self.wfile.write(body)

        class Quiet(http.server.ThreadingHTTPServer):
            def handle_error(self, request, client_address):  # the timeout test's client drops the connection
                pass

        self.server = Quiet(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}/file'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class DownloadWeightsTests(unittest.TestCase):
    BODY = b'weights' * 1000

    def setUp(self):
        self.script = load_script('download_weights')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sleeps = []
        patcher = patch.object(self.script.time, 'sleep', side_effect=self.sleeps.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fetch(self, plan, expected=None, timeout=None):
        server = Server(plan)
        self.addCleanup(server.close)
        digest = expected or hashlib.sha256(self.BODY).hexdigest()
        with patch.object(self.script, 'TIMEOUT', timeout or self.script.TIMEOUT), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                self.script.fetch('dir/file.bin', server.url, digest, self.root)
                error = None
            except SystemExit as exit_:
                error = str(exit_)
        return server, error, out.getvalue()

    def leftovers(self):
        return sorted(p.name for p in (self.root / 'dir').iterdir() if p.name != 'file.bin')

    def test_timeout_and_retry_settings(self):
        self.assertEqual((self.script.TIMEOUT, self.script.RETRIES), (60, 3))

    def test_a_truncated_download_is_retried_and_the_file_is_complete(self):
        server, error, output = self.fetch([('short', self.BODY[:300]), ('ok', self.BODY)])
        self.assertIsNone(error)
        self.assertEqual(server.hits, 2)
        self.assertEqual((self.root / 'dir/file.bin').read_bytes(), self.BODY)
        self.assertEqual(self.sleeps, [5])
        self.assertIn('retry', output)
        self.assertIn('incomplete download', output)
        self.assertEqual(self.leftovers(), [])

    def test_server_errors_are_retried_three_times_with_growing_waits_then_reported(self):
        server, error, _ = self.fetch([503])
        self.assertEqual(server.hits, 4)
        self.assertEqual(self.sleeps, [5, 10, 20])
        self.assertIn('failed', error)
        self.assertIn('503', error)
        self.assertFalse((self.root / 'dir/file.bin').exists())
        self.assertEqual(self.leftovers(), [])

    def test_a_missing_file_is_not_retried(self):
        server, error, _ = self.fetch([404])
        self.assertEqual((server.hits, self.sleeps), (1, []))
        self.assertIn('404', error)
        self.assertEqual(self.leftovers(), [])

    def test_a_stalled_connection_times_out_and_is_retried(self):
        server, error, _ = self.fetch([('stall', self.BODY), ('ok', self.BODY)], timeout=0.3)
        self.assertIsNone(error)
        self.assertEqual(server.hits, 2)
        self.assertEqual((self.root / 'dir/file.bin').read_bytes(), self.BODY)

    def test_checksum_mismatch_is_final_and_leaves_nothing_behind(self):
        server, error, _ = self.fetch([('ok', self.BODY)], expected='0' * 64)
        self.assertEqual((server.hits, self.sleeps), (1, []))
        self.assertIn('Checksum mismatch', error)
        self.assertFalse((self.root / 'dir/file.bin').exists())
        self.assertEqual(self.leftovers(), [])

    def test_a_valid_file_is_skipped_without_any_request(self):
        (self.root / 'dir').mkdir()
        (self.root / 'dir/file.bin').write_bytes(self.BODY)
        server, error, output = self.fetch([500])
        self.assertEqual((server.hits, error), (0, None))
        self.assertIn('ok', output)


class ScriptEntryTests(unittest.TestCase):
    @staticmethod
    def listing():
        return {str(p.relative_to(ROOT)): p.stat().st_mtime_ns
                for p in (ROOT, ROOT / 'inputs', ROOT / 'inputs/official', ROOT / 'inputs/pretrained', ROOT / 'outputs')
                if p.exists()}

    def test_help_prints_the_usage_and_writes_nothing(self):
        for name in ('prepare_data', 'download_weights', 'fit_hotspot_local_peak'):
            before = self.listing()
            with tempfile.TemporaryDirectory() as tmp:
                done = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts' / f'{name}.py'), '--help'],
                                      cwd=tmp, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn('usage:', done.stdout, name)
                self.assertEqual(list(Path(tmp).iterdir()), [], name)
            self.assertEqual(self.listing(), before, name)

    def test_the_hotspot_refit_is_compared_with_the_shipped_model_and_written_only_on_request(self):
        script = load_script('fit_hotspot_local_peak')
        shipped = script.H.ASSET
        stored = json.loads(shipped.read_text(encoding='utf-8'))

        def shifted(key, step):
            model = json.loads(json.dumps(stored))
            (model[key][0] if key == 'coef' else model[key])[0] += step
            return model

        cases = ([(stored, 0), (shifted('intercept', 5e-10), 0)]
                 + [(shifted(key, 2e-9), 1) for key in ('mean', 'scale', 'coef', 'intercept')])
        before = (sorted(os.listdir(shipped.parent)), shipped.stat().st_mtime_ns)
        cwd = os.getcwd()
        for model, code in cases:
            for output in (True, False):
                with tempfile.TemporaryDirectory() as tmp:
                    os.chdir(tmp)
                    try:
                        argv = ['fit_hotspot_local_peak.py'] + (['--output', 'refit.json'] if output else [])
                        with patch.object(script, 'fit', return_value=model), patch.object(sys, 'argv', argv), \
                                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as done:
                            script.main()
                        self.assertEqual(done.exception.code, code)
                        self.assertEqual(os.listdir(tmp), ['refit.json'] if output else [])
                        if output and model is stored:
                            self.assertEqual(Path(tmp, 'refit.json').read_bytes(), shipped.read_bytes())
                    finally:
                        os.chdir(cwd)
        with patch.object(script, 'fit') as fit, \
                patch.object(sys, 'argv', ['fit_hotspot_local_peak.py', '--output', str(shipped)]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as done:
            script.main()
        self.assertEqual(done.exception.code, 2)
        fit.assert_not_called()
        self.assertEqual((sorted(os.listdir(shipped.parent)), shipped.stat().st_mtime_ns), before)

    def test_the_weight_list_is_relative_to_the_weights_folder(self):
        script = load_script('download_weights')
        names = [relative for relative, _, _ in script.REQUIRED]
        self.assertEqual(len(names), 11)
        self.assertEqual(len(set(names)), 11)
        self.assertFalse([n for n in names if n.startswith('pretrained') or n.startswith('/')])
        for needed in ('yolo26m-seg.pt', 'yolo26n.pt', 'torchvision/checkpoints/resnet50-11ad3fa6.pth'):
            self.assertIn(needed, names)
        self.assertEqual({n.split('/')[0] for n in names if '/' in n},
                         {'torchvision', 'dinov2-small-ed25f3a', 'bert-base-chinese'})
        self.assertEqual(script.PRETRAINED_ROOT, paths.PRETRAINED_ROOT)
        self.assertEqual(paths.YOLO_INIT, paths.PRETRAINED_ROOT / names[0])

    def test_download_weights_fetches_every_listed_file_and_names_the_folder(self):
        script = load_script('download_weights')
        with tempfile.TemporaryDirectory() as tmp, patch.object(script, 'PRETRAINED_ROOT', Path(tmp)), \
                patch.object(script, 'fetch') as fetch, patch.object(sys, 'argv', ['download_weights.py']), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            script.main()
        self.assertEqual([call.args[0] for call in fetch.call_args_list],
                         [relative for relative, _, _ in script.REQUIRED])
        self.assertTrue(all(call.args[3] == Path(tmp) for call in fetch.call_args_list))
        self.assertIn(f'ready in {tmp}', out.getvalue())

    def test_reproduce_calls_the_pipeline_with_the_work_directory_only(self):
        text = (ROOT / 'scripts' / 'reproduce.sh').read_text(encoding='utf-8')
        self.assertIn('-m solarpanel.pipeline --work "$WORK"', text)
        for gone in ('--view', '--check-submission', '--submission-output', 'SOLARPANEL_WORK'):
            self.assertNotIn(gone, text)
        # must equal pipeline.DEFAULT_WORK
        self.assertIn('WORK="${1:-${SOLARPANEL_OUTPUT:-$ROOT/outputs}/reproduce}"', text)
        # must equal pipeline.SUBMISSION_FILE: both sides build it from the same SOLARPANEL_OUTPUT, which the script makes
        # absolute (or unsets when empty) and exports before deriving anything from it
        self.assertIn('OUT="${SOLARPANEL_OUTPUT:-$ROOT/outputs}/submission.json"', text)
        self.assertNotIn('$WORK/submission.json', text)
        for line in ('export SOLARPANEL_OUTPUT', 'unset SOLARPANEL_OUTPUT'):
            self.assertLess(text.index(line), text.index('WORK="'))

    def test_the_data_locations_follow_the_documented_layout(self):
        self.assertEqual(paths.OFFICIAL_ZIP, ROOT / 'inputs/official/9_16_train_set.zip')
        self.assertEqual(paths.EVALUATION_KIT_ZIP, ROOT / 'inputs/official/evaluation_kit.zip')
        self.assertEqual(paths.FULL_VIEW_ROOT, ROOT / 'inputs/view')
        self.assertEqual(paths.FOLDS_CSV, ROOT / 'solarpanel/assets/folds.csv')
        self.assertTrue(paths.FOLDS_CSV.is_file())


if __name__ == '__main__':
    unittest.main()
