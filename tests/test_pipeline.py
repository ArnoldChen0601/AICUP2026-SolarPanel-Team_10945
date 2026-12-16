"""Tests of solarpanel.pipeline: command line, step order and arguments, run report and environment checks."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from solarpanel import pipeline, reasons
from solarpanel.common import paths
from solarpanel.eo import state as eo_state
from solarpanel.geometry import ensemble, inner_edges, yolo
from solarpanel.ir import cotrain, eo_fill, state as ir_state

KEPT_OPTIONS = ['--work']
ROOT = Path(__file__).resolve().parents[1]
RECT = [[0, 0], [10, 0], [10, 10], [0, 10]]

# (patch target, position of the objects among the step's arguments or None, the values it returns after them)
STEPS = [
    ('solarpanel.eo.crack_recall.apply', 2, ({'added': []},)),
    ('solarpanel.eo.crack_mosaic.apply', 2, ({'added': [], 'withdrawn': []},)),
    ('solarpanel.geometry.mask_vertex.apply', 1, (dict(counts={}),)),
    ('solarpanel.ir.hotspot_relabel.plan', None, ({}, {})),
    ('solarpanel.ir.hotspot_relabel.view_rejected', None, (set(), {})),
    ('solarpanel.geometry.module_boxes.merged_boxes', 1, ({},)),
    ('solarpanel.geometry.module_boxes.row_splits', 0, ({},)),
    ('solarpanel.geometry.module_boxes.completions', 1, ({},)),
    ('solarpanel.geometry.module_boxes.lattice_replacements', 1, ({},)),
    ('solarpanel.geometry.module_boxes.overlap_removals', 1, ({},)),
    ('solarpanel.geometry.module_boxes.hole_fills', 1, ({},)),
    ('solarpanel.ir.hotspot_relabel.final_geometry', 1, ({},)),
    ('solarpanel.ir.eo_fill.gray_repair', 2, ({'images': {}},)),
    ('solarpanel.falsecolor.heat_patterns.relabel_square_marks', 1, (dict(modules=0),)),
    ('solarpanel.falsecolor.heat_patterns.withdraw_small_spots', 1, (dict(modules=0),)),
    ('solarpanel.falsecolor.module_consistency.apply_coherence', 3, (dict(rules=[]),)),
    ('solarpanel.falsecolor.module_consistency.apply_identity_completion', 1,
     (dict(views=0, modules=0, by_component={}),)),
    ('solarpanel.geometry.module_boxes.lattice_recuts', 1, (dict(images_changed=0),)),
    ('solarpanel.geometry.polygon_repair.repair_broken_polygons', 1, (dict(triggered=0, repaired=0),)),
    ('solarpanel.eo.junctions.apply_strip_lines', 1, ({}, None)),
    ('solarpanel.eo.junctions.apply_junction_corners', 1, ({},)),
    ('solarpanel.geometry.polygon_repair.merge_halfcut_pairs', 1, ({},)),
    ('solarpanel.geometry.polygon_repair.rebuild_from_mask_contours', 1, ({},)),
    ('solarpanel.eo.edge_offsets.offset_row_seams', 1, ({},)),
    ('solarpanel.falsecolor.mask_cells.snap_junctions', 1, ({}, None)),
    ('solarpanel.falsecolor.mask_cells.apply_visible_edges', 1, ({},)),
    ('solarpanel.falsecolor.mask_cells.translate_hidden_edges', 1, ({},)),
    ('solarpanel.falsecolor.hidden_lattice.apply', 1, ({}, {})),
    ('solarpanel.falsecolor.u_seam.apply', 2, ({}, {})),
    ('solarpanel.falsecolor.unified_estimator.apply', 2, ({},)),
    ('solarpanel.reasons.apply_policy', 1, ({'refresh': {}},)),
    ('solarpanel.ir.gray_lt_offset.apply', 1, ({},)),
    ('solarpanel.eo.edge_offsets.offset_revealed_edges', 1, ({},)),
]
REPORT_WRITERS = ['solarpanel.eo.crack_recall.write_report', 'solarpanel.eo.crack_mosaic.write_report']


def short(target):
    return '.'.join(target.split('.')[-2:])


class Run:
    def __init__(self, events, report, written):
        self.events, self.report, self.written = events, report, written

    def calls(self, name):
        return [(args, kwargs) for n, args, kwargs in self.events if n == name]

    @property
    def order(self):
        return [n for n, _, _ in self.events]


def drive_main(test, built=None, real=(), text=None, extra=(), check=0):
    """Run ``pipeline.main`` with stand-ins for the ``STEPS`` not in ``real``; returns (``Run``, work directory)."""
    events = []
    built = {'test/IR/image/test_001.jpg': [dict(label='solar_panel', points=RECT)]} if built is None else built
    work = tempfile.TemporaryDirectory()
    test.addCleanup(work.cleanup)
    (Path(work.name) / 'run_report.json').write_text(json.dumps(dict(text=text or {})), encoding='utf-8')

    def stand_in(target, index, reports):
        def step(*args, **kwargs):
            events.append((short(target), args, kwargs))
            return ((args[index] if index is not None else None),) + reports if index is not None else reports
        return step

    def write(objects, output):
        events.append(('submission.write', (objects, output), {}))
        return output

    patches = [patch.object(sys, 'argv', ['pipeline', '--work', work.name]),
               patch.object(ensemble, 'write_report'),
               patch.object(ir_state, 'load_selection', return_value=dict(threshold=0.5)),
               patch.object(pipeline, 'train_and_predict',
                            return_value=(Path(work.name) / 'predictions.jsonl', (text or {}).get('ir_neighbours'))),
               patch.object(pipeline, 'read_jsonl', return_value=[]), patch.object(pipeline, 'check_tmpdir'),
               patch.object(pipeline, 'check_threads'), patch.object(pipeline, 'check_bert_dir'),
               patch('solarpanel.submission.assemble', return_value=built),
               patch('solarpanel.submission.write', side_effect=write),
               patch('solarpanel.submission.official_check', return_value=check),
               *[patch(target) for target in REPORT_WRITERS], contextlib.redirect_stdout(io.StringIO()), *extra]
    patches += [patch(target, stand_in(target, index, reports))
                for target, index, reports in STEPS if short(target) not in real]
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        pipeline.main()
    written = [args[0] for name, args, _ in events if name == 'submission.write']
    return Run(events, json.loads((Path(work.name) / 'run_report.json').read_text(encoding='utf-8')), written), \
        Path(work.name)


def help_text():
    out = io.StringIO()
    with patch.object(sys, 'argv', ['pipeline', '--help']), contextlib.redirect_stdout(out):
        try:
            pipeline.main()
        except SystemExit:
            pass
    return out.getvalue()


class CommandLineTests(unittest.TestCase):
    def test_the_parser_has_only_the_mainline_options(self):
        options = re.findall(r'^\s+(--[a-z-]+)', help_text(), flags=re.MULTILINE)
        self.assertEqual(sorted(set(options)), sorted(KEPT_OPTIONS))

    def test_the_state_hidden_lattice_returns_is_what_u_seam_and_the_unified_estimator_receive(self):
        state = {'params': 'fitted'}
        seen = {}

        def lattice(view, built, records):
            return built, {}, state

        def spy(name):
            def step(view, pre_built, built, records, lattice_state):
                seen[name] = lattice_state
                return (built, {}, {}) if name == 'u_seam' else (built, {})
            return step

        drive_main(self, real=('hidden_lattice.apply', 'u_seam.apply', 'unified_estimator.apply'),
                   extra=[patch('solarpanel.falsecolor.hidden_lattice.apply', lattice),
                          patch('solarpanel.falsecolor.u_seam.apply', spy('u_seam')),
                          patch('solarpanel.falsecolor.unified_estimator.apply', spy('unified'))])
        self.assertIs(seen['u_seam'], state)
        self.assertIs(seen['unified'], state)

    def test_the_coherence_step_gets_the_objects_before_and_after_the_square_mark(self):
        marked, withdrawn, seen = {'marked': []}, {'withdrawn': []}, {}

        def coherence(view, before, after, built, site_inputs):
            seen.update(before=before, after=after, built=built)
            return built, {}

        drive_main(self, real=('heat_patterns.relabel_square_marks', 'heat_patterns.withdraw_small_spots',
                               'module_consistency.apply_coherence'),
                   extra=[patch('solarpanel.falsecolor.heat_patterns.relabel_square_marks',
                               lambda v, b, r: (marked, {})),
                          patch('solarpanel.falsecolor.heat_patterns.withdraw_small_spots',
                                lambda v, b: (withdrawn, {})),
                          patch('solarpanel.falsecolor.module_consistency.apply_coherence', coherence)])
        self.assertIsNot(seen['before'], marked)
        self.assertIs(seen['after'], marked)
        self.assertIs(seen['built'], withdrawn)


class OutputPathTests(unittest.TestCase):
    def setUp(self):
        for name in ('check_tmpdir', 'check_threads', 'check_bert_dir'):
            patcher = patch.object(pipeline, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_main(self, argv, check=0):
        with patch.object(sys, 'argv', ['pipeline'] + argv), \
                patch.object(pipeline, 'build_submission',
                             return_value=Path('/tmp/example/submission.json')) as build, \
                patch('solarpanel.submission.official_check', return_value=check) as official:
            pipeline.main()
        return build, official

    def test_the_view_is_the_full_view_and_the_work_directory_is_resolved_like_a_project_path(self):
        build, _ = self.run_main(['--work', '/tmp/example/work'])
        self.assertEqual(build.call_args.args, (paths.FULL_VIEW_ROOT, Path('/tmp/example/work'),
                                                paths.project_path(pipeline.SUBMISSION_FILE)))
        # cotrain hashes image paths that begin with this string
        self.assertEqual(str(paths.FULL_VIEW_ROOT), str(paths.project_path('inputs/view')))
        build, _ = self.run_main(['--work', 'outputs/mine'])
        self.assertEqual(build.call_args.args[1], paths.project_path('outputs/mine'))

    def test_the_work_directory_defaults_to_the_reproduce_folder(self):
        build, _ = self.run_main([])
        self.assertEqual(build.call_args.args[1], pipeline.DEFAULT_WORK)
        self.assertEqual(pipeline.DEFAULT_WORK, paths.OUTPUT_ROOT / 'reproduce')

    def test_the_submission_file_is_at_the_top_of_outputs_whatever_the_work_directory(self):
        self.assertEqual(pipeline.SUBMISSION_FILE, paths.OUTPUT_ROOT / 'submission.json')
        for argv in ([], ['--work', '/tmp/example/work'], ['--work', 'outputs/mine']):
            build, _ = self.run_main(argv)
            self.assertEqual(build.call_args.args[2], paths.project_path(pipeline.SUBMISSION_FILE))

    def test_the_official_check_always_runs_on_the_written_submission(self):
        _, official = self.run_main(['--work', '/tmp/example/work'])
        official.assert_called_once_with(Path('/tmp/example/submission.json'))

    def test_a_failed_check_stops_the_run(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_main(['--work', '/tmp/example/work'], check=1)
        self.assertIn('format check failed', str(caught.exception))

    def test_the_submission_is_written_to_outputs_not_into_the_work_directory(self):
        run, work = drive_main(self)
        self.assertEqual(run.calls('submission.write')[0][0][1], paths.project_path(pipeline.SUBMISSION_FILE))
        self.assertNotEqual(paths.project_path(pipeline.SUBMISSION_FILE).parent, work)

    def test_the_cublas_workspace_is_set_before_any_cuda_work_and_an_existing_value_wins(self):
        with patch.dict('os.environ', {}, clear=False) as env:
            env.pop('CUBLAS_WORKSPACE_CONFIG', None)
            self.run_main(['--work', '/tmp/example/work'])
            self.assertEqual(env['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
        with patch.dict('os.environ', {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}):
            self.run_main(['--work', '/tmp/example/work'])
            self.assertEqual(__import__('os').environ['CUBLAS_WORKSPACE_CONFIG'], ':16:8')


class BuildOrderTests(unittest.TestCase):
    def test_the_steps_run_in_the_documented_order_and_the_objects_are_written_last(self):
        run, _ = drive_main(self)
        self.assertEqual(run.order, [
            'crack_recall.apply', 'crack_mosaic.apply', 'mask_vertex.apply', 'hotspot_relabel.view_rejected',
            'hotspot_relabel.plan', 'module_boxes.merged_boxes', 'module_boxes.row_splits',
            'module_boxes.completions', 'module_boxes.lattice_replacements', 'module_boxes.overlap_removals',
            'module_boxes.hole_fills', 'hotspot_relabel.final_geometry', 'eo_fill.gray_repair',
            'heat_patterns.relabel_square_marks', 'heat_patterns.withdraw_small_spots',
            'module_consistency.apply_coherence', 'module_consistency.apply_identity_completion',
            'module_boxes.lattice_recuts', 'polygon_repair.repair_broken_polygons', 'junctions.apply_strip_lines',
            'junctions.apply_junction_corners', 'polygon_repair.merge_halfcut_pairs',
            'polygon_repair.rebuild_from_mask_contours', 'edge_offsets.offset_row_seams', 'mask_cells.snap_junctions',
            'mask_cells.apply_visible_edges', 'mask_cells.translate_hidden_edges', 'hidden_lattice.apply',
            'u_seam.apply', 'unified_estimator.apply', 'reasons.apply_policy', 'gray_lt_offset.apply',
            'edge_offsets.offset_revealed_edges', 'submission.write'])

    def test_the_reports_of_the_steps_reach_the_run_report(self):
        run, _ = drive_main(self)
        self.assertEqual(run.report['polygon_repair'], dict(triggered=0, repaired=0))
        self.assertEqual(run.report['identity_completion'], dict(views=0, modules=0, by_component={}))
        self.assertEqual(run.report['u_seam'], {})
        self.assertEqual(run.report['unified_estimator'], {})
        self.assertEqual(run.report['lattice_recut'], dict(images_changed=0))
        self.assertIn('square_mark', run.report)
        self.assertIn('small_spot_withdrawal', run.report)
        self.assertIn('gray_lt_offset', run.report)
        self.assertIn('eo_revealed_q', run.report)

    def test_the_gray_repair_takes_the_view_the_work_directory_and_the_objects_only(self):
        run, _ = drive_main(self)
        (args, kwargs), = run.calls('eo_fill.gray_repair')
        self.assertEqual((len(args), kwargs), (3, {}))

    def test_the_plan_gets_the_skip_set_and_the_origin_map_only(self):
        run, _ = drive_main(self)
        (_, _), = run.calls('hotspot_relabel.view_rejected')
        (_, kwargs), = run.calls('hotspot_relabel.plan')
        self.assertIsNotNone(kwargs['skip'])
        self.assertEqual(set(kwargs), {'skip', 'origin'})

    def test_the_completion_reads_the_student_probabilities_and_the_ir_detections_of_the_run(self):
        run, work = drive_main(self)
        (args, _), = run.calls('module_consistency.apply_identity_completion')
        self.assertEqual(args[2], work / 'ir_cotrain' / 'student_testing.json')
        self.assertEqual(args[3], work / 'yolo_ir/test_predictions.jsonl')

    def test_the_edge_offsets_and_the_visible_edges_run_once_with_the_view_and_the_objects(self):
        run, _ = drive_main(self)
        for name in ('edge_offsets.offset_row_seams', 'mask_cells.apply_visible_edges', 'gray_lt_offset.apply',
                     'edge_offsets.offset_revealed_edges'):
            (args, kwargs), = run.calls(name)
            self.assertEqual((len(args), kwargs), (2, {}), name)

    def test_the_reason_policy_runs_on_the_final_objects_fits_the_reasoner_once_and_is_reported(self):
        eo, ir, eo2, ir2 = ('test/EO/image/test_001.jpg', 'test/IR/image/test_001.jpg',
                            'test/EO/image/test_002.jpg', 'test/IR/image/test_002.jpg')
        board, internal, deep, surface = 'board', 'internal', 'deep sentence', 'surface sentence'

        def obj(label, reason=None):
            return dict(label=label, points=RECT, **({'reason': reason} if reason else {}))

        state = {eo: [obj('solar_panel'), obj('crack', deep)], ir: [obj('solar_panel'), obj('hotspot', internal)],
                 eo2: [obj('solar_panel'), obj('crack', deep)], ir2: [obj('solar_panel'), obj('solar_panel')]}

        class Reasoner:
            buckets = {('IR', reasons.bucket_name('IR', True)): dict(candidates=[board]),
                       ('IR', reasons.bucket_name('IR', False)): dict(candidates=[internal, 'bypass']),
                       ('EO', reasons.bucket_name('EO', True)): dict(candidates=[deep]),
                       ('EO', reasons.bucket_name('EO', False)): dict(candidates=[surface])}

            def predict(self, queries):
                return [{('IR', True): board, ('IR', False): internal, ('EO', True): deep, ('EO', False): surface}[
                            (q['modality'], q['partner_flag'])] for q in queries]

        fits = []

        def fit(view, work, k_ir):
            fits.append(k_ir)
            return Reasoner()

        run, _ = drive_main(self, built=state, real=('reasons.apply_policy',), text={'ir_neighbours': 10},
                            extra=[patch('solarpanel.reasons.fit_reasoner', fit),
                                   patch.object(reasons, 'ir_descriptor', return_value=[0.0] * 4)])
        self.assertEqual(fits, [10])
        written = run.written[0]
        self.assertEqual((written[ir][1]['reason'], written[eo][1]['reason'], written[eo2][1]['reason']),
                         (board, reasons.EO_STRINGS[True], reasons.EO_STRINGS[False]))
        self.assertEqual(run.report['policy']['reasons_changed'], 3)


class TrainAndPredictOrderTests(unittest.TestCase):
    def test_the_crossfit_runs_after_the_draws_and_before_every_other_stage(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(yolo, 'geometry_for_view',
                             side_effect=lambda *a, **k: events.append(('yolo', a[2], k.get('seed')))
                             or Path('g.jsonl')), \
                patch.object(ir_state, 'crossfit', side_effect=lambda *a: events.append(('crossfit',))), \
                patch.object(pipeline, 'eo_predictions', side_effect=lambda *a, **k: events.append(('eo',)) or []), \
                patch.object(pipeline, 'ir_predictions', side_effect=lambda *a, **k: events.append(('ir',)) or []), \
                patch.object(ensemble, 'ensure_draws', side_effect=lambda v, w, m, s: events.append(('draws', m))), \
                patch.object(reasons, 'add_reasons', return_value={'ir_neighbours': None}), \
                patch.object(inner_edges, 'train_all'), patch.object(inner_edges, 'settings', return_value={}), \
                patch.object(eo_fill, 'fill_rows', side_effect=lambda v, w, p: (p, {})), \
                contextlib.redirect_stdout(io.StringIO()):
            pipeline.train_and_predict(Path('view'), Path(tmp))
        names = [e[0] for e in events]
        self.assertEqual(names[:5], ['yolo', 'yolo', 'draws', 'draws', 'crossfit'])
        self.assertEqual(names[5:7], ['eo', 'ir'])

    def test_the_eo_to_ir_fill_runs_before_the_sentences_and_is_reported(self):
        rows = [dict(image_id='x', modality='IR', label='solar_panel')]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(yolo, 'geometry_for_view', return_value=Path(tmp) / 'g.jsonl'), \
                patch.object(ir_state, 'crossfit'), \
                patch.object(pipeline, 'eo_predictions', return_value=[]), \
                patch.object(pipeline, 'ir_predictions', return_value=rows), \
                patch.object(eo_fill, 'fill_rows', return_value=(rows + rows, {'added': 1})) as stage, \
                patch.object(reasons, 'add_reasons', return_value={'ir_neighbours': 5}) as sentences, \
                patch.object(inner_edges, 'train_all'), patch.object(inner_edges, 'settings', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            returned = pipeline.train_and_predict(Path(tmp), Path(tmp) / 'work')
            report = json.loads((Path(tmp) / 'work/run_report.json').read_text(encoding='utf-8'))
        self.assertTrue(stage.called)
        self.assertEqual(returned, ((Path(tmp) / 'work').resolve() / 'predictions.jsonl', 5))
        self.assertEqual(report['text'], {'ir_neighbours': 5})
        self.assertEqual(report['eo_fill'], {'added': 1})
        self.assertEqual(len(sentences.call_args.args[2]), 2)


class ReportTests(unittest.TestCase):
    def test_the_run_report_names_the_stages_that_decide(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(yolo, 'geometry_for_view', return_value=Path('geometry.jsonl')), \
                patch.object(ir_state, 'crossfit'), \
                patch.object(pipeline, 'eo_predictions', return_value=[]), \
                patch.object(pipeline, 'ir_predictions', return_value=[]), \
                patch.object(reasons, 'add_reasons', return_value={'ir_neighbours': 10}), \
                patch.object(inner_edges, 'train_all'), patch.object(inner_edges, 'settings', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            pipeline.train_and_predict(Path('view'), Path(tmp))
            report = json.loads((Path(tmp) / 'run_report.json').read_text(encoding='utf-8'))
        self.assertEqual(list(report), ['view', 'eo_geometry', 'ir_geometry', 'text', 'cotrain', 'eo_fill', 'edge_cnn',
                                        'ensemble', 'predictions', 'seconds'])


class PredictionStageTests(unittest.TestCase):
    def test_the_eo_decisions_get_the_checkpoints_of_every_seed(self):
        with patch.object(eo_state, 'train', side_effect=lambda view, path, seed: Path(path)) as train, \
                patch.object(eo_state, 'apply', return_value=['rows']) as apply, \
                contextlib.redirect_stdout(io.StringIO()):
            rows = pipeline.eo_predictions(Path('view'), Path('work'), Path('eo.jsonl'))
        self.assertEqual(rows, ['rows'])
        self.assertEqual([c.args[2] for c in train.call_args_list], list(eo_state.SEEDS))
        apply.assert_called_once_with(Path('view'), Path('work'), Path('eo.jsonl'),
                                      [Path('work') / f'eo_state/{seed}.pt' for seed in eo_state.SEEDS])

    def test_the_co_training_sits_between_the_teachers_decisions_and_the_rows(self):
        teacher = dict(records=['r'], margins=['m'], flags=['f'], tracks=['t'], adapted_budget='budget')
        calls = []
        with patch.object(ir_state, 'select', side_effect=lambda *a: calls.append('select')), \
                patch.object(ir_state, 'train', side_effect=lambda *a: calls.append('train')), \
                patch.object(ir_state, 'teacher_decisions',
                             side_effect=lambda *a: calls.append('teacher') or teacher) as decide, \
                patch.object(cotrain, 'apply',
                             side_effect=lambda *a, **k: calls.append('cotrain') or ['students']) as students, \
                patch.object(ir_state, 'prediction_rows',
                             side_effect=lambda *a: calls.append('rows') or ['rows']) as rows, \
                contextlib.redirect_stdout(io.StringIO()):
            out = pipeline.ir_predictions(Path('view'), Path('work'), Path('ir.jsonl'))
        self.assertEqual((out, calls), (['rows'], ['select', 'train', 'teacher', 'cotrain', 'rows']))
        decide.assert_called_once_with(Path('view'), Path('work/ir_state'), Path('ir.jsonl'))
        students.assert_called_once_with(Path('view'), ['r'], ['m'], ['f'], ['t'], state_dir=Path('work/ir_state'),
                                         cotrain_dir=Path('work/ir_cotrain'), adapted_budget='budget')
        rows.assert_called_once_with(teacher, ['students'])


class TmpdirTests(unittest.TestCase):
    def test_limit_matches_the_socket_path_that_dataloader_workers_use(self):
        longest = '/pymp-XXXXXXXX/listener-XXXXXXXX'
        # sun_path holds 108 bytes including the final NUL
        self.assertEqual(pipeline.TMPDIR_LIMIT + len(longest), 107)

    def test_long_temporary_directory_stops_the_run_with_a_fix(self):
        with patch('tempfile.gettempdir', return_value='/' + 'x' * pipeline.TMPDIR_LIMIT):
            with self.assertRaises(SystemExit) as caught:
                pipeline.check_tmpdir()
        self.assertIn('TMPDIR', str(caught.exception))
        self.assertIn('/tmp', str(caught.exception))
        for ok in ('/' + 'x' * (pipeline.TMPDIR_LIMIT - 1), '/tmp'):  # exactly TMPDIR_LIMIT characters pass
            with patch('tempfile.gettempdir', return_value=ok):
                pipeline.check_tmpdir()

    def test_the_entry_point_checks_after_reading_its_arguments(self):
        argv = ['pipeline', '--work', 'w']
        with patch('tempfile.gettempdir', return_value='/' + 'x' * 100), patch.object(sys, 'argv', argv), \
                patch.object(pipeline, 'build_submission', side_effect=AssertionError('ran')):
            with self.assertRaises(SystemExit) as caught:
                pipeline.main()
            self.assertIn('TMPDIR', str(caught.exception))
        with patch('tempfile.gettempdir', return_value='/' + 'x' * 100), \
                patch.object(sys, 'argv', ['pipeline', '--help']), \
                contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as caught:
            pipeline.main()
        self.assertEqual(caught.exception.code, 0)
        self.assertIn('--work', out.getvalue())


class ThreadTests(unittest.TestCase):
    def test_multi_threaded_blas_stops_the_run_with_a_fix(self):
        single = {name: '1' for name in pipeline.SINGLE_THREAD_VARIABLES}
        with patch.dict('os.environ', single):
            pipeline.check_threads()
        for name in pipeline.SINGLE_THREAD_VARIABLES:
            with patch.dict('os.environ', dict(single, **{name: '4'})), self.assertRaises(SystemExit) as caught:
                pipeline.check_threads()
            self.assertIn(name, str(caught.exception))
            self.assertIn('reproduce.sh', str(caught.exception))


class StageProgressTests(unittest.TestCase):
    def test_stage_prints_start_and_duration_and_passes_exceptions_on(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            with pipeline.stage('EO tracks'):
                pass
            with self.assertRaises(ZeroDivisionError), pipeline.stage('failing'):
                1 / 0
        lines = out.getvalue().splitlines()
        self.assertRegex(lines[0], r'^\[\d\d:\d\d:\d\d\] EO tracks \.\.\.$')
        self.assertRegex(lines[1], r'^\[\d\d:\d\d:\d\d\] EO tracks done in \d+ s$')
        self.assertEqual(len(lines), 3)  # the failing stage prints only its start line


if __name__ == '__main__':
    unittest.main()
