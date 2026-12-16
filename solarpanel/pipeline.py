"""Train the models, predict the Testing images and write the official submission file.

Reads inputs/view and the pretrained weights; writes models, predictions and run_report.json to --work and the
submission file to outputs/submission.json.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch  # noqa: F401  before cv2 and ultralytics: the reproduced run loads the native libraries in this order

from solarpanel import reasons, submission
from solarpanel.common.data import read_jsonl, write_jsonl
from solarpanel.common.paths import FULL_VIEW_ROOT, OUTPUT_ROOT, check_bert_dir, project_path
from solarpanel.eo import crack_mosaic, crack_recall, edge_offsets, junctions, state as eo_state
from solarpanel.falsecolor import (heat_patterns, hidden_lattice, mask_cells, module_consistency, u_seam,
                                   unified_estimator)
from solarpanel.geometry import (ensemble as geometry_ensemble, inner_edges, mask_vertex, module_boxes, polygon_repair,
                                 yolo)
from solarpanel.ir import cotrain, eo_fill, gray_lt_offset, hotspot_relabel, state as ir_state

# DataLoader workers listen on an AF_UNIX socket under the temporary directory; its path holds at most 107 characters.
TMPDIR_LIMIT = 107 - len('/pymp-XXXXXXXX/listener-XXXXXXXX')
# With multi-threaded BLAS the expectation-propagation solve of falsecolor/unified_estimator.py converges differently.
SINGLE_THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
DEFAULT_WORK = OUTPUT_ROOT / 'reproduce'
# The file to submit sits at the top of outputs/, apart from the work directory, so that it is found at once.
SUBMISSION_FILE = OUTPUT_ROOT / 'submission.json'


def check_tmpdir() -> None:
    tmp = tempfile.gettempdir()
    if len(tmp) > TMPDIR_LIMIT:
        raise SystemExit(f'The temporary directory {tmp!r} is {len(tmp)} characters long (limit {TMPDIR_LIMIT}): '
                         f'DataLoader workers would hang silently.  Set TMPDIR to a short path and run again, '
                         f'e.g. `export TMPDIR=/tmp`.')


def check_threads() -> None:
    unset = [name for name in SINGLE_THREAD_VARIABLES if os.environ.get(name) != '1']
    if unset:
        raise SystemExit(f'Set {", ".join(unset)} to 1 before starting (scripts/reproduce.sh does): '
                         'the submission depends on single-threaded BLAS.')


@contextmanager
def stage(name: str):
    started = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
    yield
    seconds = time.time() - started
    took = f'{seconds:.0f} s' if seconds < 120 else f'{seconds / 60:.1f} min'
    print(f"[{time.strftime('%H:%M:%S')}] {name} done in {took}", flush=True)


def run_step(name: str, step, *args, **kwargs):
    with stage(name):
        return step(*args, **kwargs)


def eo_predictions(view: Path, work: Path, eo_geometry: Path) -> list[dict[str, Any]]:
    with stage('EO state models (train or reuse)'):
        checkpoints = [eo_state.train(view, work / f'eo_state/{seed}.pt', seed) for seed in eo_state.SEEDS]
    with stage('EO crack decisions: probabilities, module tracks, unfamiliar and crack-type checks'):
        return eo_state.apply(view, work, eo_geometry, checkpoints)


def ir_predictions(view: Path, work: Path, ir_geometry: Path) -> list[dict[str, Any]]:
    """IR rows: the teacher decides every frame, then the co-training students re-decide the pseudo-colour frames."""
    ir_work = work / 'ir_state'
    with stage('IR threshold and small-module offset selection'):
        ir_state.select(view, ir_work)
    with stage('IR state models (train or reuse)'):
        ir_state.train(view, ir_work)
    with stage('IR hotspot decisions (and test-time co-training)'):
        teacher = ir_state.teacher_decisions(view, ir_work, ir_geometry)
        flags = cotrain.apply(view, teacher['records'], teacher['margins'], teacher['flags'], teacher['tracks'],
                              state_dir=ir_work, cotrain_dir=work / 'ir_cotrain',
                              adapted_budget=teacher['adapted_budget'])
        return ir_state.prediction_rows(teacher, flags)


def train_and_predict(view: Path, work: Path) -> tuple[Path, int | None]:
    """Train or reuse the models and predict the Testing images; writes ``predictions.jsonl`` and ``run_report.json``.

    Returns the predictions path and the IR neighbour count K chosen by ``reasons.add_reasons`` (None: all).
    """
    started = time.time()
    work = Path(work).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    with stage('EO geometry: YOLO26m-seg (train or reuse, predict)'):
        eo_geometry = yolo.geometry_for_view(view, work, 'EO')
    with stage('IR geometry: YOLO26m-seg (train or reuse, predict)'):
        ir_geometry = yolo.geometry_for_view(view, work, 'IR')
    seeds = geometry_ensemble.DRAW_SEEDS
    for modality in ('EO', 'IR'):
        with stage(f"{modality} detector draws {', '.join(map(str, seeds))}: YOLO26m-seg (train or reuse, predict)"):
            geometry_ensemble.ensure_draws(view, work, modality, seeds)
    (work / 'ir_state').mkdir(parents=True, exist_ok=True)
    # Last YOLO job; every YOLO job runs before the in-process stages, whose leftover memory would add to its peak.
    with stage('IR cross-fit geometry (3 inner YOLO26m-seg)'):
        ir_state.crossfit(view, work / 'ir_state')
    predictions = eo_predictions(view, work, eo_geometry) + ir_predictions(view, work, ir_geometry)
    with stage('EO->IR fill of the gray IR frames'):
        predictions, fill_report = eo_fill.fill_rows(view, work, predictions)
    with stage('root-cause sentences'):
        text = reasons.add_reasons(view, work, predictions)
    output = work / 'predictions.jsonl'
    write_jsonl(output, predictions)
    with stage('edge CNN (train or reuse)'):
        inner_edges.train_all(view, work)
    report = {'view': str(view), 'eo_geometry': str(eo_geometry), 'ir_geometry': str(ir_geometry), 'text': text,
              'cotrain': cotrain.settings()}
    report['eo_fill'] = fill_report
    report['edge_cnn'] = inner_edges.settings(work)
    report['ensemble'] = geometry_ensemble.Ensemble(seeds={'EO': tuple(seeds), 'IR': tuple(seeds)},
                                                    work=work).describe()
    report.update({'predictions': len(predictions), 'seconds': time.time() - started})
    (work / 'run_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return output, text['ir_neighbours']


def build_submission(view: Path, work: Path, submission_file: Path) -> Path:
    """Run every stage and build step in order and write the submission to ``submission_file``; returns its path."""
    output, k_ir = train_and_predict(view, work)
    work = output.parent  # resolved by train_and_predict
    files = submission.locate_geometry_files(work)
    rule_counts: dict[str, dict[str, Any]] = {}
    ensemble = geometry_ensemble.Ensemble(
        seeds={m: geometry_ensemble.DRAW_SEEDS for m in geometry_ensemble.MODALITIES}, work=work,
        selection=ir_state.load_selection(work / 'ir_state'))
    rows = read_jsonl(output)
    instances: dict[str, list[str | None]] = {}
    report: dict[str, Any] = {}
    sentence_writer: list[Any] = []

    def reasoner():
        if not sentence_writer:
            sentence_writer.append(reasons.fit_reasoner(view, work, k_ir))
        return sentence_writer[0]

    built = run_step('object assembly', submission.assemble, view, rows, geometry_files=files,
                     edge_cnn_weights=inner_edges.weight_files(work), rule_report=rule_counts, ensemble=ensemble,
                     instances=instances)
    built, crack = run_step('crack identity recall', crack_recall.apply, view, work, built, rows)
    crack_recall.write_report(work, crack)
    built, mosaic = run_step('crack site mosaic', crack_mosaic.apply, view, work, built, rows)
    crack_mosaic.write_report(work, mosaic)
    geometry_ensemble.write_report(work, ensemble, rule_counts)
    report['crack_identity_recall'] = dict(added=[a['mid'] for a in crack['added']], report=crack_recall.REPORT)
    report['crack_site_mosaic'] = dict(added=[a['mid'] for a in mosaic['added']],
                                       withdrawn=[a['mid'] for a in mosaic['withdrawn']], report=crack_mosaic.REPORT)
    built, report['mask_vertex_recovery'] = run_step('mask vertex recovery', mask_vertex.apply, view, built)

    # Relabels are planned on this geometry and applied after merged_boxes and row_splits; apply() finds the planned
    # objects by identity, so those two steps must pass them on as the same objects.
    origin: dict[int, str] = {}  # id() of a relabelled object -> 'T' (track completion) or 'L' (local peak)
    with stage('hotspot relabelling: tracks, local-peak model, sentences'):
        skip = None
        if any('/IR/' in k and objs for k, objs in built.items()):
            skip, skip_report = hotspot_relabel.view_rejected(work / 'ir_cotrain' / 'report.json', instances)
        relabels, relabel_report = hotspot_relabel.plan(view, built, reasoner, skip=skip, origin=origin)
        if skip is not None:
            relabel_report['view_rejected'] = skip_report
    boxes: dict[str, Any] = {}
    with stage('merged box removal and module row split'):
        built, boxes['merged_boxes'] = module_boxes.merged_boxes(view, built)
        built, boxes['row_splits'] = module_boxes.row_splits(built)
    if relabels:
        built, found = hotspot_relabel.apply(built, relabels)
        if found != len(relabels):
            raise ValueError(f'{len(relabels) - found} relabelled objects disappeared in the box steps')
    built, boxes['completions'] = run_step('module completion', module_boxes.completions, view, built)
    built, boxes['lattice_replacements'] = run_step('module lattice replacement', module_boxes.lattice_replacements,
                                                    view, built)
    built, boxes['overlap_removals'] = run_step('lattice overlap removal', module_boxes.overlap_removals, view, built)
    built, boxes['hole_fills'] = run_step('mask hole fill', module_boxes.hole_fills, view, built)
    report['module_boxes'] = boxes
    # Surviving objects keep their identity through box steps and relabels keeps relabelled ones alive: id() is safe.
    local_peak_ids = frozenset(i for objs in built.values() for o in objs for i in (id(o),) if origin.get(i) == 'L')
    built, final_report = run_step('gray frames on the final geometry', hotspot_relabel.final_geometry, view, built,
                                   reasoner, rule_l=local_peak_ids)
    report['hotspot_relabel'] = dict(relabel_report, final_geometry=final_report)
    built, report['gray_repair'] = run_step('gray IR repair: second fill and lattice repair', eo_fill.gray_repair,
                                            view, work, built)

    before_square = built  # snapshot: every step must return new containers instead of mutating its input
    built, report['square_mark'] = run_step('square heat marker', heat_patterns.relabel_square_marks, view, built,
                                            reasoner)
    after_square = built
    built, report['small_spot_withdrawal'] = run_step('small-spot withdrawal', heat_patterns.withdraw_small_spots,
                                                      view, built)
    students = work / 'ir_cotrain' / 'student_testing.json'
    built, report['module_coherence'] = run_step('module coherence', module_consistency.apply_coherence, view,
                                                 before_square, after_square, built,
                                                 site_inputs=(students, files['IR']))
    built, report['identity_completion'] = run_step('module completion on the site-wide identity',
                                                    module_consistency.apply_identity_completion, view, built,
                                                    students, files['IR'])

    built, report['lattice_recut'] = run_step('EO lattice re-cut', module_boxes.lattice_recuts, view, built)
    built, report['polygon_repair'] = run_step('broken polygon repair', polygon_repair.repair_broken_polygons, view,
                                               built)
    built, report['strip_lines'], strip_hold = run_step('EO strip lines', junctions.apply_strip_lines, view, built)
    built, report['eo_junction_corners'] = run_step('EO junction corners', junctions.apply_junction_corners, view,
                                                    built, hold=strip_hold)
    built, report['eo_halfcut_merge'] = run_step('EO half-cut merge', polygon_repair.merge_halfcut_pairs, view, built)
    built, report['mask_contour'] = run_step('EO mask-contour rebuild', polygon_repair.rebuild_from_mask_contours,
                                             view, built)
    built, report['eo_row_seam_offset'] = run_step('EO hidden row-seam offset', edge_offsets.offset_row_seams, view,
                                                   built)

    built, report['junction_snapping'], junction_records = run_step('pseudo-colour junction snapping',
                                                                    mask_cells.snap_junctions, view, built)
    built, report['visible_edges'] = run_step('pseudo-colour visible edges', mask_cells.apply_visible_edges, view,
                                              built)
    built, report['hidden_translation'] = run_step('pseudo-colour hidden-edge translation',
                                                   mask_cells.translate_hidden_edges, view, built, junction_records)
    pre_lattice = built
    built, report['hidden_lattice'], lattice_state = run_step('pseudo-colour hidden lattice', hidden_lattice.apply,
                                                              view, built, junction_records)
    built, report['u_seam'], report['u_seam_ng'] = run_step('pseudo-colour U-seam', u_seam.apply, view, pre_lattice,
                                                            built, junction_records, lattice_state)
    built, report['unified_estimator'] = run_step('pseudo-colour unified estimator', unified_estimator.apply, view,
                                                  pre_lattice, built, junction_records, lattice_state)

    built, report['policy'] = run_step('reason policy', reasons.apply_policy, view, built, reasoner)
    built, report['gray_lt_offset'] = run_step('gray IR left/top edge offset', gray_lt_offset.apply, view, built)
    built, report['eo_revealed_q'] = run_step('EO revealed-edge offset', edge_offsets.offset_revealed_edges, view,
                                              built)
    built, report['exact_dedup'] = submission.dedup_exact(built)
    submission_output = submission.write(built, submission_file)
    if rule_counts:
        report['rule_options'] = rule_counts
    report_path = work / 'run_report.json'
    stored = json.loads(report_path.read_text(encoding='utf-8'))
    stored.update(report)
    report_path.write_text(json.dumps(stored, indent=1), encoding='utf-8')
    return submission_output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK,
                        help='work directory: models, predictions and run_report.json (default: %(default)s); '
                             'the submission file goes to submission.json in the output root (SOLARPANEL_OUTPUT, '
                             'default outputs/)')
    args = parser.parse_args()
    check_tmpdir()
    check_threads()
    check_bert_dir()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # before any CUDA work: deterministic cuBLAS needs it
    output = build_submission(FULL_VIEW_ROOT, project_path(args.work), project_path(SUBMISSION_FILE))
    if submission.official_check(output):
        raise SystemExit('Official submission format check failed')


if __name__ == '__main__':
    main()
