"""Tests of ``unified_estimator``: truncated normals, decision rule, interval sites, deployment and passes."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw

from solarpanel.falsecolor import hidden_lattice, mask_cells, unified_estimator, u_seam

KEY = 'test/IR/image/test_001.png'
W_IMG, H_IMG = 400, 300
# only the keys apply checks: the components and fixed parts that would use the values are mocked
STATE = dict(params=dict(mom=dict(tau2=[1.0, 1.0], s2=1.0), b={}),
             joint_components=dict(tau_v2=0.0, s_w2=1.0, s_d2=1.0, s_e2=1.0, kappa=0.0))
GAP =dict(mu=1.2, s=1.0, gbar=0.3, s_g2=0.5, counts={0: 100, 1: 100, 2: 50, 3: 50})
COMP = dict(tau2=[1.0, 1.0], s2_hl=1.0, s_d2=1.0, s_e2=1.0, kappa=0.0, s_w2_J=1.0, V=0.5, rho=0.5,
            x_identified=True, y_identified=True, x_s_w2=0.3, y_s_w2=0.3,
            x_psi=dict(O=0.0, G=0.0, S=0.0, T=0.0), y_psi=dict(O=0.0, G=0.0, S=0.0, T=0.0),
            x_gap=GAP, y_gap=GAP, x_s_a2=0.5, y_s_a2=0.5, x_eta2=0.4, y_eta2=0.4, x_mu0=40.0, y_mu0=60.0,
            x_framemean={}, y_framemean={})


def mod(L, R, T, B, cls=None, n=None, tb=None, label='solar_panel', comp=1, gated=True):
    cls = {**dict(L='H', R='H'), **(cls or {})}
    n = {**dict(L=None, R=None), **(n or {})}
    return dict(label=label, tb=tb or {}, gated=gated, comp=comp, cx=(L + R) / 2, cy=(T + B) / 2,
                vis=dict(L=0.0, R=0.0, T=0.0, B=0.0), cls=cls, n=n, gw={}, pre=dict(L=L, R=R, T=T, B=B))


def quad(L, R, T, B):
    return [[L, T], [R, T], [R, B], [L, B]]


def frame_row_col():
    """m0 | m1 in one row (m0.R hidden, m1.L revealed) and m2 below m0 (m0.B hidden, m2.B revealed)."""
    mods = {0: mod(100, 140, 100, 160, cls=dict(L='V', R='H'), n=dict(L=100)),
            1: mod(140, 180, 100, 160, cls=dict(L='V', R='V'), n=dict(L=140, R=180)),
            2: mod(100, 140, 160, 220, cls=dict(L='V', R='V'), n=dict(L=100, R=140), tb=dict(B=('V', 220)))}
    return dict(mods=mods, right={0: 1}, left={1: 0})


def objects(**labels):
    geo = {0: (100, 140, 100, 160), 1: (140, 180, 100, 160), 2: (100, 140, 160, 220)}
    return [dict(label=labels.get(f'm{i}', 'solar_panel'), points=quad(*geo[i]), reason='x') for i in range(3)]


def edge_x(poly, side):
    p = np.asarray(poly, float)
    S = mask_cells.sides_idx(p)
    ia, ib = S[side]
    ax = 0 if side in 'LR' else 1
    return float(0.5 * (p[ia, ax] + p[ib, ax]))


def fixed(fs, lat_b):
    return {(m, s): 0.0 for m in fs['allm'] for s in 'LRTB'}, {1: np.zeros(2)}


def run(frame=None, objs=None, families='S2', state=STATE, comp=None):
    frame = frame or frame_row_col()
    objs = objs or objects()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / KEY
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.zeros((H_IMG, W_IMG, 3), np.uint8))
        with mock.patch.object(unified_estimator, 'is_pseudo_colour', return_value=True), \
                mock.patch.object(hidden_lattice, 'frame_census', return_value=frame), \
                mock.patch.object(u_seam, 'components', return_value=dict(comp or COMP)), \
                mock.patch.object(u_seam, 'seam_components', return_value={}), \
                mock.patch.object(unified_estimator, 'fixed_parts_all', side_effect=fixed):
            with mock.patch.object(unified_estimator, 'PLACED_FAMILIES', families.split(',')):
                return unified_estimator.apply(tmp, {KEY: objs}, {KEY: objs}, {KEY: {}}, state)


class DefaultAndParser(unittest.TestCase):
    def test_tail_quantile(self):
        self.assertAlmostEqual(float(unified_estimator.tn_quantile(0.6, 0.0, 1.0, 8.0, 9.0)), 8.11203, places=4)

    def test_cdf_monotone_and_bounds(self):
        x = np.linspace(-1, 3, 9)
        F = unified_estimator.tn_cdf(x, 1.0, 0.5, 0.0, 2.0)
        self.assertTrue(np.all(np.diff(F) >= 0))
        self.assertEqual(F[0], 0.0)
        self.assertEqual(F[-1], 1.0)

    def test_no_neighbour_is_the_06_quantile_and_touching_neighbour_moves_inward_of_it(self):
        own = (0.0, 1.0, -np.inf, np.inf)
        a = unified_estimator.place_batch([dict(side='R', q=0.0, own=own, mode='none')])[0]
        self.assertAlmostEqual(a, 0.2533, places=3)
        b = unified_estimator.place_batch([dict(side='R', q=1.0, own=own, mode='indep',
                                                nb=(0.0, 1.0, -np.inf, np.inf))])[0]
        self.assertLess(b, a)
        left = unified_estimator.place_batch([dict(side='L', q=0.0, own=(0.0, 1.0, -np.inf, np.inf), mode='none')])[0]
        self.assertAlmostEqual(left, -0.2533, places=3)


class LabelRule(unittest.TestCase):
    def test_q_from_predicted_labels(self):
        self.assertEqual(unified_estimator.q_of('hotspot', 'hotspot'), 1.0)
        self.assertEqual(unified_estimator.q_of('solar_panel', 'hotspot'), 0.0)
        self.assertEqual(unified_estimator.q_of('solar_panel', None), 0.0)

    def test_hotspot_beside_hotspot_vs_beside_solar(self):
        frame = frame_row_col()
        fs = u_seam.frame_struct(KEY, frame)
        post, diag, _, sols = unified_estimator.solve_frame(dict(fs, mods=fs['allm']), COMP, *fixed(fs, None),
                                                            {'x': None, 'y': None})
        self.assertTrue(all(d['fail'] is None for d in diag.values()))
        item = [(0, 'R', 1, 'L')]
        same = unified_estimator.place_items(post, sols, item, lambda m: 'hotspot')[0]
        other = unified_estimator.place_items(post, sols, item, lambda m: 'hotspot' if m == 0 else 'solar_panel')[0]
        self.assertTrue(np.isfinite(same) and np.isfinite(other))
        self.assertLessEqual(same, other + 1e-9)
        self.assertNotEqual(same, other)


class Sites(unittest.TestCase):
    def table(self, frame, **kw):
        fs = u_seam.frame_struct(KEY, frame)
        fsx = dict(fs, mods=fs['allm'])
        ms = sorted(fs['allm'])
        f, cent = fixed(fs, None)
        return fs, unified_estimator.build_table_axis(fsx, COMP, ms, 'x', f, np.zeros(2), None, **kw)

    def test_revealed_cells_are_interval_sites(self):
        _, T = self.table(frame_row_col())
        j = T['edges'][(1, 'L')]
        self.assertEqual(T['intervals'][j], [140.0, 141.0])
        self.assertEqual(T['bad'], [])

    def test_narrow_gap_with_implied_partner_cell(self):
        # m0.R is a G edge in cell 140 with a 2-column black run, so the hidden m1.L lies in cell 143
        fr = frame_row_col()
        fr['mods'][0]['cls']['R'] = 'G'
        fr['mods'][0]['n']['R'] = 140
        fr['mods'][0]['gw'] = {'R': 2}
        fr['mods'][1]['cls']['L'] = 'H'
        fr['mods'][1]['n']['L'] = None
        _, T = self.table(fr)
        self.assertEqual(T['intervals'][T['edges'][(1, 'L')]], [143.0, 144.0])

    def test_narrow_gap_across_two_mask_components(self):
        fr = frame_row_col()
        fr['mods'][1]['comp'] = 2
        fs = u_seam.frame_struct(KEY, fr)
        fsx = dict(fs, mods=fs['allm'])
        f, _ = fixed(fs, None)
        T = unified_estimator.build_table_axis(fsx, COMP, [0], 'x', f, np.zeros(2), None)
        self.assertIn(T['edges'][(0, 'R')], T['intervals'])
        # m1.L is in cell 140 of another table; the black column between the tables puts m0.R below 140 - 1
        self.assertEqual(T['intervals'][T['edges'][(0, 'R')]][1], 140.0 - 1)

    def test_contradictory_interval_is_a_failure_that_keeps_the_input(self):
        fs = u_seam.frame_struct(KEY, frame_row_col())
        fsx = dict(fs, mods=fs['allm'])
        f, cent = fixed(fs, None)
        real = unified_estimator.build_table_axis

        def contradictory(*args, **kwargs):
            T = real(*args, **kwargs)
            if (1, 'L') in T['edges']:
                j = T['edges'][(1, 'L')]
                T['intervals'][j] = [160.0, 150.0]
                T['bad'] = [(j, 160.0, 150.0)]
            return T
        with mock.patch.object(unified_estimator, 'build_table_axis', contradictory):
            post, diag, _, _ = unified_estimator.solve_frame(fsx, COMP, f, {1: np.zeros(2)}, {'x': None, 'y': None})
        self.assertEqual(diag[(1, 'x')]['fail'], 'bad_interval')
        self.assertNotIn((1, 'L'), post)
        self.assertTrue(np.isnan(unified_estimator.place_items(post, {}, [(1, 'L', None, None)],
                                                               lambda m: 'solar_panel')[0]))


class Deployment(unittest.TestCase):
    def test_no_lattice_state_is_identity(self):
        objs = objects()
        out, rep = run(objs=objs, state={})
        self.assertEqual(out, {KEY: objs})
        self.assertEqual(rep['skipped'], 'no_lattice_model')

    def test_unidentified_axis_is_identity(self):
        out, rep = run(comp=dict(COMP, y_identified=False))
        self.assertEqual(rep['skipped'], 'unidentified')
        self.assertEqual(rep['unidentified'], ['y'])

    def test_family_scope_and_labels_unchanged(self):
        objs = objects()
        out, rep = run(objs=objs, families='S2')
        self.assertTrue(rep['by_family_decision'])
        self.assertTrue(all(key.startswith('S2|') for key in rep['by_family_decision']))
        new = out[KEY]
        self.assertEqual([o['label'] for o in new], [o['label'] for o in objs])
        self.assertEqual([o.get('reason') for o in new], [o.get('reason') for o in objs])
        self.assertEqual(new[1]['points'], objs[1]['points'])
        self.assertEqual(rep['families'], ['S2'])
        self.assertEqual(rep['targets'], sum(rep['by_family_decision'].values()))

    def test_other_family_leaves_the_frame(self):
        objs = objects()
        out, rep = run(objs=objs, families='NGY')
        self.assertEqual(out[KEY], objs)
        self.assertEqual(rep['targets'], 0)

    def test_table_without_gated_modules(self):
        fr = frame_row_col()
        for md in fr['mods'].values():
            md['gated'] = False
        objs = objects()
        out, rep = run(frame=fr, objs=objs, families='S2')
        self.assertEqual(out[KEY], objs)
        out, rep = run(frame=fr, objs=objs, families='NGX,NGY,U')
        self.assertIsNone(rep['skipped'])

    def test_deploy_cap_failure_and_rounding(self):
        objs = objects()
        new, recs, valid = unified_estimator.deploy_frame(objs, {0: [('R', 140.0 + 5.0)]}, W_IMG, H_IMG)
        self.assertEqual(recs[(0, 'R')]['decision'], 'cap')
        self.assertEqual(new[0]['points'], objs[0]['points'])
        new, recs, valid = unified_estimator.deploy_frame(objs, {0: [('R', float('nan'))]}, W_IMG, H_IMG)
        self.assertEqual(recs[(0, 'R')]['decision'], 'failed')
        new, recs, valid = unified_estimator.deploy_frame(objs, {0: [('R', 141.23456)]}, W_IMG, H_IMG)
        self.assertEqual(recs[(0, 'R')]['decision'], 'moved')
        self.assertAlmostEqual(edge_x(new[0]['points'], 'R'), 141.235, places=3)
        new, recs, valid = unified_estimator.deploy_frame(objs, {0: [('R', 140.0004)]}, W_IMG, H_IMG)
        self.assertEqual(recs[(0, 'R')]['decision'], 'unchanged_after_rounding')


def painted(polygons):
    image = Image.new('L', (W_IMG, H_IMG), 0)
    draw = ImageDraw.Draw(image)
    for p in polygons:
        draw.polygon([(int(np.floor(x)), int(np.floor(y))) for x, y in p], fill=255, outline=255)
    out = np.zeros((H_IMG, W_IMG, 3), np.uint8)
    out[np.asarray(image) > 0] = (200, 90, 10)
    return out


PASSES = ('completion_targets', 'solar_n_targets', 'hot_hidden_targets')


def run_passes(frame, objs, image, completion=True, solar_n=True, hot_hidden=True, families='NONE'):
    seen = {name: [] for name in PASSES}
    enabled = dict(completion_targets=completion, solar_n_targets=solar_n, hot_hidden_targets=hot_hidden)

    def wrap(name):
        real = getattr(unified_estimator, name)

        def call(*args, **kw):
            res = real(*args, **kw) if enabled[name] else []
            seen[name].extend(res)
            return res
        return call
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / KEY
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        with mock.patch.object(unified_estimator, 'is_pseudo_colour', return_value=True), \
                mock.patch.object(hidden_lattice, 'frame_census', return_value=frame), \
                mock.patch.object(u_seam, 'components', return_value=dict(COMP)), \
                mock.patch.object(u_seam, 'seam_components', return_value={}), \
                mock.patch.object(unified_estimator, 'fixed_parts_all', side_effect=fixed), \
                mock.patch.object(unified_estimator, 'completion_targets', side_effect=wrap('completion_targets')), \
                mock.patch.object(unified_estimator, 'solar_n_targets', side_effect=wrap('solar_n_targets')), \
                mock.patch.object(unified_estimator, 'hot_hidden_targets', side_effect=wrap('hot_hidden_targets')), \
                mock.patch.object(unified_estimator, 'PLACED_FAMILIES', families.split(',')):
            out, rep = unified_estimator.apply(tmp, {KEY: objs}, {KEY: objs}, {KEY: {}}, STATE)
    return out, rep, seen


def run_completion(frame, objs, image, completion=True, families='NONE'):
    out, rep, _ = run_passes(frame, objs, image, completion=completion, solar_n=False, hot_hidden=False,
                            families=families)
    return out, rep


def vu_frame(labels=('hotspot', 'solar_panel')):
    """m0 | m1 in a row, a 2-column black run between them and black right of m1; R edges Vu, B edges N in cell 160."""
    tb = dict(B=('N', 160))
    mods = {0: mod(100.5, 140.5, 100.5, 160.8, cls=dict(L='V', R='Vu'), n=dict(L=100), tb=dict(tb), label=labels[0]),
            1: mod(143.5, 190.5, 100.5, 160.8, cls=dict(L='V', R='Vu'), n=dict(L=143), tb=dict(tb), label=labels[1])}
    objs = [dict(label=labels[0], points=quad(100.5, 140.5, 100.5, 160.8), reason='x'),
            dict(label=labels[1], points=quad(143.5, 190.5, 100.5, 160.8), reason='x')]
    return dict(mods=mods, right={0: 1}, left={1: 0}), objs, painted([o['points'] for o in objs])


class Completion(unittest.TestCase):
    def test_flat_cell_target_sides(self):
        f = unified_estimator.flat_cell_target
        self.assertAlmostEqual(f(10, 'R'), 10.6)
        self.assertAlmostEqual(f(10, 'B'), 10.6)
        self.assertAlmostEqual(f(10, 'L'), 10.4)
        self.assertAlmostEqual(f(10, 'T'), 10.4)

    def test_flat_cell_target_is_the_place_batch_quantile_of_the_truncated_cell(self):
        for side in 'RBLT':
            # a nearly flat cavity (variance 1e8) truncated to the cell [0, 1), in outward coordinates
            own = (0.5, 1e8, 0.0, 1.0) if side in 'RB' else (-0.5, 1e8, -1.0, 0.0)
            x = unified_estimator.place_batch([dict(side=side, q=0.0, own=own, mode='none')])[0]
            self.assertAlmostEqual(x, unified_estimator.flat_cell_target(0, side), places=3, msg=side)

    def test_hot_N_moves_solar_N_stays(self):
        frame, objs, image = vu_frame()
        for md in frame['mods'].values():  # hidden R edges leave the N bottom edges as the only completion candidates
            md['cls']['R'] = 'H'
        objs2 = [dict(o, points=o['points']) for o in objs]
        out, rep = run_completion(frame, objs2, image)
        new = out[KEY]
        self.assertAlmostEqual(edge_x(new[0]['points'], 'B'), 160.6, places=3)
        self.assertEqual(new[1]['points'], objs[1]['points'])
        self.assertEqual(rep['completion']['by_family_decision'], {'Nh|moved': 1})
        self.assertEqual(rep['completion']['edges_moved'], 1)
        self.assertAlmostEqual(rep['completion']['mean_abs_move_moved'], 0.2, places=3)
        self.assertEqual([o['label'] for o in new], [o['label'] for o in objs])

    def test_hot_G_overrides_the_placement_solar_G_keeps_it(self):
        for label in ('hotspot', 'solar_panel'):
            mods = {0: mod(100.5, 140.5, 100.5, 160.5, cls=dict(L='V', R='G'), n=dict(L=100, R=140), label=label),
                    1: mod(143.5, 190.5, 100.5, 160.5, cls=dict(L='H', R='V'), n=dict(L=None, R=190),
                           label='solar_panel')}
            mods[0]['gw'] = {'R': 2}
            frame = dict(mods=mods, right={0: 1}, left={1: 0})
            objs = [dict(label=label, points=quad(100.5, 140.5, 100.5, 160.5), reason='x'),
                    dict(label='solar_panel', points=quad(143.5, 190.5, 100.5, 160.5), reason='x')]
            image = painted([o['points'] for o in objs])
            base, base_rep = run_completion(frame, objs, image, completion=False, families='G')
            out, rep = run_completion(frame, objs, image, families='G')
            placed_x = edge_x(base[KEY][0]['points'], 'R')
            self.assertNotAlmostEqual(placed_x, 140.6, places=2)
            if label == 'hotspot':
                self.assertAlmostEqual(edge_x(out[KEY][0]['points'], 'R'), 140.6, places=3)
                self.assertEqual(rep['completion']['by_family_decision'], {'Gh|moved': 1})
            else:
                self.assertAlmostEqual(edge_x(out[KEY][0]['points'], 'R'), placed_x, places=3)
                self.assertEqual(rep['completion']['by_family_decision'], {})
            self.assertEqual(rep['by_family_decision'], base_rep['by_family_decision'])

    def test_completion_vu_both_labels(self):
        frame, objs, image = vu_frame()
        for md in frame['mods'].values():  # no N bottom edges: the Vu edges are the only completion targets
            md['tb'] = {}
            md['vis'] = dict(T=0.0, B=0.0, L=0.0, R=0.0)
        out, rep = run_completion(frame, objs, image)
        new = out[KEY]
        self.assertAlmostEqual(edge_x(new[0]['points'], 'R'), 140.6, places=3)
        self.assertAlmostEqual(edge_x(new[1]['points'], 'R'), 190.6, places=3)
        self.assertEqual(rep['completion']['by_family_decision'], {'Vc|moved': 2})
        self.assertEqual(rep['completion']['vu_read'], 2)

    def test_unread_vu_is_recorded_and_kept(self):
        frame, objs, image = vu_frame()
        for md in frame['mods'].values():
            md['tb'] = {}
        # black pixels just inside m0's R edge in row 110: that row cannot be read from inside
        image[110, 138:141] = 0
        out, rep = run_completion(frame, objs, image)
        self.assertEqual(out[KEY][0]['points'], objs[0]['points'])
        self.assertEqual(rep['completion']['vu_unread_by_reason'], {'not_read': 1})
        self.assertEqual(rep['completion']['by_family_decision'], {'Vc|moved': 1, 'Vc|unread_not_read': 1})

    def test_completion_cap_and_invalid_keep(self):
        frame, objs, image = vu_frame()
        for md in frame['mods'].values():
            md['cls']['R'] = 'H'
        # cap: the current bottom edge is 4.2 px from its cell target
        far = [dict(objs[0], points=quad(100.5, 140.5, 100.5, 164.8)), objs[1]]
        out, rep = run_completion(frame, far, image)
        self.assertEqual(out[KEY][0]['points'], far[0]['points'])
        self.assertEqual(rep['completion']['by_family_decision'], {'Nh|cap': 1})
        # invalid: m0 is 1.4 px tall and stays far below MIN_SIDE_FRAC of the frame's median side (valid_quad)
        tiny = [dict(objs[0], points=quad(100.5, 140.5, 100.5, 101.9)), objs[1]]
        frame['mods'][0]['tb'] = dict(B=('N', 101))
        out, rep = run_completion(frame, tiny, painted([o['points'] for o in tiny]))
        self.assertEqual(out[KEY][0]['points'], tiny[0]['points'])
        self.assertEqual(rep['completion']['by_family_decision'], {'Nh|invalid': 1})

    def test_completion_leaves_the_placement_fields_unchanged(self):
        frame, objs, image = vu_frame()
        out_off, rep_off = run_completion(frame, objs, image, completion=False, families='V')
        out_on, rep_on = run_completion(frame, objs, image, families='V')
        self.assertEqual({k: v for k, v in rep_on.items() if k != 'completion'},
                         {k: v for k, v in rep_off.items() if k != 'completion'})
        self.assertTrue(rep_on['completion']['edges_moved'] > 0)
        out2, rep2 = run_completion(frame, objs, image, completion=False)
        self.assertEqual(out2, {KEY: objs})
        self.assertEqual(rep2['targets'], 0)


def all_passes_frame():
    """``frame_row_col`` plus the ``vu_frame`` pair as m3 | m4; m0 and m3 hotspot; the image paints only m3 and m4."""
    fr = frame_row_col()
    mods = dict(fr['mods'])
    tb = dict(B=('N', 160))
    mods[3] = mod(300.5, 340.5, 100.5, 160.8, cls=dict(L='V', R='Vu'), n=dict(L=300), tb=dict(tb), label='hotspot')
    mods[4] = mod(343.5, 390.5, 100.5, 160.8, cls=dict(L='V', R='Vu'), n=dict(L=343), tb=dict(tb), label='solar_panel')
    mods[0]['label'] = 'hotspot'
    frame = dict(mods=mods, right={0: 1, 3: 4}, left={1: 0, 4: 3})
    objs = objects(m0='hotspot') + [dict(label='hotspot', points=quad(300.5, 340.5, 100.5, 160.8), reason='x'),
                                    dict(label='solar_panel', points=quad(343.5, 390.5, 100.5, 160.8), reason='x')]
    return frame, objs, painted([o['points'] for o in objs[3:]])


def changed_edges(a, b):
    out = set()
    for m, (x, y) in enumerate(zip(a, b)):
        if x['points'] == y['points']:
            continue
        found = False
        for side in 'LRTB':
            if edge_x(x['points'], side) != edge_x(y['points'], side):
                out.add((m, side))
                found = True
        if not found:
            out.add((m, '?'))
    return out


class LaterPasses(unittest.TestCase):
    def test_offset_constant(self):
        self.assertEqual(unified_estimator.HOT_HIDDEN_OFFSET, 0.10)

    def test_solar_N_goes_to_the_placement_and_hot_N_stays_at_the_completion_target(self):
        frame, objs, image = all_passes_frame()
        base, rep0, _ = run_passes(frame, objs, image, solar_n=False, hot_hidden=False)
        out, rep, seen = run_passes(frame, objs, image, hot_hidden=False)
        ns = seen['solar_n_targets']
        self.assertEqual([(m, side) for m, side, _ in ns], [(4, 'B')])
        self.assertEqual(rep['solar_n']['by_decision'], {'moved': 1})
        self.assertEqual(changed_edges(base[KEY], out[KEY]), {(4, 'B')})
        self.assertAlmostEqual(edge_x(out[KEY][4]['points'], 'B'), float(ns[0][2]), places=3)
        self.assertNotAlmostEqual(edge_x(out[KEY][4]['points'], 'B'), 160.8, places=1)
        self.assertAlmostEqual(edge_x(out[KEY][3]['points'], 'B'), 160.6, places=3)
        self.assertEqual(rep['solar_n']['edges_moved'], 1)
        self.assertEqual(rep['completion'], rep0['completion'])

    def test_solar_N_target_equals_place_items_of_the_same_frame_solve(self):
        frame, objs, image = all_passes_frame()
        fs = u_seam.frame_struct(KEY, frame)
        post, diag, _, sols = unified_estimator.solve_frame(dict(fs, mods=fs['allm']), COMP, *fixed(fs, None),
                                                            {'x': None, 'y': None})
        E = unified_estimator.frame_edges(KEY, frame, fs)
        labels = {m: objs[m]['label'] for m in fs['allm']}
        t = unified_estimator.solar_n_targets(E, post, sols, labels)
        self.assertEqual([(m, s) for m, s, _ in t], [(4, 'B')])
        e = [e for e in E if (e['m'], e['side']) == (4, 'B')][0]
        self.assertEqual(t[0][2], float(unified_estimator.place_items(post, sols, [(4, 'B', e['nb'], e['nbs'])],
                                                                      labels.get)[0]))

    def test_hot_hidden_offset_moves_q0_hot_edges_outward_and_nothing_else(self):
        frame, objs, image = all_passes_frame()
        base, rep0, _ = run_passes(frame, objs, image, solar_n=False, hot_hidden=False, families='S2')
        out, rep, seen = run_passes(frame, objs, image, solar_n=False, families='S2')
        hh = seen['hot_hidden_targets']
        self.assertTrue(hh)
        self.assertTrue(all(objs[m]['label'] == 'hotspot' for m, _, _ in hh))
        self.assertEqual(rep['hot_offset']['by_decision'], {'moved': len(hh)})
        edges = {(m, side) for m, side, _ in hh}
        self.assertEqual(changed_edges(base[KEY], out[KEY]), edges)
        for m, s, target in hh:
            sign = 1 if s in 'RB' else -1
            self.assertAlmostEqual(edge_x(out[KEY][m]['points'], s) - edge_x(base[KEY][m]['points'], s),
                                   sign * 0.1, places=3)
        self.assertEqual(rep['hot_offset']['edges_moved'], len(hh))
        self.assertEqual(rep['hot_offset']['offset'], 0.1)
        for k in rep0:
            if k != 'hot_offset':
                self.assertEqual(rep[k], rep0[k], k)

    def test_hot_hidden_offset_skips_hot_next_to_hot(self):
        frame, objs, image = all_passes_frame()
        _, _, seen_a = run_passes(frame, objs, image, solar_n=False, families='S2')
        objs_b = [dict(o, label='hotspot') if i == 1 else o for i, o in enumerate(objs)]
        frame_b = {**frame, 'mods': {**frame['mods'], 1: dict(frame['mods'][1], label='hotspot')}}
        _, _, seen_b = run_passes(frame_b, objs_b, image, solar_n=False, families='S2')
        ea = {(m, side) for m, side, _ in seen_a['hot_hidden_targets']}
        eb = {(m, side) for m, side, _ in seen_b['hot_hidden_targets']}
        self.assertIn((0, 'R'), ea)
        self.assertNotIn((0, 'R'), eb)
        self.assertTrue(eb < ea)

    def test_hot_hidden_offset_only_moves_moved_hidden_families(self):
        frame, objs, image = all_passes_frame()
        _, _, seen = run_passes(frame, objs, image, families='NONE')
        self.assertEqual(seen['hot_hidden_targets'], [])
        out, rep, _ = run_passes(frame, objs, image, families='V')
        self.assertEqual(rep['hot_offset']['by_decision'], {})

    def test_each_later_pass_leaves_every_earlier_output_identical(self):
        frame, objs, image = all_passes_frame()
        runs = {}
        for name, kw in (('comp', dict(solar_n=False, hot_hidden=False)), ('sn', dict(hot_hidden=False)),
                         ('hh', dict(solar_n=False)), ('both', {})):
            runs[name] = run_passes(frame, objs, image, families='S2,V', **kw)
        def points(name):
            return runs[name][0][KEY]
        ns = {(m, side) for m, side, _ in runs['sn'][2]['solar_n_targets']}
        hh = {(m, side) for m, side, _ in runs['hh'][2]['hot_hidden_targets']}
        self.assertTrue(ns and hh)
        self.assertEqual(changed_edges(points('comp'), points('sn')), ns)
        self.assertEqual(changed_edges(points('comp'), points('hh')), hh)
        self.assertEqual(changed_edges(points('sn'), points('both')), hh)
        self.assertEqual(changed_edges(points('comp'), points('both')), ns | hh)
        # untouched objects must serialize to the same JSON: == would not tell 140 from 140.0
        import json
        for name, later in (('sn', ns), ('hh', hh), ('both', ns | hh)):
            for m, (a, b) in enumerate(zip(points('comp'), points(name))):
                if not any(mm == m for mm, _ in later):
                    self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        for name in ('sn', 'hh', 'both'):
            rep, ref = dict(runs[name][1]), dict(runs['comp'][1])
            for d in (rep, ref):
                d.pop('solar_n')
                d.pop('hot_offset')
            self.assertEqual(rep, ref)

    def test_later_passes_without_the_completion_pass(self):
        frame, objs, image = all_passes_frame()
        out, rep, seen = run_passes(frame, objs, image, completion=False, families='S2')
        self.assertEqual(rep['completion']['by_family_decision'], {})
        self.assertTrue(seen['solar_n_targets'] and seen['hot_hidden_targets'])
        self.assertEqual([o['label'] for o in out[KEY]], [o['label'] for o in objs])

    def test_cap_and_invalid_keep_the_coordinate(self):
        frame, objs, image = all_passes_frame()
        # the solar_panel N placement of m4.B lies in its cell [160, 161]: 4.8 to 5.8 px from 165.8 (cap); moving B
        # from 162.5 leaves m4 2 to 3 px tall, below MIN_SIDE_FRAC of the frame's median side 43.5 px (invalid)
        for geometry, decision in ((quad(343.5, 390.5, 100.5, 165.8), 'cap'),
                                   (quad(343.5, 390.5, 158.0, 162.5), 'invalid')):
            cur = list(objs)
            cur[4] = dict(objs[4], points=geometry)
            out, rep, _ = run_passes(frame, cur, painted([o['points'] for o in cur[3:]]), completion=False,
                                     hot_hidden=False)
            self.assertEqual(out[KEY][4]['points'], cur[4]['points'], decision)
            self.assertEqual(rep['solar_n']['by_decision'], {decision: 1})
            self.assertEqual(rep['solar_n']['edges_moved'], 0)
        out, rep, _ = run_passes(frame, objs, image, solar_n=False, families='S2')
        self.assertTrue(set(rep['hot_offset']['by_decision']) <= {'moved', 'unchanged_after_rounding'})


class FlatCellTarget(unittest.TestCase):
    def test_single_flat_cell_target(self):
        self.assertEqual(unified_estimator.flat_cell_target.__module__, unified_estimator.__name__)
        self.assertEqual(sum(1 for line in Path(unified_estimator.__file__).read_text().splitlines()
                            if line.startswith('def flat_cell_target')), 1)
        f = unified_estimator.flat_cell_target
        self.assertAlmostEqual(f(139, 'R'), 139.6)
        self.assertAlmostEqual(f(139, 'B'), 139.6)
        self.assertAlmostEqual(f(139, 'L'), 139.4)
        self.assertAlmostEqual(f(139, 'T'), 139.4)


if __name__ == '__main__':
    unittest.main()
