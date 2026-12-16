"""Places hidden pseudo-colour IR edges by the posterior of a Gaussian model of each table and axis.

Observations: module widths, revealed cells, detector coordinates with the hidden-lattice fixed part, gaps of merged
seams and alignment with the neighbours on the other axis; seam offsets have an AR(1) prior along chained seams.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.falsecolor import hidden_lattice, mask_cells


# conf_label configurations that apply places: NG_SCOPE on non-gated modules, SCOPE on gated modules
NG_STRATA = {'x': ('x:inner', 'x:inner+partner', 'x:opp+k2', 'x:opp+k3+', 'x:opp+partner'),
             'y': ('y:inner', 'y:inner+partner', 'y:opp+k2', 'y:opp+k3+', 'y:opp+partner')}
STRATA = {'x': ('x:opp+k3+', 'x:opp+partner', 'x:inner', 'x:inner+partner'), 'y': ('y:inner', 'y:inner+partner')}
SCOPE = [*STRATA['x'], *STRATA['y']]
NG_SCOPE = list(NG_STRATA['x'])
CAP = 3.0                         # px: a placement farther than this from the current edge is not applied
HOTSPOT_FACTOR = hidden_lattice.HOTSPOT_FACTOR
MIN_CATEGORY = 30
MIN_CATEGORIES = 2
REVEALED = ('S', 'V', 'G', 'N')   # classes with a cell read from the mask (legend: hidden_lattice.frame_census)
LOHI = {'x': ('L', 'R'), 'y': ('T', 'B')}


def mutual_pairs(lo, hi, a0, a1, tol: float = 4.0, ovl: float = 0.5) -> dict[int, int]:
    """Nearest one-to-one pairs {i: j}: ``|lo[j] - hi[i]| <= tol`` px, [a0, a1] overlap >= ``ovl`` of the shorter."""
    lo, hi, a0, a1 = (np.asarray(v, float) for v in (lo, hi, a0, a1))
    cand: dict[int, int] = {}
    for i in range(len(lo)):
        d = np.abs(lo - hi[i])
        d[i] = np.inf
        ov = np.minimum(a1, a1[i]) - np.maximum(a0, a0[i])
        ok = (d <= tol) & (ov >= ovl * np.minimum(a1 - a0, a1[i] - a0[i]))
        if ok.any():
            cand[i] = int(np.argmin(np.where(ok, d, np.inf)))
    back: dict[int, int] = {}
    for i, j in cand.items():
        if j not in back or abs(lo[j] - hi[i]) < abs(lo[j] - hi[back[j]]):
            back[j] = i
    return {i: j for j, i in back.items() if cand.get(i) == j}


def tb_class(mod: dict[str, Any], side: str) -> tuple[str, int | None]:
    """(class, cell) of a top or bottom edge."""
    if side in mod['tb']:
        return mod['tb'][side][0], int(mod['tb'][side][1])
    v = mod['vis'][side]
    if v >= mask_cells.VIS_HIDDEN:
        return 'Vu', None
    return ('H', None) if v < hidden_lattice.HIDDEN_MAX_VIS else ('P', None)


def column_neighbours(mods: dict[int, dict[str, Any]]) -> dict[int, int]:
    """Vertical neighbours {upper module: lower module} on the pre-snapping coordinates."""
    order = sorted(mods)
    if not order:
        return {}
    Lc, Rc, Tc, Bc = (np.array([mods[m]['pre'][s] for m in order]) for s in 'LRTB')
    return {order[i]: order[j] for i, j in mutual_pairs(Tc, Bc, Lc, Rc).items()}


def frame_struct(key: str, frame: dict[str, Any]) -> dict[str, Any]:
    """Index of one census frame; ``cls`` and ``cell`` cover all modules and sides, ``mods`` only the gated modules."""
    allm = frame['mods']
    mods = {m: md for m, md in allm.items() if md['gated']}
    nb = {'x': dict(frame['right']), 'y': column_neighbours(allm)}
    cls: dict[tuple, Any] = {}
    cell: dict[tuple, Any] = {}
    for m, md in allm.items():
        for s in 'LR':
            cls[(m, s)] = md['cls'][s]
            cell[(m, s)] = md['n'][s]
        for s in 'TB':
            cls[(m, s)], cell[(m, s)] = tb_class(md, s)
    return dict(key=key, mods=mods, allm=allm, nb=nb, cls=cls, cell=cell)


def edge_type(cls: str, merged: bool) -> str:
    """Offset type (key of ``psi``) of an edge in the width model."""
    if cls in ('V', 'Vu'):
        return 'O'
    if cls in ('G', 'N'):
        return 'G'
    if cls == 'S':
        return 'S'
    return 'T' if merged else 'O'


def merged_seam(fs, a: str, A: int, B: int) -> bool:
    lo, hi = LOHI[a]
    return (fs['cls'][(A, hi)] in ('H', 'P', 'S', 'Vu') and fs['cls'][(B, lo)] in ('H', 'P', 'S', 'Vu')
            and not (fs['cls'][(A, hi)] == 'S' and fs['cls'][(B, lo)] == 'S'))


def black_run(fs, a: str, A: int, B: int):
    """Black run (px, at most 3) between the facing edges of neighbours A -> B on axis ``a``; None if unknown."""
    lo, hi = LOHI[a]
    ca, cb = fs['cls'][(A, hi)], fs['cls'][(B, lo)]
    if ca in ('H', 'P', 'S') and cb in ('H', 'P', 'S'):
        return 0
    na, nb_ = fs['cell'][(A, hi)], fs['cell'][(B, lo)]
    if ca in ('V', 'G', 'N') and cb in ('V', 'G', 'N') and na is not None and nb_ is not None:
        return int(min(max(nb_ - na - 1, 0), 3))
    if a == 'x' and ca == 'G':
        gw = (fs['allm'][A].get('gw') or {}).get(hi)
        return None if gw is None else int(gw)
    if a == 'x' and cb == 'G':
        gw = (fs['allm'][B].get('gw') or {}).get(lo)
        return None if gw is None else int(gw)
    return None


def gap_model(counts: dict[int, int]) -> dict[str, Any]:
    """Interval-censored Gaussian MLE of the seam gap (px) from counts of black runs 0..3; ``gbar`` and ``s_g2`` are the
    mean and variance of the gap given a black run of 0 (a merged seam)."""
    gg = np.linspace(-4, 8, 2401)

    # P(black run | gap g), sub-pixel phase uniform: floor(g) - 1 px w.p. 1 - frac(g), else floor(g); clipped to 0..3
    def pb(g):
        fl = np.floor(g)
        fr = g - fl
        out = np.zeros((len(g), 4))
        for jj, w in ((fl, 1 - fr), (fl + 1, fr)):
            b = np.clip(jj - 1, 0, 3).astype(int)
            for k in range(4):
                out[:, k] += w * (b == k)
        return out
    PB = pb(gg)
    c = np.array([counts.get(k, 0) for k in range(4)], float)

    def nll(th):
        mu, ls = th
        s = np.exp(ls)
        w = norm.pdf(gg, mu, s)
        w = w / w.sum()
        p = np.clip(w @ PB, 1e-12, None)
        return -float(c @ np.log(p))
    r = minimize(nll, [1.0, 0.0], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-8, maxiter=4000))
    mu, s = r.x[0], float(np.exp(r.x[1]))
    w = norm.pdf(gg, mu, s)
    w = w / w.sum()
    pm = w * PB[:, 0]
    Pm = pm.sum()
    Eg = float((pm * gg).sum() / Pm)
    Vg = float((pm * gg ** 2).sum() / Pm - Eg ** 2)
    return dict(mu=float(mu), s=s, gbar=Eg, s_g2=Vg, p_merged=float(Pm),
                counts={int(k): int(v) for k, v in enumerate(c)})


def identified(gm: dict[str, Any]) -> bool:
    return sum(1 for v in gm['counts'].values() if v >= MIN_CATEGORY) >= MIN_CATEGORIES


def _mom_oneway(vals, gid) -> tuple[float, float]:
    vals = np.asarray(vals, float)
    if len(vals) < 3:
        return 0.0, float(np.var(vals)) if len(vals) else 0.0
    codes: dict[Any, int] = {}
    inv = np.array([codes.setdefault(str(g), len(codes)) for g in gid], dtype=int)
    return hidden_lattice.variance_components(vals, inv)


def components(FS: list[dict[str, Any]], lattice_mom: dict[str, Any], jcomp: dict[str, float]) -> dict[str, Any]:
    """Table-model components per axis from the census of all frames, plus the given hidden-lattice variances; an axis
    without an identified gap model or a gated module read on both sides gets only ``{a}_gap``, ``{a}_identified``."""
    out: dict[str, Any] = dict(tau2=[float(v) for v in lattice_mom['tau2']], s2_hl=float(lattice_mom['s2']),
                               s_d2=float(jcomp['s_d2']), s_e2=float(jcomp['s_e2']),
                               kappa=float(jcomp['kappa']), s_w2_J=float(jcomp['s_w2']))
    for a in 'xy':
        lo, hi = LOHI[a]
        cnt: Counter = Counter()
        for fs in FS:
            for A, B in fs['nb'][a].items():
                b = black_run(fs, a, A, B)
                if b is not None:
                    cnt[b] += 1
        gm = gap_model(cnt)
        rows = []
        for fs in FS:
            for m, md in fs['mods'].items():
                cl, ch = fs['cls'][(m, lo)], fs['cls'][(m, hi)]
                nl, nh = fs['cell'][(m, lo)], fs['cell'][(m, hi)]
                if cl in REVEALED and ch in REVEALED and nl is not None and nh is not None:
                    rows.append((fs['key'], md['comp'], float(nh - nl), edge_type(cl, True), edge_type(ch, True)))
        out[f'{a}_gap'] = gm
        out[f'{a}_identified'] = bool(identified(gm) and rows)
        if not out[f'{a}_identified']:
            continue
        # width (px between the two cells) = table mean + psi_G per narrow-gap edge + psi_S per snapped edge (OLS)
        W = np.array([r[2] for r in rows])
        tab = [(r[0], r[1]) for r in rows]
        tl = [r[3] for r in rows]
        th = [r[4] for r in rows]
        tabs = sorted(set(tab))
        ti = {t: i for i, t in enumerate(tabs)}
        X = np.zeros((len(rows), len(tabs) + 2))
        X[np.arange(len(rows)), [ti[t] for t in tab]] = 1.0
        X[:, len(tabs)] = np.array([t == 'G' for t in tl], float) + np.array([t == 'G' for t in th], float)
        X[:, len(tabs) + 1] = np.array([t == 'S' for t in tl], float) + np.array([t == 'S' for t in th], float)
        beta = np.linalg.lstsq(X, W, rcond=None)[0]
        resid = W - X @ beta
        dof = max(len(rows) - len(tabs) - 2, 1)
        s_w2 = max(float((resid ** 2).sum()) / dof - 2 * hidden_lattice.CELL_VARIANCE, 0.05)
        psi = {'O': 0.0, 'G': float(beta[len(tabs)]) if (X[:, len(tabs)] > 0).sum() >= 30 else 0.0,
               'S': float(beta[len(tabs) + 1]) if (X[:, len(tabs) + 1] > 0).sum() >= 30 else 0.0}
        tabmean = {t: float(beta[ti[t]]) for t in tabs}
        by_frame: dict[str, list[float]] = defaultdict(list)
        for t in tabs:
            by_frame[t[0]].append(tabmean[t])
        fmean = {k: float(np.mean(v)) for k, v in by_frame.items()}
        tm_all = np.array([tabmean[t] for t in tabs])
        vb = float(np.var(tm_all)) if len(tm_all) > 1 else 0.0
        out[f'{a}_mu0'] = float(np.median(tm_all)) if len(tm_all) else float(np.median(W))
        out[f'{a}_s_w2'] = s_w2
        out[f'{a}_tab_sd'] = float(np.sqrt(vb))
        out[f'{a}_n_cellcell'] = int(len(rows))
        out[f'{a}_n_tables'] = int(len(tabs))
        out[f'{a}_tabmean'] = {f'{k}|{c}': v for (k, c), v in tabmean.items()}
        out[f'{a}_framemean'] = fmean
        # psi_T: offset per H / P edge of a merged seam, from runs of such seams between two V, G or N cells
        num, den, nr = 0.0, 0.0, 0
        for fs in FS:
            prev = {v: k for k, v in fs['nb'][a].items()}
            for A in fs['mods']:
                if A in prev and merged_seam(fs, a, prev[A], A) and prev[A] in fs['mods']:
                    continue
                if fs['cls'][(A, lo)] not in ('V', 'G', 'N') or fs['cell'][(A, lo)] is None:
                    continue
                run = [A]
                cur = A
                ok = True
                while (cur in fs['nb'][a] and merged_seam(fs, a, cur, fs['nb'][a][cur])
                       and fs['cls'][(cur, hi)] in ('H', 'P') and fs['cls'][(fs['nb'][a][cur], lo)] in ('H', 'P')):
                    cur = fs['nb'][a][cur]
                    if cur not in fs['mods'] or len(run) > 30:
                        ok = False
                        break
                    run.append(cur)
                if not ok or len(run) < 2:
                    continue
                if fs['cls'][(cur, hi)] not in ('V', 'G', 'N') or fs['cell'][(cur, hi)] is None:
                    continue
                k = len(run)
                span = fs['cell'][(cur, hi)] - fs['cell'][(A, lo)]
                tabm = tabmean.get((fs['key'], fs['mods'][A]['comp']), fmean.get(fs['key'], np.nan))
                if not np.isfinite(tabm):
                    continue
                res = (span - k * tabm - psi[edge_type(fs['cls'][(A, lo)], True)]
                       - psi[edge_type(fs['cls'][(cur, hi)], True)] - (k - 1) * gm['gbar'])
                if abs(res) > 6 * k:
                    continue
                num += res
                den += 2 * (k - 1)
                nr += 1
        psi['T'] = num / den if den > 0 else 0.0
        out[f'{a}_psi'] = psi
        out[f'{a}_n_runs'] = nr
        # s_a2: within (frame, table, side) variance of the same-side cell differences of neighbours on the other axis
        other = 'y' if a == 'x' else 'x'
        diffs, gid = [], []
        for fs in FS:
            for A, C in fs['nb'][other].items():
                if A not in fs['mods'] or C not in fs['mods']:
                    continue
                for s in (lo, hi):
                    ca, cc = fs['cls'][(A, s)], fs['cls'][(C, s)]
                    na, nc = fs['cell'][(A, s)], fs['cell'][(C, s)]
                    if ca in ('V', 'G', 'N', 'S') and cc in ('V', 'G', 'N', 'S') and na is not None and nc is not None:
                        diffs.append(float(nc - na))
                        gid.append((fs['key'], fs['mods'][A]['comp'], s))
        diffs = np.array(diffs)
        if len(diffs) >= 10:
            _, vw = _mom_oneway(diffs, gid)
            out[f'{a}_s_a2'] = max(vw - 2 * hidden_lattice.CELL_VARIANCE, 0.02)
            out[f'{a}_n_align'] = int(len(diffs))
        else:
            out[f'{a}_s_a2'] = 1.0
            out[f'{a}_n_align'] = int(len(diffs))
    out['c'] = float(np.clip(out['kappa'] / max(out['s_w2_J'], 0.05), 0.0, 0.6)) if out['kappa'] > 0 else 0.0
    return out


def seam_components(FS: list[dict[str, Any]], comp: dict[str, Any]) -> dict[str, float]:
    """Per axis: mean ``{a}_hdet`` (px) of the pre-snapping gaps of hidden seams in a table and half their variance
    ``{a}_eta2`` (px^2, per-edge noise if facing edges err independently); AR(1) prior ``V`` (px^2) and ``rho``."""
    out: dict[str, float] = {}
    for a in 'xy':
        lo, hi = LOHI[a]
        d = []
        for fs in FS:
            for A, B in fs['nb'][a].items():
                if (A in fs['mods'] and B in fs['mods'] and fs['mods'][A]['comp'] == fs['mods'][B]['comp']
                        and fs['cls'][(A, hi)] in ('H', 'P') and fs['cls'][(B, lo)] in ('H', 'P')):
                    d.append(fs['allm'][B]['pre'][lo] - fs['allm'][A]['pre'][hi])
        d = np.array(d)
        out[f'{a}_eta2'] = float(max(np.var(d) / 2, 0.01)) if len(d) > 20 else 0.1
        out[f'{a}_hdet'] = float(np.mean(d)) if len(d) > 20 else 0.0
    out['V'] = float(max(comp['s2_hl'] - hidden_lattice.CELL_VARIANCE - 0.5 * (out['x_eta2'] + out['y_eta2']), 0.05))
    out['rho'] = float(np.clip(comp['s_d2'] / max(comp['s_d2'] + comp['s_e2'], 1e-9), 0.0, 0.95))
    return out


def fixed_parts(fs: dict[str, Any], lattice_b: dict[str, Any], cent_override: dict[int, Any] | None = None):
    """Hidden-lattice fixed part (px) per (module, side) of the gated modules, and the table centroids it used."""
    cent_l: dict[int, list] = defaultdict(list)
    for m, md in fs['mods'].items():
        cent_l[md['comp']].append((md['cx'], md['cy']))
    cent = {c: np.mean(v, 0) for c, v in cent_l.items()} if cent_override is None else cent_override
    keys: list = []
    rows: dict[str, list] = defaultdict(list)
    for m, md in fs['mods'].items():
        tx, ty = cent[md['comp']]
        for side in 'LRTB':
            axis = 0 if side in 'LR' else 1
            p = md['pre'][side]
            opp_vis = (fs['cls'][(m, mask_cells.OPPOSITE[side])] != 'S'
                       and md['vis'][mask_cells.OPPOSITE[side]] >= mask_cells.VIS_HIDDEN)
            along, across = (md['cy'], p) if axis == 0 else (md['cx'], p)
            for nm, v in (('key', fs['key']), ('comp', md['comp']), ('axis', axis), ('side', side),
                          ('opp', bool(opp_vis)), ('box', m), ('o', 0.0), ('p', p), ('along', along),
                          ('across', across), ('t_along', ty if axis == 0 else tx),
                          ('t_across', tx if axis == 0 else ty), ('mx', p if axis == 0 else md['cx']),
                          ('my', md['cy'] if axis == 0 else p)):
                rows[nm].append(v)
            keys.append((m, side))
    if not keys:
        return {}, cent
    R = {k: np.array(v, dtype=object if k in ('key', 'side') else bool if k == 'opp'
                     else int if k in ('comp', 'axis', 'box') else float) for k, v in rows.items()}
    f = hidden_lattice.bias_of(R, lattice_b)
    return {k: float(v) for k, v in zip(keys, f)}, cent


def fixed_parts_all(fs: dict[str, Any], lattice_b: dict[str, Any]):
    cg: dict[int, list] = defaultdict(list)
    ca: dict[int, list] = defaultdict(list)
    for m, md in fs['allm'].items():
        ca[md['comp']].append((md['cx'], md['cy']))
        if md['gated']:
            cg[md['comp']].append((md['cx'], md['cy']))
    cent = {c: np.mean(cg[c] if cg.get(c) else ca[c], 0) for c in ca}
    f, _ = fixed_parts(dict(fs, mods=fs['allm']), lattice_b, cent)
    return f, cent


def solve_table_axis(fs, comp, ms, a, f, cent_xy, fmu):
    """Posterior {(module, side): (mean, sd)} px of the ``a``-axis edges of the table modules ``ms``; {} if singular."""
    tau2 = np.maximum(np.array(comp['tau2'], float), 1e-6)
    V, rho = comp['V'], comp['rho']
    tx, ty = cent_xy
    lo, hi = LOHI[a]
    other = 'y' if a == 'x' else 'x'
    nM = len(ms)
    idx = {m: i for i, m in enumerate(ms)}
    eidx = lambda m, s: 2 * idx[m] + (0 if s == lo else 1)
    nbmap = fs['nb'][a]
    merged = {}
    for A in ms:
        B = nbmap.get(A)
        if B is not None and B in idx and merged_seam(fs, a, A, B):
            merged[A] = B
    mergedB = {B: A for A, B in merged.items()}
    # seam groups: one detector offset per H, P, Vu or S edge, shared by the two facing edges of a merged seam
    groups, gof = [], {}
    for m in ms:
        for s in (lo, hi):
            if fs['cls'][(m, s)] not in ('H', 'P', 'Vu', 'S') or (m, s) in gof:
                continue
            if s == hi and m in merged:
                B = merged[m]
                gof[(m, hi)] = gof[(B, lo)] = len(groups)
                groups.append(((m, hi), (B, lo)))
            elif s == lo and m in mergedB:
                A = mergedB[m]
                gof[(A, hi)] = gof[(m, lo)] = len(groups)
                groups.append(((A, hi), (m, lo)))
            else:
                gof[(m, s)] = len(groups)
                groups.append(((m, s),))
    # latent: (lo, hi) edge per module, group offsets, table shift u, slope v, width mean, x / y trends, alignment slope
    nG = len(groups)
    ne = 2 * nM
    iG = ne
    iU = ne + nG
    iV = iU + 1
    iMu = iV + 1
    iT1 = iMu + 1
    iT2 = iMu + 2
    iA = iMu + 3
    nz = iA + 1
    Hs, ys, ws = [], [], []

    def obs(coef, y, var):
        Hs.append(coef)
        ys.append(y)
        ws.append(1.0 / var)
    s_w2 = comp[f'{a}_s_w2']
    psi = comp[f'{a}_psi']
    gm = comp[f'{a}_gap']
    s_a2 = comp[f'{a}_s_a2']
    eta2 = comp[f'{a}_eta2']
    mdx = lambda m: fs['mods'][m]
    for m in ms:
        md = mdx(m)
        tl = edge_type(fs['cls'][(m, lo)], m in mergedB)
        th = edge_type(fs['cls'][(m, hi)], m in merged)
        dcx, dcy = (md['cx'] - tx) / 100.0, (md['cy'] - ty) / 100.0
        obs({eidx(m, hi): 1.0, eidx(m, lo): -1.0, iMu: -1.0, iT1: -dcx, iT2: -dcy},
            psi.get(tl, 0.0) + psi.get(th, 0.0), s_w2)
        for s in (lo, hi):
            cl = fs['cls'][(m, s)]
            n = fs['cell'][(m, s)]
            if cl in REVEALED and n is not None:
                obs({eidx(m, s): 1.0}, n + 0.5, hidden_lattice.CELL_VARIANCE)
    # detector: group mean of (edge - v w) - u - group offset = group mean of (pre + f)
    for g, members in enumerate(groups):
        coef = {iU: -1.0, iG + g: -1.0}
        yv = 0.0
        k = len(members)
        for (m, s) in members:
            md = mdx(m)
            w = ((md['cy'] - ty) if a == 'x' else (md['cx'] - tx)) / 100.0
            coef[eidx(m, s)] = coef.get(eidx(m, s), 0.0) + 1.0 / k
            coef[iV] = coef.get(iV, 0.0) - w / k
            yv += (md['pre'][s] + f[(m, s)]) / k
        obs(coef, yv, eta2 / k)
    for A, B in merged.items():
        obs({eidx(B, lo): 1.0, eidx(A, hi): -1.0}, gm['gbar'], max(gm['s_g2'], 0.01))
    for A, C in fs['nb'][other].items():
        if A in idx and C in idx:
            mA, mC = mdx(A), mdx(C)
            dpos = ((mC['cy'] - mA['cy']) if a == 'x' else (mC['cx'] - mA['cx'])) / 100.0
            for s in (lo, hi):
                obs({eidx(C, s): 1.0, eidx(A, s): -1.0, iA: -dpos}, 0.0, s_a2)
    H = np.zeros((len(Hs), nz))
    for i, coef in enumerate(Hs):
        for j, v in coef.items():
            H[i, j] += v
    y = np.array(ys)
    W = np.array(ws)
    A_ = H.T @ (H * W[:, None]) if len(Hs) else np.zeros((nz, nz))
    b_ = H.T @ (W * y) if len(Hs) else np.zeros(nz)
    Q0 = np.zeros((nz, nz))
    z0 = np.zeros(nz)
    # AR(1) prior (variance V, lag correlation rho) on the group offsets chained lo -> hi through each module
    link = {}
    for m in ms:
        gl, gh = gof.get((m, lo)), gof.get((m, hi))
        if gl is not None and gh is not None and gl != gh:
            link[gl] = gh
    prevg = {v: k for k, v in link.items()}
    seen: set = set()
    for g0 in range(nG):
        if g0 in prevg or g0 in seen:
            continue
        chain = [g0]
        while (chain[-1] in link and link[chain[-1]] not in seen and link[chain[-1]] not in chain
               and len(chain) < 200):
            chain.append(link[chain[-1]])
        seen.update(chain)
        L_ = len(chain)
        Qc = np.zeros((L_, L_))
        if L_ == 1:
            Qc[0, 0] = 1.0 / V
        else:
            c0 = 1.0 / (V * (1 - rho ** 2))
            for t_ in range(L_):
                Qc[t_, t_] = c0 * (1 + rho ** 2) if 0 < t_ < L_ - 1 else c0
                if t_ + 1 < L_:
                    Qc[t_, t_ + 1] = Qc[t_ + 1, t_] = -c0 * rho
        gi = [iG + g for g in chain]
        Q0[np.ix_(gi, gi)] += Qc
    for g in range(nG):
        if g not in seen:
            Q0[iG + g, iG + g] += 1.0 / V
    Q0[iU, iU] = 1.0 / tau2[0]
    Q0[iV, iV] = 1.0 / tau2[1]
    if fmu is not None and np.isfinite(fmu):
        Q0[iMu, iMu] = 1.0 / 100.0
        z0[iMu] = fmu
    else:
        Q0[iMu, iMu] = 1.0 / 400.0
        z0[iMu] = comp[f'{a}_mu0']
    Q0[iT1, iT1] = Q0[iT2, iT2] = Q0[iA, iA] = 1.0 / 4.0
    for m in ms:
        for s in (lo, hi):
            Q0[eidx(m, s), eidx(m, s)] += 1.0 / 900.0
            z0[eidx(m, s)] = mdx(m)['pre'][s]
    try:
        cov = np.linalg.inv(A_ + Q0)
    except np.linalg.LinAlgError:
        return {}
    mu = cov @ (b_ + Q0 @ z0)
    res = {}
    for m in ms:
        for s in (lo, hi):
            j = eidx(m, s)
            res[(m, s)] = (float(mu[j]), float(np.sqrt(max(cov[j, j], 0.0))))
    return res


def walk(cls_of, nxt, back, m: int, side: str):
    """Walk from ``m`` through ``side`` across unrevealed seams: (modules in the run, bound class, partner class)."""
    REV = ('S', 'V', 'G', 'N')
    chain = [m]
    cur = m
    partner = None
    while True:
        nb = nxt.get(cur)
        if nb is None:
            return len(chain), None, partner
        pc = cls_of(nb, back)
        if cur == m:
            partner = pc
        if cur == m and pc in REV:
            return len(chain), 'self', partner
        if pc in REV:
            return len(chain), 'X' + pc, partner
        chain.append(nb)
        cur = nb
        fc = cls_of(cur, side)
        if fc in REV:
            return len(chain), fc, partner
        if len(chain) > 40:
            return len(chain), None, partner


def conf_label(cls: str, axis: str, opp: str, far, k: int) -> str:
    """Configuration of an ``H`` / ``P`` edge from its opposite class and ``walk`` result; ``'revealed'`` otherwise."""
    if cls not in ('H', 'P'):
        return 'revealed'
    if opp == 'S':
        return f'{axis}:oppS'
    if opp in ('V', 'G', 'N'):
        if far == 'self':
            return f'{axis}:opp+partner'
        if far is None:
            return f'{axis}:opp+unbounded'
        return f'{axis}:opp+k2' if int(k) == 2 else f'{axis}:opp+k3+'
    if opp in ('H', 'P'):
        if far == 'self':
            return f'{axis}:inner+partner'
        if far is None:
            return f'{axis}:inner+unbounded'
        return f'{axis}:inner'
    return f'{axis}:oppVu'


def frame_targets(frame: dict[str, Any], scope: set[str]) -> list[tuple[int, str, str, str]]:
    """(module, side, axis, configuration) of gated modules' ``H`` / ``P`` edges whose configuration is in ``scope``."""
    mods = frame['mods']
    order = sorted(mods)
    below = column_neighbours(mods)
    above = {v: k for k, v in below.items()}
    right, left = frame['right'], frame['left']

    def cls_of(mm, s):
        md = mods[mm]
        return md['cls'][s] if s in 'LR' else tb_class(md, s)[0]
    out = []
    for m in order:
        if not mods[m]['gated']:
            continue
        for side in 'LRTB':
            axis = 'x' if side in 'LR' else 'y'
            c = cls_of(m, side)
            if c not in ('H', 'P'):
                continue
            oc = cls_of(m, mask_cells.OPPOSITE[side])
            nxt, back = (((right, 'L') if side == 'R' else (left, 'R')) if axis == 'x'
                         else ((below, 'T') if side == 'B' else (above, 'B')))
            k, far, _ = walk(cls_of, nxt, back, m, side)
            conf = conf_label(c, axis, oc, far, k)
            if conf in scope:
                out.append((m, side, axis, conf))
    return out


def median_side(objs: list[dict[str, Any]]) -> float:
    sides_all = [np.hypot(*(np.roll(np.asarray(o['points'], float), -1, 0) - np.asarray(o['points'], float)).T)
                 for o in objs if len(o['points']) == 4]
    return float(np.median(np.concatenate(sides_all))) if sides_all else 0.0


def place_module(objs_in, m: int, current, label: str, edges, width: int, height: int, med_side: float):
    """Move the listed edges of module ``m``: (points, {side: record}, valid), valid None if no edge was planned."""
    current = np.asarray(current, float)
    sides = mask_cells.sides_idx(current)
    q = current.copy()
    accepted: list = []
    recs: dict[str, dict[str, Any]] = {}
    for side, mu, sd in edges:
        axis = 0 if side in 'LR' else 1
        rec: dict[str, Any] = dict(neighbour='-', placement='-', target=float('nan'), move=float('nan'),
                                   decision='', x_cur=float('nan'))
        recs[side] = rec
        if sides is None or not (mu is not None and sd is not None and np.isfinite(mu) and np.isfinite(sd)):
            rec['decision'] = 'unsolved'
            continue
        ia, ib = sides[side]
        x_cur = float(0.5 * (current[ia, axis] + current[ib, axis]))
        target, placement = float(mu), 'mean'
        if label == 'hotspot':
            st = hidden_lattice.neighbour_state(objs_in, m, current, sides, side, float(mu) - x_cur)
            rec['neighbour'] = st
            if st in ('none', 'other'):
                target, placement = float(mu) + mask_cells.OUTWARD[side] * HOTSPOT_FACTOR * float(sd), 'mean+0.2533sd'
        rec.update(target=target, placement=placement, move=target - x_cur, x_cur=x_cur)
        if abs(target - x_cur) > CAP:
            rec['decision'] = 'cap'
            continue
        q[[ia, ib], axis] += target - x_cur
        accepted.append((ia, ib, axis, side))
        rec['decision'] = 'planned'
    valid = bool(accepted) and bool(mask_cells.valid_quad(q, current, width, height, med_side))
    new = current.copy()
    for ia, ib, axis, side in accepted:
        if not valid:
            recs[side]['decision'] = 'invalid'
            continue
        rounded = np.round(q[[ia, ib], axis], 3)
        if np.any(rounded != current[[ia, ib], axis]):
            new[[ia, ib], axis] = rounded
            recs[side]['decision'] = 'moved'
        else:
            recs[side]['decision'] = 'unchanged_after_rounding'
    for side, rec in recs.items():
        if sides is not None:
            ia, ib = sides[side]
            axis = 0 if side in 'LR' else 1
            rec['v0'], rec['v1'] = float(new[ia, axis]), float(new[ib, axis])
        else:
            rec['v0'] = rec['v1'] = float('nan')
    return new, recs, (valid if accepted else None)


def _apply_ng(view, out, census, FS, comp, params, rep) -> None:
    """Place the non-gated ``NG_SCOPE`` edges, solving each table over all its modules; updates ``out`` and ``rep``."""
    axes = ['x']
    rep['frames'] = len(census)
    rep['unidentified'] = [a for a in axes if not comp[f'{a}_identified']]
    live = [a for a in axes if comp[f'{a}_identified']]
    live_scope = {c for c in NG_SCOPE if c[0] in live}
    rows: list[dict[str, Any]] = []
    mods_n = 0
    new_out: dict[str, list[dict[str, Any]]] = {}
    for key in sorted(census):
        if key not in out:
            continue
        frame = census[key]
        fs = FS[key]
        allm = fs['allm']
        below = column_neighbours(allm)
        above = {v: k for k, v in below.items()}
        right, left = frame['right'], frame['left']

        def cls_of(mm, s, fs=fs):
            return fs['cls'][(mm, s)]
        tg: list[tuple[int, str, str, str]] = []
        for m in sorted(allm):
            if allm[m]['gated']:
                continue
            for side in 'LRTB':
                c = cls_of(m, side)
                if c not in ('H', 'P'):
                    continue
                axis = 'x' if side in 'LR' else 'y'
                nxt, back = (((right, 'L') if side == 'R' else (left, 'R')) if axis == 'x'
                             else ((below, 'T') if side == 'B' else (above, 'B')))
                k, far, _ = walk(cls_of, nxt, back, m, side)
                conf = conf_label(c, axis, cls_of(m, mask_cells.OPPOSITE[side]), far, k)
                if conf in live_scope:
                    tg.append((m, side, axis, conf))
        if not tg:
            continue
        objs = out[key]
        f, cent = fixed_parts_all(fs, params['b'])
        fsx = dict(fs, mods=allm)
        post: dict[tuple, tuple] = {}
        for cpt, axis in sorted({(allm[m]['comp'], axis) for m, _, axis, _ in tg}):
            ms = sorted(m for m, md in allm.items() if md['comp'] == cpt)
            post.update(solve_table_axis(fsx, comp, ms, axis, f, cent[cpt], comp.get(f'{axis}_framemean', {}).get(key)))
        image = cv2.imread(str(Path(view) / key))
        height, width = image.shape[:2]
        med = median_side(objs)
        new_objs = list(objs)
        changed = False
        by_m: dict[int, list] = defaultdict(list)
        for m, side, axis, conf in tg:
            if (m < len(objs) and len(objs[m]['points']) == 4
                    and mask_cells.sides_idx(np.asarray(objs[m]['points'], float)) is not None):
                by_m[m].append((side, axis, conf))
        for m in sorted(by_m):
            ents = sorted(by_m[m])
            current = np.asarray(objs[m]['points'], float)
            edges = [(side, *post.get((m, side), (float('nan'), float('nan')))) for side, _, _ in ents]
            new, recs, valid = place_module(objs, m, current, objs[m]['label'], edges, width, height, med)
            mods_n += 1
            rep['modules_invalid'] += int(valid is False)
            for (side, axis, conf), (_, mu, sd) in zip(ents, edges):
                rows.append(dict(key=key, m=m, side=side, axis=axis, conf=conf, mu=mu, sd=sd, **recs[side]))
            if any(rc['decision'] == 'moved' for rc in recs.values()):
                new_objs[m] = dict(objs[m], points=new.tolist())
                changed = True
        if changed:
            new_out[key] = new_objs
    out.update(new_out)
    dec = Counter(r['decision'] for r in rows)
    moved = [abs(r['move']) for r in rows if r['decision'] == 'moved']
    rep.update(targets=len(rows), by_decision=dict(dec),
               by_conf_decision={f'{c}|{d}': int(v) for (c, d), v in
                                   sorted(Counter((r['conf'], r['decision']) for r in rows).items())},
               hot_offsets=sum(1 for r in rows if r['placement'] == 'mean+0.2533sd'),
               mean_abs_move_moved=float(np.mean(moved)) if moved else None, modules=mods_n,
               images_changed=len(new_out), edges_moved=int(dec['moved']))


def apply(view, pre_built: dict[str, list[dict[str, Any]]], built: dict[str, list[dict[str, Any]]],
          records: dict[str, dict[str, Any]], state: dict[str, Any] | None) -> tuple:
    """Place the edges in ``SCOPE`` (gated modules) and ``NG_SCOPE`` (non-gated); returns (objects, report, ng_report).

    ``pre_built`` (the input of ``hidden_lattice.apply``) gives the census and ``built`` the edges to move; nothing
    moves unless ``state`` holds ``params`` and ``joint_components``."""
    ng_report: dict[str, Any] = dict(scope=NG_SCOPE, targets=0, by_decision={}, by_conf_decision={}, hot_offsets=0,
                                     mean_abs_move_moved=None, modules=0, modules_invalid=0, frames=0,
                                     images_changed=0, edges_moved=0, unidentified=[], skipped=None)
    report: dict[str, Any] = dict(scope=SCOPE, targets=0, by_decision={}, by_conf_decision={}, hot_offsets=0,
                                  mean_abs_move_moved=None, modules=0, modules_invalid=0, frames=0,
                                  images_changed=0, edges_moved=0, unidentified=[], skipped=None)
    out = dict(built)
    if not state or 'params' not in state or 'joint_components' not in state:
        report['skipped'] = ng_report['skipped'] = 'no_lattice_model'
        return out, report, ng_report
    view = Path(view)
    params = state['params']
    census: dict[str, dict[str, Any]] = {}
    for key in sorted(records):
        if key not in pre_built or not pre_built[key] or '/IR/' not in key or not is_pseudo_colour(view / key):
            continue
        census[key] = hidden_lattice.frame_census(view, key, pre_built[key], records[key])
    report['frames'] = len(census)
    FS = {k: frame_struct(k, census[k]) for k in sorted(census)}
    comp = components(list(FS.values()), params['mom'], state['joint_components'])
    comp.update(seam_components(list(FS.values()), comp))
    axes = ['x', 'y']
    report['unidentified'] = [a for a in axes if not comp[f'{a}_identified']]
    live = [a for a in axes if comp[f'{a}_identified']]
    live_scope = {c for c in SCOPE if c[0] in live}
    rows: list[dict[str, Any]] = []
    mods_n = 0
    new_out: dict[str, list[dict[str, Any]]] = {}
    for key in sorted(census):
        if key not in built:
            continue
        tg = frame_targets(census[key], live_scope)
        if not tg:
            continue
        fs = FS[key]
        objs = built[key]
        f, cent = fixed_parts(fs, params['b'])
        post: dict[tuple, tuple] = {}
        need = sorted({(fs['mods'][m]['comp'], axis) for m, _, axis, _ in tg})
        for cpt, axis in need:
            ms = sorted(m for m, md in fs['mods'].items() if md['comp'] == cpt)
            post.update(solve_table_axis(fs, comp, ms, axis, f, cent[cpt], comp.get(f'{axis}_framemean', {}).get(key)))
        image = cv2.imread(str(view / key))
        height, width = image.shape[:2]
        med = median_side(objs)
        new_objs = list(objs)
        changed = False
        by_m: dict[int, list] = defaultdict(list)
        for m, side, axis, conf in tg:
            if (m < len(objs) and len(objs[m]['points']) == 4
                    and mask_cells.sides_idx(np.asarray(objs[m]['points'], float)) is not None):
                by_m[m].append((side, axis, conf))
        for m in sorted(by_m):
            ents = sorted(by_m[m])
            current = np.asarray(objs[m]['points'], float)
            edges = [(side, *post.get((m, side), (float('nan'), float('nan')))) for side, _, _ in ents]
            new, recs, valid = place_module(objs, m, current, objs[m]['label'], edges, width, height, med)
            mods_n += 1
            report['modules_invalid'] += int(valid is False)
            for (side, axis, conf), (_, mu, sd) in zip(ents, edges):
                rc = recs[side]
                rows.append(dict(key=key, m=m, side=side, axis=axis, conf=conf, mu=mu, sd=sd, **rc))
            if any(rc['decision'] == 'moved' for rc in recs.values()):
                new_objs[m] = dict(objs[m], points=new.tolist())
                changed = True
        if changed:
            new_out[key] = new_objs
    out.update(new_out)
    _apply_ng(view, out, census, FS, comp, params, ng_report)
    dec = Counter(r['decision'] for r in rows)
    moved = [abs(r['move']) for r in rows if r['decision'] == 'moved']
    report.update(targets=len(rows), by_decision=dict(dec),
                  by_conf_decision={f'{c}|{d}': int(v) for (c, d), v in
                                   sorted(Counter((r['conf'], r['decision']) for r in rows).items())},
                  hot_offsets=sum(1 for r in rows if r['placement'] == 'mean+0.2533sd'),
                  mean_abs_move_moved=float(np.mean(moved)) if moved else None, modules=mods_n,
                  images_changed=len(new_out), edges_moved=int(dec['moved']))
    return out, report, ng_report
