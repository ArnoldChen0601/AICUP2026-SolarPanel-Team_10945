"""Places pseudo-colour IR edges by expectation propagation on a per-table Gaussian model censored by the mask.
The decision rule puts edge T at the root of 5 F_T(x) + q P(max(T, N) <= x) = 3 in outward coordinates, the first-order
optimum under the official score; N is the facing edge across, q = 1 when its module has the same predicted label."""
from __future__ import annotations

import copy
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri, ndtri_exp

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.falsecolor import hidden_lattice, mask_cells, u_seam


PLACED_FAMILIES = ['V', 'S', 'J', 'T', 'S2', 'NGY', 'U', 'G']
CELL_TAU = 0.6  # quantile of a revealed cell used as its target: the first-order optimum under the official score
HOT_LAW_PARTS = ('rev_N_g', 'rev_N_ng', 'rev_G_g', 'rev_G_ng')  # completion targets on hotspot modules only
VU_PARTS = ('rev_Vu_g', 'rev_Vu_ng')
HOT_HIDDEN_OFFSET = 0.10  # px, outward
HOT_HIDDEN_FAMILIES = ('J', 'T', 'S2', 'NGY', 'U')
N_PARTS = ('rev_N_g', 'rev_N_ng')
EM_ITERS = 3
OPP = {'T': 'B', 'B': 'T', 'L': 'R', 'R': 'L'}
CAP_U = u_seam.CAP  # px: a target farther from the current edge leaves the edge unchanged
PART_OF = {'rev_V_g': 'V', 'rev_V_ng': 'V', 'rev_G_g': 'G', 'rev_G_ng': 'G', 'rev_N_g': 'N', 'rev_N_ng': 'N',
           'junction_S': 'S', 'J': 'J', 'bridge': 'B',
           'translation': 'T', 'S2': 'S2', 'NG_X': 'NGX', 'NG_Y': 'NGY', 'unbounded': 'U', 'NG_unbounded': 'U'}


LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)
CELLV = 1.0 / 12.0  # px^2: variance of a position uniform in one cell


def _logphi(x):
    return -0.5 * x * x - LOG_SQRT_2PI


def tn_moments(m, v, lo, hi):
    """(log Z, mean, var) of N(m, v) truncated to [lo, hi], stable in the tails."""
    m = np.asarray(m, float); v = np.asarray(v, float)
    s = np.sqrt(v)
    a = (np.asarray(lo, float) - m) / s
    b = (np.asarray(hi, float) - m) / s
    a, b = np.broadcast_arrays(a, b)
    a = a.astype(float).copy(); b = b.astype(float).copy()
    logZ = np.empty_like(a)
    up = a > 0
    lw = b < 0
    mid = ~(up | lw)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        la, lb = log_ndtr(-a[up]), log_ndtr(-b[up])
        logZ[up] = la + np.log1p(-np.exp(np.minimum(lb - la, 0.0)) + 1e-300)
        la, lb = log_ndtr(a[lw]), log_ndtr(b[lw])
        logZ[lw] = lb + np.log1p(-np.exp(np.minimum(la - lb, 0.0)) + 1e-300)
        logZ[mid] = np.log(np.maximum(ndtr(b[mid]) - ndtr(a[mid]), 1e-300))
        ra = np.where(np.isfinite(a), np.exp(_logphi(np.where(np.isfinite(a), a, 0.0)) - logZ), 0.0)
        rb = np.where(np.isfinite(b), np.exp(_logphi(np.where(np.isfinite(b), b, 0.0)) - logZ), 0.0)
        aa = np.where(np.isfinite(a), a, 0.0); bb = np.where(np.isfinite(b), b, 0.0)
        d1 = ra - rb
        mean = m + s * d1
        var = v * (1.0 + aa * ra - bb * rb - d1 * d1)
    # lower bound: the variance formula cancels catastrophically far in the tails
    w = np.where(np.isfinite(b - a), (np.minimum(b, 1e6) - np.maximum(a, -1e6)) * s, np.inf)
    floor = np.where(np.isfinite(w), np.minimum(w * w / 12.0, v) * 1e-3, v * 1e-6)
    var = np.maximum(var, np.maximum(floor, 1e-12))
    return logZ, mean, var


def soft_moments(m, v):
    """(ok, mean, var) of a merged-seam gap d ~ N(m, v) times L(d) = clip(2 - d, 0, 1), the chance that facing edges
    d px apart at a uniform sub-pixel phase leave no black column; ``ok`` is False where m <= 1 - 8 sd (so L = 1)."""
    m = np.asarray(m, float); v = np.asarray(v, float)
    s = np.sqrt(v)
    A1 = (1.0 - m) / s
    A2 = (2.0 - m) / s
    phi1, phi2 = np.exp(_logphi(A1)), np.exp(_logphi(A2))
    P1, P2 = ndtr(A1), ndtr(A2)
    c0 = 2.0 - m
    T0 = P2 - P1
    T1 = phi1 - phi2
    T2 = T0 + A1 * phi1 - A2 * phi2
    T3 = (A1 ** 2 + 2) * phi1 - (A2 ** 2 + 2) * phi2
    Z = P1 + c0 * T0 - s * T1
    M1 = -phi1 + c0 * T1 - s * T2
    M2 = (P1 - A1 * phi1) + c0 * T2 - s * T3
    ok = (Z > 1e-10) & (A1 < 8.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        Et = np.where(ok, M1 / np.where(ok, Z, 1.0), 0.0)
        Et2 = np.where(ok, M2 / np.where(ok, Z, 1.0), 1.0)
    mean = m + s * Et
    var = np.maximum(v * (Et2 - Et * Et), 1e-9)
    # Z <= 1e-10 for a cavity far above d = 2, where M1 / Z and M2 / Z are unreliable: use N(m, v) truncated to d < 2
    far = (Z <= 1e-10)
    if far.any():
        _, mh, vh = tn_moments(m[far], v[far], -np.inf, 2.0)
        mean = np.where(far, 0.0, mean); var = np.where(far, 1.0, var)
        mean[far] = mh; var[far] = vh
        ok = ok | far
    return ok, mean, var


def build_table_axis(fs, comp, ms, a, f, cent_xy, fmu):
    """Linear-Gaussian model of the axis-``a`` edges of one table's modules ``ms`` and its censoring sites: a dict with
    ``Lam0``, ``h0`` (precision and information vector without the sites), ``edges`` {(m, side): latent index},
    ``intervals`` {index: [lo, hi]} (px), ``soft`` merged-seam (B.lo, A.hi) index pairs, ``bad`` empty intervals."""
    LOHI = u_seam.LOHI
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
    pairs = {}
    for A in ms:
        B = nbmap.get(A)
        if B is not None and B in idx:
            pairs[A] = B
            if u_seam.merged_seam(fs, a, A, B):
                merged[A] = B
    mergedB = {B: A for A, B in merged.items()}
    # one detector effect per H, P, Vu or S edge, shared by both edges of a merged seam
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
    # latent vector: lo and hi edge of each module, one effect per group, table offset u, tilt v, size mean mu,
    # size trends T1 (x) and T2 (y), alignment slope A; tilt, trends and slope are per 100 px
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
    ext_iv = {}

    def obs(coef, y, var):
        Hs.append(coef); ys.append(y); ws.append(1.0 / var)
    s_w2 = comp[f'{a}_s_w2']
    psi = comp[f'{a}_psi']
    gm = comp[f'{a}_gap']
    s_a2 = comp[f'{a}_s_a2']
    eta2 = comp[f'{a}_eta2']
    mdx = lambda m: fs['mods'][m]
    cells = {}
    for m in ms:
        md = mdx(m)
        tl = u_seam.edge_type(fs['cls'][(m, lo)], m in mergedB)
        th = u_seam.edge_type(fs['cls'][(m, hi)], m in merged)
        dcx, dcy = (md['cx'] - tx) / 100.0, (md['cy'] - ty) / 100.0
        obs({eidx(m, hi): 1.0, eidx(m, lo): -1.0, iMu: -1.0, iT1: -dcx, iT2: -dcy},
            psi.get(tl, 0.0) + psi.get(th, 0.0), s_w2)
        for s in (lo, hi):
            cl = fs['cls'][(m, s)]
            n = fs['cell'][(m, s)]
            if cl in u_seam.REVEALED and n is not None:
                cells[(m, s)] = int(n)
    # detector, per group: mean(edge - v w) - u - effect = mean(pre-junction coordinate + lattice fixed part f),
    # with w the position along the seam from the table centroid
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
    for A, B in pairs.items():
        obs({eidx(B, lo): 1.0, eidx(A, hi): -1.0}, gm['mu'], max(gm['s'] ** 2, 0.01))
    # neighbour in another table, with cell n: a Gaussian factor with the moments of n + U(0, 1) -/+ gap for a hi/lo
    # edge, and an exact interval, since at least one black column separates two tables
    inv = {v: k for k, v in nbmap.items()}
    for m in ms:
        for s, other_m, other_s in ((hi, nbmap.get(m), lo), (lo, inv.get(m), hi)):
            if other_m is None or other_m in idx:
                continue
            nP = fs['cell'].get((other_m, other_s))
            if nP is None:
                continue
            mean = nP + 0.5 - gm['mu'] if s == hi else nP + 0.5 + gm['mu']
            obs({eidx(m, s): 1.0}, mean, max(gm['s'] ** 2, 0.01) + CELLV)
            ext_iv[(m, s)] = (-np.inf, float(nP - 1)) if s == hi else (float(nP + 2), np.inf)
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
    # group effects along a chain linked through each module's lo and hi group get a stationary AR(1) prior
    # (variance V, lag correlation rho); unchained groups get N(0, V)
    link = {}
    for m in ms:
        gl, gh = gof.get((m, lo)), gof.get((m, hi))
        if gl is not None and gh is not None and gl != gh:
            link[gl] = gh
    prevg = {v: k for k, v in link.items()}
    seen = set()
    for g0 in range(nG):
        if g0 in prevg or g0 in seen:
            continue
        chain = [g0]
        while chain[-1] in link and link[chain[-1]] not in seen and link[chain[-1]] not in chain and len(chain) < 200:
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
    # prior variances in px^2 (tilt, trends and slope per 100 px)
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
    Lam0 = A_ + Q0
    h0 = b_ + Q0 @ z0
    intervals = defaultdict(lambda: [-np.inf, np.inf])
    soft = []
    for (m, s), n in cells.items():
        iv = intervals[eidx(m, s)]
        iv[0] = max(iv[0], float(n)); iv[1] = min(iv[1], float(n + 1))
    # a G edge in cell n with a black run of gw columns puts its H or P partner in cell n +/- (gw + 1)
    if a == 'x':
        for A, B in pairs.items():
            for (mm, s, other_m, other_s) in ((A, hi, B, lo), (B, lo, A, hi)):
                gw = (fs['allm'][mm].get('gw') or {}).get(s)
                if gw is None or fs['cls'][(mm, s)] != 'G' or (mm, s) not in cells or (other_m, other_s) in cells:
                    continue
                if fs['cls'][(other_m, other_s)] not in ('H', 'P'):
                    continue
                n_imp = cells[(mm, s)] + (int(gw) + 1 if s == hi else -(int(gw) + 1))
                iv = intervals[eidx(other_m, other_s)]
                iv[0] = max(iv[0], float(n_imp)); iv[1] = min(iv[1], float(n_imp + 1))
    # no black column at a merged seam, so floor(B.lo) <= floor(A.hi) + 1: bounds from a known cell, else a soft site
    for A, B in merged.items():
        if fs['cls'][(A, hi)] not in ('H', 'P', 'S') or fs['cls'][(B, lo)] not in ('H', 'P', 'S'):
            continue  # a Vu edge is visible, so black lies just outside it: the bound does not hold
        nA = cells.get((A, hi))
        nB = cells.get((B, lo))
        if nA is not None:
            intervals[eidx(B, lo)][1] = min(intervals[eidx(B, lo)][1], float(nA + 2))
        if nB is not None:
            intervals[eidx(A, hi)][0] = max(intervals[eidx(A, hi)][0], float(nB - 1))
        if nA is None and nB is None:
            soft.append((eidx(B, lo), eidx(A, hi)))
    for (mm, ss), (l_, h_) in ext_iv.items():
        if mm in idx:
            iv = intervals[eidx(mm, ss)]
            iv[0] = max(iv[0], float(l_)); iv[1] = min(iv[1], float(h_))
    # an empty interval means the censoring assumptions fail; solve_frame then gives this table-axis no marginals
    bad = sorted((int(j), float(l_), float(h_)) for j, (l_, h_) in intervals.items() if not (h_ > l_))
    edges = {(m, s): eidx(m, s) for m in ms for s in (lo, hi)}
    return dict(Lam0=Lam0, h0=h0, nz=nz, edges=edges, intervals=dict(intervals), soft=soft, pairs=pairs, merged=merged,
                cells=cells, lo=lo, hi=hi, bad=bad)


def ep_solve(T, max_iter=60, damp=0.6, tol=1e-6):
    """Damped parallel EP on the model ``T``: (mean, covariance, interval sites, iterations, converged), or None when
    a precision matrix is singular or an iterate is not finite. The interval sites hold ``iv_idx`` (latent indices),
    ``lo``, ``hi``, precision ``tau`` and precision times mean ``nu``; the soft sites are folded into the posterior."""
    Lam0, h0 = T['Lam0'], T['h0']
    iv_idx = np.array(sorted(T['intervals']), int)
    lo_ = np.array([T['intervals'][j][0] for j in iv_idx], float)
    hi_ = np.array([T['intervals'][j][1] for j in iv_idx], float)
    soft = T['soft']
    sB = np.array([b for b, _ in soft], int); sA = np.array([a for _, a in soft], int)
    tau_i = np.zeros(len(iv_idx)); nu_i = np.zeros(len(iv_idx))
    tau_s = np.zeros(len(soft)); nu_s = np.zeros(len(soft))
    conv = False
    it = 0
    Sig = None
    mu = None
    for it in range(1, max_iter + 1):
        Lam = Lam0.copy(); h = h0.copy()
        if len(iv_idx):
            Lam[iv_idx, iv_idx] += tau_i
            h[iv_idx] += nu_i
        if len(soft):
            for k in range(len(soft)):
                b, a_ = sB[k], sA[k]
                Lam[b, b] += tau_s[k]; Lam[a_, a_] += tau_s[k]; Lam[a_, b] -= tau_s[k]; Lam[b, a_] -= tau_s[k]
                h[b] += nu_s[k]; h[a_] -= nu_s[k]
        # multi-threaded BLAS makes a few table-axes converge differently, so pipeline.check_threads forbids it
        try:
            Sig = np.linalg.inv(Lam)
        except np.linalg.LinAlgError:
            return None
        mu = Sig @ h
        if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(np.diag(Sig)))):
            return None
        if not len(iv_idx) and not len(soft):
            conv = True
            break
        dmax = 0.0
        if len(iv_idx):
            vm = np.diag(Sig)[iv_idx]; mm = mu[iv_idx]
            with np.errstate(divide='ignore', invalid='ignore'):
                vc = 1.0 / (1.0 / vm - tau_i)
                okc = np.isfinite(vc) & (vc > 0)
                mc = vc * (mm / vm - nu_i)
            _, mt, vt = tn_moments(np.where(okc, mc, mm), np.where(okc, vc, vm), lo_, hi_)
            tn = np.maximum(1.0 / vt - 1.0 / np.where(okc, vc, vm), 0.0)
            nn = mt / vt - np.where(okc, mc, mm) / np.where(okc, vc, vm)
            tn = np.where(okc, tn, tau_i); nn = np.where(okc, nn, nu_i)
            new_t = damp * tn + (1 - damp) * tau_i; new_n = damp * nn + (1 - damp) * nu_i
            dmax = max(dmax,
                       float(np.max(np.abs(new_n / np.maximum(new_t, 1e-9) - nu_i / np.maximum(tau_i, 1e-9))
                                    * (tau_i > 0))) if len(iv_idx) else 0.0,
                       float(np.max(np.abs(new_t - tau_i))))
            tau_i, nu_i = new_t, new_n
        if len(soft):
            a_vec = np.zeros((len(soft), T['nz']))
            a_vec[np.arange(len(soft)), sB] = 1.0; a_vec[np.arange(len(soft)), sA] -= 1.0
            vm = np.einsum('ki,ij,kj->k', a_vec, Sig, a_vec); mm = a_vec @ mu
            with np.errstate(divide='ignore', invalid='ignore'):
                vc = 1.0 / (1.0 / vm - tau_s)
                okc = np.isfinite(vc) & (vc > 0)
                mc = vc * (mm / vm - nu_s)
            ok, mt, vt = soft_moments(np.where(okc, mc, mm), np.where(okc, vc, vm))
            tn = np.maximum(1.0 / vt - 1.0 / np.where(okc, vc, vm), 0.0)
            nn = mt / vt - np.where(okc, mc, mm) / np.where(okc, vc, vm)
            keep = okc & ok
            # L = 1 over the cavity (not ok): the site becomes flat (0); an improper cavity (okc False) keeps the site
            tn = np.where(keep, tn, np.where(okc & ~ok, 0.0, tau_s))
            nn = np.where(keep, nn, np.where(okc & ~ok, 0.0, nu_s))
            new_t = damp * tn + (1 - damp) * tau_s; new_n = damp * nn + (1 - damp) * nu_s
            dmax = max(dmax, float(np.max(np.abs(new_t - tau_s))), float(np.max(np.abs(new_n - nu_s))))
            tau_s, nu_s = new_t, new_n
        if dmax < tol:
            conv = True
            break
    Lam = Lam0.copy(); h = h0.copy()
    if len(iv_idx):
        Lam[iv_idx, iv_idx] += tau_i; h[iv_idx] += nu_i
    for k in range(len(soft)):
        b, a_ = sB[k], sA[k]
        Lam[b, b] += tau_s[k]; Lam[a_, a_] += tau_s[k]; Lam[a_, b] -= tau_s[k]; Lam[b, a_] -= tau_s[k]
        h[b] += nu_s[k]; h[a_] -= nu_s[k]
    try:
        Sig = np.linalg.inv(Lam)
    except np.linalg.LinAlgError:
        return None
    mu = Sig @ h
    sites = dict(iv_idx=iv_idx, lo=lo_, hi=hi_, tau=tau_i, nu=nu_i)
    return mu, Sig, sites, it, conv


def marginals(T, sol, tab=None):
    """Per edge (m, side) of ``T``: EP marginal ``mu``, ``var`` and cavity ``cm``, ``cv`` (interval site removed)."""
    mu, Sig, sites = sol[0], sol[1], sol[2]
    pos = {j: k for k, j in enumerate(sites['iv_idx'])}
    out = {}
    for key, j in T['edges'].items():
        v = float(Sig[j, j]); m = float(mu[j])
        rec = dict(mu=m, var=v, lo=np.nan, hi=np.nan, cm=m, cv=v, tab=tab, j=int(j))
        k = pos.get(j)
        if k is not None:
            t, n_ = sites['tau'][k], sites['nu'][k]
            cv = 1.0 / (1.0 / v - t) if (1.0 / v - t) > 1e-12 else 1e6
            cm = cv * (m / v - n_)
            rec.update(lo=float(sites['lo'][k]), hi=float(sites['hi'][k]), cm=float(cm), cv=float(cv))
        out[key] = rec
    return out


def log_interval_prob(a, b):
    """log(Phi(b) - Phi(a)) of standardized bounds, stable in both tails."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    out = np.empty(a.shape)
    up = a > 0
    lw = b < 0
    mid = ~(up | lw)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        la, lb = log_ndtr(-a[up]), log_ndtr(-b[up])
        out[up] = la + np.log1p(-np.exp(np.minimum(lb - la, 0.0)))
        la, lb = log_ndtr(a[lw]), log_ndtr(b[lw])
        out[lw] = lb + np.log1p(-np.exp(np.minimum(la - lb, 0.0)))
        out[mid] = np.log(np.maximum(ndtr(b[mid]) - ndtr(a[mid]), 0.0))
    return out


def tn_cdf(x, m, v, lo, hi):
    """CDF at ``x`` of N(m, v) truncated to [lo, hi], stable in the tails."""
    x, m, v, lo, hi = np.broadcast_arrays(*(np.asarray(t, float) for t in (x, m, v, lo, hi)))
    s = np.sqrt(v)
    a = (lo - m) / s
    b = (hi - m) / s
    z = np.clip((x - m) / s, a, b)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        lZ = log_interval_prob(a, b)
        lN = log_interval_prob(a, z)
        F = np.exp(lN - lZ)
    F = np.where(x <= lo, 0.0, np.where(x >= hi, 1.0, F))
    return np.clip(F, 0.0, 1.0)


def tn_quantile(tau, m, v, lo, hi):
    """``tau`` quantile of N(m, v) truncated to [lo, hi], stable in the tails."""
    tau, m, v, lo, hi = np.broadcast_arrays(*(np.asarray(t, float) for t in (tau, m, v, lo, hi)))
    s = np.sqrt(v)
    a = (lo - m) / s
    b = (hi - m) / s
    z = np.empty(a.shape)
    up = a > 0
    lw = b < 0
    mid = ~(up | lw)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        la, lb = log_ndtr(-a[up]), log_ndtr(-b[up])
        lS = la + np.log1p(-tau[up] * (1.0 - np.exp(np.minimum(lb - la, 0.0))))
        z[up] = -ndtri_exp(lS)
        la, lb = log_ndtr(a[lw]), log_ndtr(b[lw])
        r = np.exp(np.minimum(la - lb, 0.0))
        z[lw] = ndtri_exp(lb + np.log(r + tau[lw] * (1.0 - r)))
        Pa, Pb = ndtr(a[mid]), ndtr(b[mid])
        z[mid] = ndtri(np.clip(Pa + tau[mid] * (Pb - Pa), 1e-300, 1 - 1e-16))
    z = np.clip(z, a, b)
    return m + s * z


def rec_out(rec, side):
    """The edge's marginal as a truncated normal (mean, var, lo, hi) in outward coordinates (negated for L and T)."""
    sg = 1.0 if side in 'RB' else -1.0
    if np.isfinite(rec['lo']) or np.isfinite(rec['hi']):
        m, v, lo, hi = rec['cm'], rec['cv'], rec['lo'], rec['hi']
    else:
        m, v, lo, hi = rec['mu'], rec['var'], -np.inf, np.inf
    if sg > 0:
        return float(m), float(v), float(lo), float(hi)
    return float(-m), float(v), float(-hi), float(-lo)


def pair_joint(sols, rec_t, rec_n):
    """Joint cavity (mean, cov) of two edges of one solved table-axis, in image coordinates, or None."""
    if rec_t.get('tab') is None or rec_t.get('tab') != rec_n.get('tab') or rec_t['tab'] not in sols:
        return None
    mu, Sig, sites = sols[rec_t['tab']][0], sols[rec_t['tab']][1], sols[rec_t['tab']][2]
    jj = [rec_t['j'], rec_n['j']]
    S2 = Sig[np.ix_(jj, jj)]
    try:
        L2 = np.linalg.inv(S2)
    except np.linalg.LinAlgError:
        return None
    e2 = L2 @ mu[jj]
    pos = {int(j): k for k, j in enumerate(sites['iv_idx'])}
    for i, j in enumerate(jj):
        k = pos.get(int(j))
        if k is not None:
            L2[i, i] -= sites['tau'][k]
            e2[i] -= sites['nu'][k]
    if not (np.all(np.isfinite(L2)) and L2[0, 0] > 1e-9 and np.linalg.det(L2) > 1e-12):
        return None
    C = np.linalg.inv(L2)
    return C @ e2, C


GL_X, GL_W = np.polynomial.legendre.leggauss(40)


def _cond_log_interval(t, mT, vT, mN, vN, cTN, aN, bN):
    beta = cTN / vT
    mc = mN + beta * (t - mT)
    sc = np.sqrt(np.maximum(vN - beta * cTN, 1e-12))
    return log_interval_prob((aN - mc) / sc, (bN - mc) / sc)


def joint_terms(u, J):
    """(F_T(u), P(max(T, N) <= u)) of the joint spec ``J``: (T, N) normal truncated to [aT, bT] x [aN, bN]."""
    mT, vT, mN, vN, cTN, aT, bT, aN, bN = (J[k] for k in ('mT', 'vT', 'mN', 'vN', 'cTN', 'aT', 'bT', 'aN', 'bN'))
    sT = np.sqrt(vT)
    loT = np.where(np.isfinite(aT), aT, mT - 9 * sT)
    hiT = np.where(np.isfinite(bT), bT, mT + 9 * sT)

    def log_int(lo_, hi_, capN):
        w = np.maximum(hi_ - lo_, 0.0)
        t = lo_[None, :] + (GL_X[:, None] + 1.0) * 0.5 * w[None, :]
        lf = -0.5 * ((t - mT[None, :]) / sT[None, :]) ** 2
        bN_ = np.minimum(bN, capN) if capN is not None else bN
        lp = _cond_log_interval(t, mT[None, :], vT[None, :], mN[None, :], vN[None, :], cTN[None, :], aN[None, :],
                                bN_[None, :])
        L = np.log(GL_W)[:, None] + lf + lp + np.log(np.maximum(0.5 * w, 1e-300))[None, :]
        L = np.where(w[None, :] > 0, L, -np.inf)
        return L
    LD = log_int(loT, hiT, None)
    ref = np.max(LD, axis=0)
    ref = np.where(np.isfinite(ref), ref, 0.0)
    D = np.exp(LD - ref[None, :]).sum(0)
    hu = np.minimum(u, hiT)
    LF = log_int(loT, np.maximum(hu, loT), None)
    LM = log_int(loT, np.maximum(hu, loT), u)
    with np.errstate(invalid='ignore', divide='ignore'):
        FT = np.exp(LF - ref[None, :]).sum(0) / D
        PM = np.exp(LM - ref[None, :]).sum(0) / D
    FT = np.where(u >= hiT, 1.0, np.where(u <= loT, 0.0, FT))
    return np.clip(FT, 0.0, 1.0), np.clip(np.minimum(PM, FT), 0.0, 1.0)


def place_batch(specs, iters=56):
    """Image coordinate of each spec (given in outward coordinates) at the decision-rule root; nan for a None spec."""
    n = len(specs)
    out = np.full(n, np.nan)
    idx_none = [i for i, sp in enumerate(specs) if sp is not None and (sp['q'] <= 0 or sp['mode'] == 'none')]
    idx_j = [i for i, sp in enumerate(specs) if sp is not None and sp['q'] > 0 and sp['mode'] == 'joint']
    idx_i = [i for i, sp in enumerate(specs) if sp is not None and sp['q'] > 0 and sp['mode'] == 'indep']
    sg = np.array([1.0 if (sp is not None and sp['side'] in 'RB') else -1.0 for sp in specs])
    if idx_none:
        o = np.array([specs[i]['own'] for i in idx_none], float)
        out[idx_none] = tn_quantile(0.6, o[:, 0], o[:, 1], o[:, 2], o[:, 3])
    if idx_i:
        o = np.array([specs[i]['own'] for i in idx_i], float)
        nb = np.array([specs[i]['nb'] for i in idx_i], float)
        # independent T and N: the term is F_T F_N, and 0 <= F_N <= 1 puts the root between T's 0.5 and 0.6 quantiles
        lo_u = tn_quantile(0.5, o[:, 0], o[:, 1], o[:, 2], o[:, 3])
        hi_u = tn_quantile(0.6, o[:, 0], o[:, 1], o[:, 2], o[:, 3])
        for _ in range(iters):
            mid = 0.5 * (lo_u + hi_u)
            FT = tn_cdf(mid, o[:, 0], o[:, 1], o[:, 2], o[:, 3])
            FN = tn_cdf(mid, nb[:, 0], nb[:, 1], nb[:, 2], nb[:, 3])
            g = 5.0 * FT + FT * FN - 3.0
            lo_u = np.where(g < 0, mid, lo_u)
            hi_u = np.where(g < 0, hi_u, mid)
        out[idx_i] = 0.5 * (lo_u + hi_u)
    if idx_j:
        J = {k: np.array([specs[i]['joint'][k] for i in idx_j], float)
             for k in ('mT', 'vT', 'mN', 'vN', 'cTN', 'aT', 'bT', 'aN', 'bN')}
        sT = np.sqrt(J['vT'])
        lo_u = np.where(np.isfinite(J['aT']), J['aT'], J['mT'] - 9 * sT)
        hi_u = np.where(np.isfinite(J['bT']), J['bT'], J['mT'] + 9 * sT)
        for _ in range(iters):
            mid = 0.5 * (lo_u + hi_u)
            FT, PM = joint_terms(mid, J)
            g = 5.0 * FT + PM - 3.0
            lo_u = np.where(g < 0, mid, lo_u)
            hi_u = np.where(g < 0, hi_u, mid)
        out[idx_j] = 0.5 * (lo_u + hi_u)
    return sg * out


def joint_spec(rec_t, side_t, rec_n, side_n, sols):
    """Joint spec of edge ``rec_t`` and facing edge ``rec_n`` in the outward coordinates of ``side_t``, or None."""
    pj = pair_joint(sols, rec_t, rec_n)
    if pj is None:
        return None
    (m2, C) = pj
    sg = 1.0 if side_t in 'RB' else -1.0
    loT, hiT = ((rec_t['lo'], rec_t['hi']) if (np.isfinite(rec_t['lo']) or np.isfinite(rec_t['hi']))
                else (-np.inf, np.inf))
    loN, hiN = ((rec_n['lo'], rec_n['hi']) if (np.isfinite(rec_n['lo']) or np.isfinite(rec_n['hi']))
                else (-np.inf, np.inf))
    if sg > 0:
        aT, bT, aN, bN = loT, hiT, loN, hiN
        mT, mN = m2[0], m2[1]
    else:
        aT, bT, aN, bN = -hiT, -loT, -hiN, -loN
        mT, mN = -m2[0], -m2[1]
    return dict(mT=float(mT), vT=float(C[0, 0]), mN=float(mN), vN=float(C[1, 1]), cTN=float(C[0, 1]), aT=float(aT),
                bT=float(bT), aN=float(aN), bN=float(bN))


def make_spec(post, sols, m, side, nb, nbs, q):
    """Placement spec of edge (m, side) facing (nb, nbs) for ``place_batch``, or None when the edge has no marginal."""
    r = post.get((m, side))
    if r is None:
        return None
    sp = dict(side=side, q=float(q), own=rec_out(r, side), mode='none')
    if q > 0 and nb is not None:
        rn = post.get((nb, nbs))
        if rn is not None:
            js = joint_spec(r, side, rn, nbs, sols)
            if js is not None:
                sp.update(mode='joint', joint=js)
            else:
                sgo = 1.0 if side in 'RB' else -1.0
                # the neighbour in this edge's outward coordinates: rec_out reads only the sign of the side
                mN, vN, loN, hiN = rec_out(rn, 'R' if sgo > 0 else 'L')
                sp.update(mode='indep', nb=(mN, vN, loN, hiN))
        else:
            sp['q'] = 0.0
    return sp


def solve_frame(fs, comp, f, cent, fmu_of):
    """EP solve of every (table, axis) of ``fs['mods']``: (marginals by (m, side), diagnostics, models, solutions)."""
    mods = fs['mods']
    tabs = sorted({md['comp'] for md in mods.values()})
    need = [(c, a) for c in tabs for a in 'xy']
    out, diag, models, sols = {}, {}, {}, {}
    for cpt, a in sorted(set(need)):
        ms = sorted(m for m, md in mods.items() if md['comp'] == cpt)
        if not ms:
            continue
        T = build_table_axis(fs, comp, ms, a, f, cent[cpt], fmu_of.get(a))
        models[(cpt, a)] = T
        nE = len(T['edges'])
        if T['bad']:
            diag[(cpt, a)] = dict(it=0, conv=False, n_iv=len(T['intervals']), n_soft=len(T['soft']), n_edges=nE,
                                  fail='bad_interval', bad=T['bad'])
            continue
        sol = ep_solve(T)
        if sol is None:
            diag[(cpt, a)] = dict(it=-1, conv=False, n_iv=len(T['intervals']), n_soft=len(T['soft']), n_edges=nE,
                                  fail='singular')
            continue
        if not sol[4]:
            diag[(cpt, a)] = dict(it=sol[3], conv=False, n_iv=len(T['intervals']), n_soft=len(T['soft']), n_edges=nE,
                                  fail='not_converged')
            continue
        mg = marginals(T, sol, tab=(cpt, a))
        ok = all(np.isfinite(r['mu']) and np.isfinite(r['var']) and r['var'] > 0 and np.isfinite(r['cm'])
                 and np.isfinite(r['cv']) for r in mg.values())
        diag[(cpt, a)] = dict(it=sol[3], conv=True, n_iv=len(T['intervals']), n_soft=len(T['soft']), n_edges=nE,
                              fail=None if ok else 'nonfinite')
        if ok:
            out.update(mg)
            sols[(cpt, a)] = sol
    return out, diag, models, sols


def components_em(frames, comp, lat_b, n_iter=EM_ITERS):
    """EM refit of the size terms of ``comp``, a fit on cell differences; returns (components, history)."""
    comp0 = copy.deepcopy(comp)
    comp = copy.deepcopy(comp)
    hist = []
    keys = sorted(frames)
    for it in range(n_iter):
        acc = {(a, t): [] for a in 'xy' for t in ('O', 'G', 'S')}
        for key in keys:
            fs = u_seam.frame_struct(key, frames[key])
            fsx = dict(fs, mods=fs['allm'])
            f_a, cent_a = fixed_parts_all(fs, lat_b)
            fmu = {a: comp.get(f'{a}_framemean', {}).get(key) for a in 'xy'}
            post, _, _, _ = solve_frame(fsx, comp, f_a, cent_a, fmu)
            for m, md in fs['mods'].items():
                for a in 'xy':
                    lo, hi = u_seam.LOHI[a]
                    cl, ch = fs['cls'][(m, lo)], fs['cls'][(m, hi)]
                    if not (cl in u_seam.REVEALED and ch in u_seam.REVEALED
                            and fs['cell'][(m, lo)] is not None and fs['cell'][(m, hi)] is not None):
                        continue
                    for s, c in ((lo, cl), (hi, ch)):
                        r = post.get((m, s))
                        if r is None or not np.isfinite(r['lo']):
                            continue
                        _, mt, _ = tn_moments(r['cm'], r['cv'], r['lo'], r['hi'])
                        n = fs['cell'][(m, s)]
                        frac = float(mt) - n
                        f_out = frac if s in 'RB' else 1.0 - frac
                        t = u_seam.edge_type(c, True)
                        acc[(a, t)].append(f_out)
        d = {k: (float(np.mean(v)) - 0.5 if v else 0.0) for k, v in acc.items()}
        hist.append({f'{a}{t}': round(d[(a, t)], 4) for (a, t) in d}
                    | {f'n_{a}{t}': len(acc[(a, t)]) for (a, t) in acc})
        # d corrects the cell-difference fit comp0 for the in-cell positions, so it goes on comp0, not accumulated;
        # an outward shift dO of both edges widens a module by 2 dO
        for a in 'xy':
            dO = d[(a, 'O')]
            psi = dict(comp0[f'{a}_psi'])
            for t in ('G', 'S'):
                if psi.get(t, 0.0) != 0.0 or len(acc[(a, t)]) >= 30:
                    psi[t] = psi.get(t, 0.0) + d[(a, t)] - dO
            comp[f'{a}_psi'] = psi
            for nm in (f'{a}_tabmean', f'{a}_framemean'):
                if nm in comp0:
                    comp[nm] = {k: v + 2 * dO for k, v in comp0[nm].items()}
            comp[f'{a}_mu0'] = comp0[f'{a}_mu0'] + 2 * dO
    return comp, hist


def fixed_parts_all(fs, lattice_b):
    """Lattice fixed part in px (``hidden_lattice.bias_of``) of every census (m, side), and each table's centroid."""
    cg, ca = defaultdict(list), defaultdict(list)
    for m, md in fs['allm'].items():
        ca[md['comp']].append((md['cx'], md['cy']))
        if md['gated']:
            cg[md['comp']].append((md['cx'], md['cy']))
    cent = {c: np.mean(cg[c] if cg.get(c) else ca[c], 0) for c in ca}
    keys, rows = [], defaultdict(list)
    for m, md in fs['allm'].items():
        tx, ty = cent[md['comp']]
        for side in 'LRTB':
            axis = 0 if side in 'LR' else 1
            p = md['pre'][side]
            vo = md['vis'][OPP[side]]
            opp_vis = fs['cls'][(m, OPP[side])] != 'S' and vo >= mask_cells.VIS_HIDDEN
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


def conf_all(frame, fs):
    """{(m, side): (configuration, modules in the run, bound class, first partner class)} per H or P census edge."""
    mods = frame['mods']
    below = u_seam.column_neighbours(mods)
    above = {v: k for k, v in below.items()}
    right, left = frame['right'], frame['left']

    def cls_of(mm, s):
        return fs['cls'][(mm, s)]
    out = {}
    for m in sorted(mods):
        for side in 'LRTB':
            axis = 'x' if side in 'LR' else 'y'
            c = cls_of(m, side)
            if c not in ('H', 'P'):
                continue
            oc = cls_of(m, OPP[side])
            nxt, back = (((right, 'L') if side == 'R' else (left, 'R')) if axis == 'x'
                         else ((below, 'T') if side == 'B' else (above, 'B')))
            k, far, partner = u_seam.walk(cls_of, nxt, back, m, side)
            out[(m, side)] = (u_seam.conf_label(c, axis, oc, far, k), k, far, partner)
    return out


def family_part(md_gated, cls, conf):
    g = 'g' if md_gated else 'ng'
    if cls in ('V', 'G', 'N', 'Vu'):
        return f'rev_{cls}_{g}'
    if cls == 'S':
        return 'junction_S'
    if conf is None:
        return f'hidden_other_{g}'
    if not md_gated:
        if conf in ('x:inner', 'x:inner+partner', 'x:opp+k2', 'x:opp+k3+', 'x:opp+partner'):
            return 'NG_X'
        if conf in ('y:inner', 'y:inner+partner', 'y:opp+k2', 'y:opp+k3+', 'y:opp+partner'):
            return 'NG_Y'
        if conf.endswith('oppS'):
            return 'NG_oppS'
        return 'NG_unbounded'
    if conf in u_seam.STRATA['x'] or conf in u_seam.STRATA['y']:
        return 'S2'
    if conf in ('y:opp+k2', 'y:opp+k3+', 'y:opp+partner'):
        return 'J'
    if conf == 'x:opp+k2':
        return 'bridge'
    if conf.endswith('oppS'):
        return 'translation'
    return 'unbounded'


def family_of(part):
    return PART_OF.get(part)


def neighbour_across(fs, m, side):
    if side == 'R':
        return fs['nb']['x'].get(m), 'L'
    if side == 'L':
        inv = {v: k for k, v in fs['nb']['x'].items()}
        return inv.get(m), 'R'
    if side == 'B':
        return fs['nb']['y'].get(m), 'T'
    inv = {v: k for k, v in fs['nb']['y'].items()}
    return inv.get(m), 'B'


def q_of(own_label, nb_label):
    return 1.0 if (nb_label is not None and nb_label == own_label) else 0.0


def frame_edges(key, frame, fs):
    conf = conf_all(frame, fs)
    out = []
    for m, md in sorted(fs['allm'].items()):
        for side in 'LRTB':
            cls = fs['cls'][(m, side)]
            cf = conf.get((m, side))
            part = family_part(md['gated'], cls, None if cf is None else cf[0])
            nb, nbs = neighbour_across(fs, m, side)
            out.append(dict(key=key, m=m, side=side, axis='x' if side in 'LR' else 'y', cls=cls,
                            conf=None if cf is None else cf[0], part=part, fam=family_of(part),
                            gated=bool(md['gated']), nb=nb, nbs=nbs, table=int(md['comp'])))
    return out


def solve_census_frame(key, frame, comp, lat_b):
    """EP solve of one frame with every census module latent, gated or not."""
    fs = u_seam.frame_struct(key, frame)
    fsx = dict(fs, mods=fs['allm'])
    f_a, cent_a = fixed_parts_all(fs, lat_b)
    fmu = {a: comp.get(f'{a}_framemean', {}).get(key) for a in 'xy'}
    post, diag, _models, sols = solve_frame(fsx, comp, f_a, cent_a, fmu)
    return fs, post, diag, sols


def place_items(post, sols, items, label_of):
    specs = []
    for (m, side, nb, nbs) in items:
        q = q_of(label_of(m), label_of(nb) if nb is not None else None)
        specs.append(make_spec(post, sols, m, side, nb, nbs, q))
    return place_batch(specs)


def place_module_targets(objs_in, m, current, edges, width, height, med_side):
    """Move edges of one module to the targets ``edges`` [(side, x)]; returns (points, {side: record}, validity).
    Moves within ``CAP_U`` px are applied together, or none if the quad then fails ``valid_quad``."""
    current = np.asarray(current, float)
    sides = mask_cells.sides_idx(current)
    q = current.copy()
    accepted, recs = [], {}
    for side, target in edges:
        axis = 0 if side in 'LR' else 1
        rec = dict(target=float(target) if target is not None else float('nan'), move=float('nan'), decision='',
                   x_cur=float('nan'))
        recs[side] = rec
        if sides is None:
            rec['decision'] = 'unsolved'
            continue
        ia, ib = sides[side]
        x_cur = float(0.5 * (current[ia, axis] + current[ib, axis]))
        rec['x_cur'] = x_cur
        if target is None or not np.isfinite(target):
            rec['decision'] = 'failed'
            continue
        rec['move'] = float(target) - x_cur
        if abs(float(target) - x_cur) > CAP_U:
            rec['decision'] = 'cap'
            continue
        q[[ia, ib], axis] += float(target) - x_cur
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
            rec['x_dep'] = float(0.5 * (new[ia, axis] + new[ib, axis]))
        else:
            rec['v0'] = rec['v1'] = rec['x_dep'] = float('nan')
    return new, recs, (valid if accepted else None)


def deploy_frame(objs, targets, width, height):
    """``place_module_targets`` per module of ``targets`` {m: [(side, x)]}; returns (objects, records, validity)."""
    med = u_seam.median_side(objs)
    new_objs = list(objs)
    recs, valid = {}, {}
    for m in sorted(targets):
        if (m >= len(objs) or len(objs[m]['points']) != 4
                or mask_cells.sides_idx(np.asarray(objs[m]['points'], float)) is None):
            for side, _ in targets[m]:
                recs[(m, side)] = dict(target=float('nan'), decision='not_quad', x_dep=float('nan'), x_cur=float('nan'),
                                       move=float('nan'))
            continue
        cur = np.asarray(objs[m]['points'], float)
        new, rr, v = place_module_targets(objs, m, cur, sorted(targets[m]), width, height, med)
        valid[m] = v
        for side, rc in rr.items():
            recs[(m, side)] = rc
        if any(rc['decision'] == 'moved' for rc in rr.values()):
            new_objs[m] = dict(objs[m], points=new.tolist())
    return new_objs, recs, valid


def flat_cell_target(n, side):
    return float(n) + CELL_TAU if side in ('R', 'B') else float(n) + 1.0 - CELL_TAU


def completion_targets(E, fs, objs, labels, mask, mask_t, reasons=None):
    """Targets (m, side, ``flat_cell_target`` of the edge's cell, tag) of the completion pass; an unread Vu edge is
    appended to ``reasons`` as (m, side, 'Vc', reason) instead."""
    out = []
    for e in E:
        m, side, part = e['m'], e['side'], e['part']
        label = labels.get(m)
        if part in HOT_LAW_PARTS:
            if label != 'hotspot':
                continue
            n = fs['cell'].get((m, side))
            if n is None:
                continue
            out.append((m, side, flat_cell_target(n, side), 'Nh' if part.startswith('rev_N') else 'Gh'))
        elif part in VU_PARTS:
            if label not in ('hotspot', 'solar_panel'):
                continue
            reason = None
            n = None
            if m >= len(objs) or len(objs[m]['points']) != 4:
                reason = 'not_quad'
            else:
                p = np.asarray(objs[m]['points'], float)
                sides = mask_cells.sides_idx(p)
                if sides is None:
                    reason = 'not_quad'
                else:
                    a, b = mask_cells.edge_points(p, sides, side)
                    mx, aa, bb, top = ((mask, a, b, side == 'T') if side in 'TB'
                                       else (mask_t, a[::-1], b[::-1], side == 'L'))
                    n = mask_cells.read_cell_inside(mx, aa, bb, top)
                    if n is None:
                        reason = 'not_read'
            if n is None:
                if reasons is not None:
                    reasons.append((m, side, 'Vc', reason))
                continue
            out.append((m, side, flat_cell_target(n, side), 'Vc'))
    return out


def solar_n_targets(E, post, sols, labels):
    items = [e for e in E if e['part'] in N_PARTS and labels.get(e['m']) == 'solar_panel']
    X = place_items(post, sols, [(e['m'], e['side'], e['nb'], e['nbs']) for e in items],
                    lambda k: labels.get(k)) if items else []
    return [(e['m'], e['side'], float(x)) for e, x in zip(items, X)]


def hot_hidden_targets(E, recs, labels, offset):
    """Targets (m, side, x) ``offset`` px outward of the moved hidden-family edges of hotspot modules with q = 0."""
    out = []
    for e in E:
        if e['fam'] not in HOT_HIDDEN_FAMILIES or labels.get(e['m']) != 'hotspot':
            continue
        rc = recs.get((e['m'], e['side']), {})
        if rc.get('decision') != 'moved':
            continue
        if q_of(labels.get(e['m']), labels.get(e['nb']) if e['nb'] is not None else None) != 0.0:
            continue
        out.append((e['m'], e['side'], float(rc['x_dep']) + mask_cells.OUTWARD[e['side']] * float(offset)))
    return out


def apply(view, pre_built, built, records, state):
    """Moves edges of the pseudo-colour IR frames of ``built`` (``u_seam.apply`` output) in four passes; returns
    (objects, report). ``pre_built`` is the ``hidden_lattice.apply`` input and ``records`` the junction records of
    ``mask_cells.snap_junctions``; only ``points`` change, none without a lattice state or with an unidentified axis."""
    families = list(PLACED_FAMILIES)
    report: dict = dict(families=families, frames=0, targets=0, by_family_decision={}, by_decision={},
                        ep=dict(table_axes=0, converged=0, failures={}), em_history=[], mean_abs_move_moved=None,
                        modules=0, modules_invalid=0, images_changed=0, edges_moved=0, unidentified=[], skipped=None)
    out = dict(built)
    if not state or 'params' not in state or 'joint_components' not in state:
        report['skipped'] = 'no_lattice_model'
        return out, report
    view = Path(view)
    params = state['params']
    census: dict = {}
    for key in sorted(records):
        if key not in pre_built or not pre_built[key] or '/IR/' not in key or not is_pseudo_colour(view / key):
            continue
        census[key] = hidden_lattice.frame_census(view, key, pre_built[key], records[key])
    report['frames'] = len(census)
    FS = {k: u_seam.frame_struct(k, census[k]) for k in sorted(census)}
    comp0 = u_seam.components(list(FS.values()), params['mom'], state['joint_components'])
    comp0.update(u_seam.seam_components(list(FS.values()), comp0))
    report['unidentified'] = [a for a in 'xy' if not comp0[f'{a}_identified']]
    if report['unidentified']:
        report['skipped'] = 'unidentified'
        return out, report
    lat_b = params['b']
    comp, hist = components_em(census, comp0, lat_b, n_iter=EM_ITERS)
    report['em_history'] = hist
    rows = []
    mods_n = 0
    ep_diag = []
    new_out: dict = {}
    sdec: Counter = Counter()
    smoved: list = []
    hdec: Counter = Counter()
    hmoved: list = []
    lstat = dict(sn_invalid=0, sn_images=0, hh_invalid=0, hh_images=0)
    cdec: Counter = Counter()
    cmoved: list = []
    unified_changed = 0
    cstat = dict(vu_read=0, vu_unread_by_reason=Counter(), modules_invalid=0, images_changed=0)
    for key in sorted(census):
        if key not in built:
            continue
        objs = built[key]
        frame = census[key]
        fs, post, diag, sols = solve_census_frame(key, frame, comp, lat_b)
        for (cpt, a), d in diag.items():
            ep_diag.append(d['fail'])
        E = frame_edges(key, frame, fs)
        sel = [e for e in E if e['fam'] in families]
        labels = {m: (objs[m]['label'] if m < len(objs) else fs['allm'][m]['label']) for m in fs['allm']}
        X = place_items(post, sols, [(e['m'], e['side'], e['nb'], e['nbs']) for e in sel],
                        lambda k: labels.get(k)) if sel else []
        tg = defaultdict(list)
        for e, x in zip(sel, X):
            tg[e['m']].append((e['side'], float(x)))
        image = cv2.imread(str(view / key))
        height, width = image.shape[:2]
        new_objs, recs, valid = deploy_frame(objs, dict(tg), width, height)
        mods_n += len(tg)
        report['modules_invalid'] += sum(1 for v in valid.values() if v is False)
        for e, x in zip(sel, X):
            rc = recs.get((e['m'], e['side']), {})
            r = post.get((e['m'], e['side']))
            rows.append(dict(key=key, m=e['m'], side=e['side'], fam=e['fam'], conf=e['conf'], part=e['part'],
                             x_unified=float(x), decision=rc.get('decision', 'not_target'),
                             mu=float('nan') if r is None else r['mu'],
                             sd=float('nan') if r is None else float(np.sqrt(r['var'])),
                             move=rc.get('move', float('nan')), x_cur=rc.get('x_cur', float('nan')),
                             x_dep=rc.get('x_dep', float('nan'))))
        if any(rc['decision'] == 'moved' for rc in recs.values()):
            new_out[key] = new_objs
            unified_changed += 1
        cur_objs = new_objs
        mask = image.max(2) > mask_cells.THR_FC
        mask_t = np.ascontiguousarray(mask.T)
        unread: list = []
        tg2 = completion_targets(E, fs, new_objs, labels, mask, mask_t, unread)
        by_mod = defaultdict(list)
        for m, side, x, fam in tg2:
            by_mod[m].append((side, float(x)))
        new_objs2, recs2, valid2 = deploy_frame(new_objs, dict(by_mod), width, height)
        cstat['modules_invalid'] += sum(1 for v in valid2.values() if v is False)
        cstat['vu_read'] += sum(1 for t in tg2 if t[3] == 'Vc')
        cstat['vu_unread_by_reason'].update(u[3] for u in unread)
        for m, side, x, fam in tg2:
            rc = recs2.get((m, side), {})
            dc = rc.get('decision', 'not_target')
            cdec[(fam, dc)] += 1
            if dc == 'moved':
                cmoved.append(abs(rc['x_dep'] - rc['x_cur']))
        for m, side, fam, why in unread:
            cdec[(fam, 'unread_' + why)] += 1
        if any(rc['decision'] == 'moved' for rc in recs2.values()):
            new_out[key] = new_objs2
            cstat['images_changed'] += 1
        cur_objs = new_objs2
        t3 = solar_n_targets(E, post, sols, labels)
        by3 = defaultdict(list)
        for m, side, x in t3:
            by3[m].append((side, x))
        new_objs3, recs3, valid3 = deploy_frame(cur_objs, dict(by3), width, height)
        lstat['sn_invalid'] += sum(1 for v in valid3.values() if v is False)
        for m, side, x in t3:
            rc = recs3.get((m, side), {})
            dc = rc.get('decision', 'not_target')
            sdec[dc] += 1
            if dc == 'moved':
                smoved.append(abs(rc['x_dep'] - rc['x_cur']))
        if any(rc['decision'] == 'moved' for rc in recs3.values()):
            new_out[key] = new_objs3
            lstat['sn_images'] += 1
        cur_objs = new_objs3
        # offsets from the first-pass coordinates in recs: the passes in between move no hidden-family edge
        t4 = hot_hidden_targets(E, recs, labels, HOT_HIDDEN_OFFSET)
        by4 = defaultdict(list)
        for m, side, x in t4:
            by4[m].append((side, x))
        new_objs4, recs4, valid4 = deploy_frame(cur_objs, dict(by4), width, height)
        lstat['hh_invalid'] += sum(1 for v in valid4.values() if v is False)
        for m, side, x in t4:
            rc = recs4.get((m, side), {})
            dc = rc.get('decision', 'not_target')
            hdec[dc] += 1
            if dc == 'moved':
                hmoved.append(abs(rc['x_dep'] - rc['x_cur']))
        if any(rc['decision'] == 'moved' for rc in recs4.values()):
            new_out[key] = new_objs4
            lstat['hh_images'] += 1
        cur_objs = new_objs4
    out.update(new_out)
    dec = Counter(r['decision'] for r in rows)
    moved = [abs(r['x_dep'] - r['x_cur']) for r in rows if r['decision'] == 'moved']
    fails = Counter(f for f in ep_diag if f is not None)
    report.update(targets=len(rows), by_decision=dict(dec),
                  by_family_decision={f'{f}|{d}': int(v)
                                      for (f, d), v in sorted(Counter((r['fam'], r['decision'])
                                                                      for r in rows).items())},
                  ep=dict(table_axes=len(ep_diag), converged=int(sum(1 for f in ep_diag if f != 'not_converged')),
                          failures=dict(fails)),
                  mean_abs_move_moved=float(np.mean(moved)) if moved else None, modules=mods_n,
                  images_changed=unified_changed, edges_moved=int(dec['moved']))
    report['completion'] = dict(tau=CELL_TAU,
                                by_family_decision={f'{f}|{d}': int(v) for (f, d), v in sorted(cdec.items())},
                                vu_read=cstat['vu_read'],
                                vu_unread_by_reason=dict(sorted(cstat['vu_unread_by_reason'].items())),
                                edges_moved=int(sum(v for (f, d), v in cdec.items() if d == 'moved')),
                                images_changed=cstat['images_changed'],
                                modules_invalid=cstat['modules_invalid'],
                                mean_abs_move_moved=float(np.mean(cmoved)) if cmoved else None)
    report['solar_n'] = dict(by_decision=dict(sorted(sdec.items())), edges_moved=int(sdec['moved']),
                             images_changed=lstat['sn_images'], modules_invalid=lstat['sn_invalid'],
                             mean_abs_move_moved=float(np.mean(smoved)) if smoved else None)
    report['hot_offset'] = dict(offset=float(HOT_HIDDEN_OFFSET),
                                by_decision=dict(sorted(hdec.items())), edges_moved=int(hdec['moved']),
                                images_changed=lstat['hh_images'],
                                modules_invalid=lstat['hh_invalid'],
                                mean_abs_move_moved=float(np.mean(hmoved)) if hmoved else None)
    return out, report
