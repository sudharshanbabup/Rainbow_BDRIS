"""Main study: every scheme designed on 161 angles (5 % margin), validated on 241 angles, 80 drops.
usage: main_v11.py (several copies can run at the same time)   results/v11/<key>.json and <key>.pt (one file per run, resumable)
Schemes: prop (L and C of every element), flat, unaware (narrowband circuit), rateonly as in dense_v5.py, and
  varc : dispersion aware, varactors only: every inductor fixed at the common value y = Y0 (tuned in tune_varc_v11.py), C free (tunable-capacitance circuit)
  tree : dispersion aware, tree-connected (chain) network: only series elements between neighbouring ports
  known: sensing constraints only at 3 known angles (-10, 0, 10 deg), frequency-flat surface"""
import sys, os, json, time

import torch
import dense_v5 as d
import rainbow as rb, solvers, fast_v11 as F
from robust import *
OUTD = os.path.join(RES, 'v11'); os.makedirs(OUTD, exist_ok=True)
Q, MG = 161, 0.95
solvers.metrics, solvers.build = F.metrics, F.build
_proj = rb.project; KIND = [None]; Y0 = [0.1]


def project(p, cfg):
    _proj(p, cfg)
    if KIND[0] is None or 'bs' not in p: return
    with torch.no_grad():
        if KIND[0] == 'varc':
            y0 = Y0[0]
            for k in 'sm':
                x = ((p['s' + k] + p['b' + k]) / 2).clamp(0, cfg.xbar); p['b' + k].copy_(x - y0); p['s' + k].copy_(x + y0)
        if KIND[0] == 'tree':
            i, j = rb.tri_idx(cfg.Ng); off = (j - i) != 1
            p['bm'][..., off] = 0; p['sm'][..., off] = 0


rb.project = solvers.project = project
_init = rb.init_params


def init_params(cfg, Bt, mode, seed, ch=None):
    p = _init(cfg, Bt, mode, seed, ch)
    if KIND[0] == 'varc' and mode == 'circuit':          # same resonance centred start as the proposed design: x = y0 + beta
        q = {k: v.clone() for k, v in _init_raw(cfg, Bt, seed).items()}
        for k in 'sm': p['b' + k], p['s' + k] = q['b' + k], q['b' + k] + 2 * Y0[0]
        project(p, cfg)
    return p


def _init_raw(cfg, Bt, seed):
    k = KIND[0]; KIND[0] = None; q = _init(cfg, Bt, 'circuit', seed); KIND[0] = k; return q


solvers.init_params = init_params


def cfgs(Ng, eps, kind, **kw):
    b = dict(Ng=Ng, snr_c_dB=-20.0, **kw)
    o = Cfg(Q=Q, eps_th_deg=eps * MG, eps_r_m=.5 * MG, **b); v = Cfg(Q=241, eps_th_deg=eps, eps_r_m=.5, **b)
    if kind == 'known': o = replace(o, Q=3, th_lo=-10., th_hi=10.)
    return o, v


def run(key, Ng, sch, eps, kw, off=0):
    f = os.path.join(OUTD, key + '.json')
    if os.path.exists(f): return
    KIND[0] = sch if sch in ('varc', 'tree') else None
    co, cv = cfgs(Ng, eps, sch, **kw); base = {'varc': 'prop', 'tree': 'prop', 'known': 'flat'}.get(sch, sch)
    acc = dict(rate=[], feas=[], th=[], r=[], arc=[], refl=[], th_ang=[], r_ang=[]); keep = []; t0 = time.time()
    for bi in range(2):
        r = solve(co, channels(co, bi + off), base, seed=bi, outer=12)
        mode = 'flat' if base == 'flat' else 'circuit'
        e = ev(cv, channels(cv, bi + off), r['p'], mode); s = summ(e, cv)
        for a, b in (('rate', 'rate'), ('feas', 'feas'), ('th', 'rmse_th'), ('r', 'rmse_r')): acc[a] += s[b]
        acc['th_ang'] += [[round(z, 5) for z in x] for x in L(torch.rad2deg(e['crb_th'].sqrt()))[0:]]
        acc['r_ang'] += [[round(z, 5) for z in x] for x in L(e['crb_r'].sqrt())]
        if mode == 'circuit':
            Th = e['Th']; dd = Th[:, 1:] - Th[:, :-1]
            acc['arc'] += L(torch.linalg.matrix_norm(dd, ord=2).max(-1).values.sum(-1))
            acc['refl'] += L((Th.abs() ** 2).sum((-1, -2, -3)).mean(1) / co.N)
        keep.append({k: v.detach().float() for k, v in r['p'].items()})
    json.dump(acc, open(f, 'w')); torch.save(keep, f[:-5] + '.pt'); n = 80
    lg(key, 'eff %.3f feas %d rate %.3f med th %.3f max th %.3f med r %.3f  %.0f s' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n,
       sum(acc['feas']), sum(acc['rate']) / n, sorted(acc['th'])[40], max(acc['th']), sorted(acc['r'])[40], time.time() - t0))


J = [('prop32', 32, 'prop', .5, {}), ('capo', 32, 'varc', .5, {}), ('flat', 32, 'flat', .5, {}), ('tree', 32, 'tree', .5, {}),
     ('known', 32, 'known', .5, {}), ('unaware', 32, 'unaware', .5, {}), ('prop8', 8, 'prop', .5, {}), ('dris', 1, 'prop', .5, {})]
JOBS = [('%s_e%.1f' % (t, e), n, s, e, k) for e in (.5, .8, .4, 1.0, .6) for t, n, s, _, k in J if t != 'known' or e == .5]
JOBS += [('prop4_e1.0', 4, 'prop', 1.0, {}), ('rateonly', 32, 'rateonly', .5, {})]
JOBS += [('loss_R%.1f' % R, 32, 'prop', .5, dict(R_ohm=R)) for R in (.1, .5, 1., 2.)]
JOBS += [('f10_prop32', 32, 'prop', .5, dict(fc=10.)), ('f10_flat', 32, 'flat', .5, dict(fc=10.)),
         ('f10_unaware', 32, 'unaware', .5, dict(fc=10.)), ('f10_prop32_R0.5', 32, 'prop', .5, dict(fc=10., R_ohm=.5))]
if __name__ == '__main__':
    for k, j in enumerate(JOBS):
        lock = os.path.join(OUTD, j[0] + '.lock')
        if os.path.exists(lock) or os.path.exists(os.path.join(OUTD, j[0] + '.json')): continue
        open(lock, 'w').close(); run(*j); os.remove(lock)
    lg('ALL DONE')
