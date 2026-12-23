"""Main results on a dense angular grid.
Protocol: optimise on Q_OPT = 81 angles (0.375 deg spacing) with a 5 % design margin on both targets,
ALPG with 12 x 50 inner iterations after 200 rainbow steps, then validate on Q_VAL = 241 angles with the
2 % tolerance. Everything is checkpointed in results/v5_dense.json."""
import sys, os, json, math, time, functools, torch
sys.argv = sys.argv[:1]
import rainbow as rb
import solvers
from robust import *

Q_OPT, Q_VAL, MARGIN, OUTER = 81, 241, 0.95, 12
OUT = os.path.join(RES, 'v5_dense.json')
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
DES = os.path.join(RES, 'v5_designs.pt')
designs = torch.load(DES) if os.path.exists(DES) else {}
def dump(): json.dump(res, open(OUT, 'w'))


def cfgs(Ng, eps_th=0.5, eps_r=0.5, **kw):
    o = Cfg(Ng=Ng, Q=Q_OPT, snr_c_dB=-20.0, eps_th_deg=eps_th * MARGIN, eps_r_m=eps_r * MARGIN, **kw)
    v = Cfg(Ng=Ng, Q=Q_VAL, snr_c_dB=-20.0, eps_th_deg=eps_th, eps_r_m=eps_r, **kw)
    return o, v


def run(key, Ng, sch, eps=0.5, MC=80, save_design=False, **kw):
    if key in res: return
    co, cv = cfgs(Ng, eps, **kw)
    acc = dict(rate=[], feas=[], th=[], r=[], arc=[], refl=[], time=[])
    keep = []
    for bi in range(MC // BT):
        ch = channels(co, bi)
        r = solve(co, ch, sch, seed=bi, outer=OUTER)
        mode = 'flat' if sch == 'flat' else 'circuit'
        e = ev(cv, channels(cv, bi), r['p'], mode); s = summ(e, cv)
        acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['th'] += s['rmse_th']; acc['r'] += s['rmse_r']
        acc['time'] += [r['time']] * len(s['rate'])
        if mode == 'circuit':
            Th = e['Th']; d = Th[:, 1:] - Th[:, :-1]
            acc['arc'] += L(torch.linalg.matrix_norm(d, ord=2).max(-1).values.sum(-1))
            acc['refl'] += L((Th.abs() ** 2).sum((-1, -2, -3)).mean(1) / co.N)
        if save_design: keep.append({k: v.detach().cpu() for k, v in r['p'].items()})
    res[key] = acc; dump()
    if save_design: designs[key] = keep; torch.save(designs, DES)
    n = len(acc['rate'])
    lg(key, 'eff %.3f feas %.3f rate %.3f med th %.3f max th %.3f med r %.3f' % (
        sum(a * f for a, f in zip(acc['rate'], acc['feas'])) / n, sum(acc['feas']) / n, sum(acc['rate']) / n,
        sorted(acc['th'])[n // 2], max(acc['th']), sorted(acc['r'])[n // 2]))


def main():
    for eps in (0.5, 0.4, 0.6, 0.8, 1.0):
        for tag, Ng, sch in (('prop32', 32, 'prop'), ('flat', 32, 'flat'), ('unaware', 32, 'unaware'), ('prop8', 8, 'prop')):
            run('%s_e%.1f' % (tag, eps), Ng, sch, eps, save_design=(eps == 0.5 and tag in ('prop32', 'flat', 'prop8')))
    run('rateonly', 32, 'rateonly', 0.5)
    for tag, Ng in (('prop4', 4), ('dris', 1)):
        run('%s_e1.0' % tag, Ng, 'prop', 1.0)
    for R in (0.1, 0.5, 1.0, 2.0):
        run('loss_R%.1f' % R, 32, 'prop', 0.5, R_ohm=R)
    for tag, sch, R in (('f10_prop32', 'prop', 0.0), ('f10_flat', 'flat', 0.0), ('f10_prop32_R0.5', 'prop', 0.5), ('f10_unaware', 'unaware', 0.0)):
        run(tag, 32, sch, 0.5, fc=10.0, R_ohm=R)


if __name__ == '__main__':
    main()
