"""Loss validation table (Q, reflected power, arc length, rate) for designs optimised on the lossy model."""
import sys, json, math, torch
sys.argv = sys.argv[:1]
import robust as R_
from robust import *

def lossarc(MC=80):
    out = {}
    for Rv in (0.0, 0.1, 0.5, 1.0, 2.0):
        cfg = Cfg(Ng=32, R_ohm=Rv, **BASE)
        acc = dict(rate=[], feas=[], refl=[], arc=[], qc=[], ql=[], rmse_th=[])
        for bi in range(MC // BT):
            ch = channels(cfg, bi)
            r = solve(cfg, ch, 'prop', seed=bi)
            rr = ev(cfg, ch, r['p'], 'circuit')
            s = summ(rr, cfg)
            acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['rmse_th'] += s['rmse_th']
            Th = rr['Th']                                   # [Bt,Nc,G,Ng,Ng]
            acc['refl'] += L((Th.abs() ** 2).sum((-1, -2, -3)).mean(1) / cfg.N)
            d = Th[:, 1:] - Th[:, :-1]
            acc['arc'] += L(torch.linalg.matrix_norm(d, ord=2).max(-1).values.sum(-1))
            if Rv > 0:
                xs, ys, xm, ym = xy_of({k: v.double() for k, v in r['p'].items()})
                xx = torch.cat([xs.flatten(1), xm.flatten(1)], 1); yy = torch.cat([ys.flatten(1), ym.flatten(1)], 1)
                acc['qc'] += L(cfg.Z0 / (xx.clamp_min(1e-9) * Rv)); acc['ql'] += L(cfg.Z0 / (yy.clamp_min(1e-9) * Rv))
        out[str(Rv)] = acc
        n = len(acc['rate'])
        lg('lossarc', Rv, 'eff %.3f feas %.3f refl %.3f arc %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n,
           sum(acc['feas']) / n, sum(acc['refl']) / n, sum(acc['arc']) / n))
        json.dump(out, open(os.path.join(RES, 'v3_lossarc.json'), 'w'))

if __name__ == '__main__':
    lossarc()
