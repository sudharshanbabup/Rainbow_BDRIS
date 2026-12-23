"""Dense angular grid validation, sensing only bound versus group size,
varactor quantization, and reflectivity that varies over the band with unknown block gains."""
import sys, os, json, math, functools, torch
sys.argv = sys.argv[:1]
import rainbow as rb
import solvers
from robust import *

OUT = os.path.join(RES, 'v5_results.json')
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def dump(): json.dump(res, open(OUT, 'w'))


def dense():
    """Evaluate the saved 13 point designs on 61 and 121 angles over the same sector."""
    D = load_designs(); out = {}
    for tag, Ng, sch in SCHEMES:
        mode = 'flat' if sch == 'flat' else 'circuit'
        for Q in (13, 61, 121):
            cfg = Cfg(Ng=Ng, Q=Q, **BASE); acc = dict(th=[], r=[], feas=[], over=[])
            for bi, p in enumerate(D[tag]):
                ch = channels(cfg, bi); e = ev(cfg, ch, p, mode)
                acc['th'] += L(e['rmse_th']); acc['r'] += L(e['rmse_r'])
                f = feasible(e, cfg).double(); acc['feas'] += L(f)
                acc['over'] += L(torch.maximum(e['rmse_th'] / cfg.eps_th_deg, e['rmse_r'] / cfg.eps_r_m))
            out['%s_Q%d' % (tag, Q)] = acc
            n = len(acc['th'])
            lg('dense', tag, Q, 'feas %.3f max ratio %.4f med th %.4f' % (sum(acc['feas']) / n, max(acc['over']), sorted(acc['th'])[n // 2]))
    res['dense'] = out; dump()


def ngsens(MC=40):
    """Best sensing only worst case angle RCRB versus group size (precoder per subcarrier)."""
    out = {}
    for Ng in (1, 2, 4, 8, 16, 32):
        cfg = Cfg(Ng=Ng, **BASE); acc = dict(th=[], r=[])
        for bi in range(MC // BT):
            ch64 = channels(cfg, bi); use_precision(True); ch = cast(ch64)
            p = rainbow_init(cfg, ch, steps=200, seed=bi)
            p = sens_opt(cfg, ch, 'circuit', p, 300, dict(LR_CIRC))
            e = ev(cfg, ch64, p, 'circuit'); acc['th'] += L(e['rmse_th']); acc['r'] += L(e['rmse_r'])
        out[str(Ng)] = acc; n = len(acc['th'])
        lg('ngsens', Ng, 'med th %.3f' % sorted(acc['th'])[n // 2])
        res['ngsens'] = out; dump()


def quant():
    """Varactors with b bit tuning: x_e rounded to 2^b uniform levels in [0, xbar]; inductances exact."""
    D = load_designs(); out = {}
    cfg = Cfg(Ng=32, **BASE)
    for b in (3, 4, 5, 6, 8):
        acc = dict(rate=[], feas=[], th=[], feas_re=[], rate_re=[])
        for bi, p in enumerate(D['prop32']):
            ch = channels(cfg, bi)
            q = {k: v.clone().double() for k, v in p.items()}
            for kind in ('s', 'm'):
                x = (q['s' + kind] + q['b' + kind]) / 2; y = (q['s' + kind] - q['b' + kind]) / 2
                lev = 2 ** b - 1
                xq = torch.round(x.clamp(0, cfg.xbar) / cfg.xbar * lev) / lev * cfg.xbar
                q['b' + kind], q['s' + kind] = xq - y, xq + y
            e = ev(cfg, ch, q, 'circuit'); s = summ(e, cfg)
            acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['th'] += s['rmse_th']
        out[str(b)] = acc; n = len(acc['rate'])
        lg('quant', b, 'feas %.3f eff %.3f med th %.3f' % (sum(acc['feas']) / n, sum(a * f for a, f in zip(acc['rate'], acc['feas'])) / n, sorted(acc['th'])[n // 2]))
    res['quant'] = out; dump()


def blocks(MC=80):
    """Unknown complex target gain on each of nb subcarrier blocks: evaluate nominal designs, and designs
    optimised with the same block model."""
    D = load_designs(); out = {}
    for nb in (2, 4):
        for tag, Ng, sch in (('prop32', 32, 'prop'), ('flat', 32, 'flat')):
            mode = 'flat' if sch == 'flat' else 'circuit'
            cfg = Cfg(Ng=Ng, **BASE)
            acc = dict(rate=[], feas=[], th=[], r=[])
            for bi, p in enumerate(D[tag]):
                ch = channels(cfg, bi); s = summ(ev(cfg, ch, p, mode, alpha_blocks=nb), cfg)
                acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['th'] += s['rmse_th']; acc['r'] += s['rmse_r']
            out['%s_nominal_nb%d' % (tag, nb)] = acc
            # block aware design
            solvers.metrics = functools.partial(rb.metrics, alpha_blocks=nb)
            acc = dict(rate=[], feas=[], th=[], r=[])
            for bi in range(MC // BT):
                ch = channels(cfg, bi); r = solve(cfg, ch, sch, seed=bi)
                s = summ(ev(cfg, ch, r['p'], mode, alpha_blocks=nb), cfg)
                acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['th'] += s['rmse_th']; acc['r'] += s['rmse_r']
            solvers.metrics = rb.metrics
            out['%s_aware_nb%d' % (tag, nb)] = acc
            for k in ('%s_nominal_nb%d' % (tag, nb), '%s_aware_nb%d' % (tag, nb)):
                a = out[k]; n = len(a['rate'])
                lg('blocks', k, 'feas %.3f eff %.3f med th %.3f med r %.3f' % (sum(a['feas']) / n, sum(x * f for x, f in zip(a['rate'], a['feas'])) / n, sorted(a['th'])[n // 2], sorted(a['r'])[n // 2]))
            res['blocks'] = out; dump()


if __name__ == '__main__':
    for job in os.environ.get('JOBS', 'dense,quant,blocks,ngsens').split(','):
        globals()[job]()
