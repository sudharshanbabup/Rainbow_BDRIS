"""Monte Carlo experiments. Usage: python3 experiments.py E1|E2|E3|E4|E5 [MC]
Results are written to ../results/<name>.json (raw per-realisation values)."""
import json
import math
import os
import sys
import time

import torch
from solvers import *
import rainbow as rb

RES = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RES, exist_ok=True)
BT = 40          # realisations per batch
BASE = dict(snr_c_dB=-20.0, eps_th_deg=0.5, eps_r_m=0.5)


def save(name, obj):
    with open(os.path.join(RES, name + '.json'), 'w') as f:
        json.dump(obj, f)


def tolist(x):
    return x.detach().double().cpu().tolist()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ E1: rainbow illumination maps (one channel)
def E1(MC=1):
    out = {}
    ufine = torch.linspace(-0.6, 0.6, 241)
    for tag, Ng, sch in (('flat', 32, 'flat'), ('prop8', 8, 'prop'), ('prop32', 32, 'prop'), ('dris', 1, 'prop')):
        use_precision(False)
        cfg = Cfg(Ng=Ng, **BASE)
        ch = gen_channels(cfg, 4, seed=101)
        r = solve(cfg, ch, sch)
        use_precision(False)
        _, T, W = build(r['p'], ch, cfg, r['mode'])
        _, rr = cfg.freqs()
        a = steer(cfg.N, ufine, rr)  # [Nc,U,N]
        b = torch.einsum('bnmk,nqk->bnqm', T.transpose(-1, -2), a)
        R = W @ W.conj().transpose(-1, -2)
        ill = torch.einsum('bnqi,bnij,bnqj->bnq', b, R, b.conj()).real * (b.abs() ** 2).sum(-1)  # round trip
        i0 = int(torch.argmax(r['rate'] * (feasible(r, cfg).double() + 0.01)))
        out[tag] = dict(map=tolist(10 * torch.log10(ill[i0] / ill[i0].max())), rate=r['rate'][i0].item(),
                        rmse_th=r['rmse_th'][i0].item(), rmse_r=r['rmse_r'][i0].item(),
                        crb_th=tolist(r['crb_th'][i0].sqrt() * 180 / math.pi))
        log('E1', tag, out[tag]['rate'], out[tag]['rmse_th'])
    out['u'] = tolist(ufine)
    out['sector_u'] = [math.sin(math.radians(BASE.get('th_lo', -15))), math.sin(math.radians(15))]
    save('E1_maps', out)


# ------------------------------------------------------------------ E2: dispersion budget vs group size
def budget(cfg):
    """Theorem 1 bound Delta_Ng over the band (exact integral)."""
    _, r = cfg.freqs()
    r1, rN = r[0].item(), r[-1].item()
    kap = cfg.Ng if cfg.Ng > 1 else 0
    return 2 * ((cfg.xbar + kap * cfg.xbar) * (rN - r1) + (cfg.ybar + kap * cfg.ybar) * (1 / r1 - 1 / rN))


def sweep_stats(cfg, ch, p):
    """operator-norm arc length of Theta(f), and swept beamwidths of the peak round-trip illumination"""
    use_precision(False)
    Th, T, W = build(p, ch, cfg, 'circuit')
    Bt = Th.shape[0]
    # block diagonal -> operator norm is max over blocks
    d = Th[:, 1:] - Th[:, :-1]
    arc = torch.linalg.matrix_norm(d, ord=2).max(-1).values.sum(-1)  # [Bt]
    _, rr = cfg.freqs()
    uf = torch.linspace(-0.8, 0.8, 641)
    a = steer(cfg.N, uf, rr)
    b = torch.einsum('bnmk,nqk->bnqm', T.transpose(-1, -2), a)
    R = W @ W.conj().transpose(-1, -2)
    ill = torch.einsum('bnqi,bnij,bnqj->bnq', b, R, b.conj()).real * (b.abs() ** 2).sum(-1)
    upk = uf[ill.argmax(-1)]  # [Bt,Nc]
    span = (upk.max(-1).values - upk.min(-1).values) / (2 / cfg.N)
    return arc, span


def E2(MC=120):
    out = {'Ng': [1, 2, 4, 8, 16, 32], 'arc': [], 'span': [], 'bound': []}
    for Ng in out['Ng']:
        arcs, spans = [], []
        cfg = Cfg(Ng=Ng, **BASE)
        for bi in range(MC // BT):
            use_precision(False)
            ch = gen_channels(cfg, BT, seed=2000 + bi)
            use_precision(True)
            p = rainbow_init(cfg, cast(ch), steps=300, seed=bi)
            p = {k: v.double() for k, v in p.items()}
            a_, s_ = sweep_stats(cfg, ch, p)
            arcs += tolist(a_); spans += tolist(s_)
        out['arc'].append(arcs); out['span'].append(spans); out['bound'].append(budget(cfg))
        log('E2 Ng', Ng, 'arc %.3f span %.2f bound %.3f' % (sum(arcs) / len(arcs), sum(spans) / len(spans), budget(cfg)))
    # bandwidth dependence of the bound and of the fully/8-connected arcs
    save('E2_budget', out)


# ------------------------------------------------------------------ E3: sum rate vs angle accuracy target
def E3(MC=200):
    eps_list = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    schemes = [('prop32', 32, 'prop'), ('prop8', 8, 'prop'), ('prop4', 4, 'prop'), ('dris', 1, 'prop'),
               ('flat', 32, 'flat'), ('unaware', 32, 'unaware')]
    out = {'eps': eps_list}
    path = os.path.join(RES, 'E3_rate_eps.json')
    if os.path.exists(path):
        out = json.load(open(path))
    for tag, Ng, sch in schemes:
        if tag in out:
            continue
        rows = []
        for eps in eps_list:
            rec = dict(rate=[], rmse_th=[], rmse_r=[], feas=[], time=[])
            for bi in range(MC // BT):
                use_precision(False)
                cfg = Cfg(Ng=Ng, **{**BASE, 'eps_th_deg': eps})
                ch = gen_channels(cfg, BT, seed=3000 + bi)
                r = solve(cfg, ch, sch, seed=bi)
                rec['rate'] += tolist(r['rate']); rec['rmse_th'] += tolist(r['rmse_th'])
                rec['rmse_r'] += tolist(r['rmse_r']); rec['feas'] += tolist(feasible(r, cfg).double())
                rec['time'].append(r['time'])
            rows.append(rec)
            n = len(rec['rate'])
            log('E3', tag, eps, 'rate %.3f feas %.2f eff %.3f' % (sum(rec['rate']) / n, sum(rec['feas']) / n,
                                                                 sum(a * b for a, b in zip(rec['rate'], rec['feas'])) / n))
        out[tag] = rows
        save('E3_rate_eps', out)
    if 'rateonly' not in out:
        rec = dict(rate=[])
        for bi in range(MC // BT):
            use_precision(False)
            cfg = Cfg(Ng=32, **BASE)
            ch = gen_channels(cfg, BT, seed=3000 + bi)
            rec['rate'] += tolist(solve(cfg, ch, 'rateonly', seed=bi)['rate'])
        out['rateonly'] = rec
        log('E3 rate-only', sum(rec['rate']) / len(rec['rate']))
        save('E3_rate_eps', out)


# ------------------------------------------------------------------ E4: bandwidth and component range
def E4(MC=120):
    out = {}
    path = os.path.join(RES, 'E4_bw_cmax.json')
    if os.path.exists(path):
        out = json.load(open(path))
    sweeps = {'B': [0.1, 0.2, 0.4, 0.8], 'Cmax_pF': [0.25, 0.5, 1.0, 2.0]}
    schemes = [('prop32', 32, 'prop'), ('prop8', 8, 'prop'), ('flat', 32, 'flat')]
    for key, vals in sweeps.items():
        for tag, Ng, sch in schemes:
            k = key + '_' + tag
            if k in out:
                continue
            if sch == 'flat' and key == 'Cmax_pF':
                continue  # the ideal flat model has no components
            rows = []
            for v in vals:
                rec = dict(rate=[], rmse_th=[], rmse_r=[], feas=[])
                for bi in range(MC // BT):
                    use_precision(False)
                    cfg = Cfg(Ng=Ng, **{**BASE, key: v})
                    ch = gen_channels(cfg, BT, seed=4000 + bi)
                    r = solve(cfg, ch, sch, seed=bi)
                    rec['rate'] += tolist(r['rate']); rec['rmse_th'] += tolist(r['rmse_th'])
                    rec['rmse_r'] += tolist(r['rmse_r']); rec['feas'] += tolist(feasible(r, cfg).double())
                rows.append(rec)
                n = len(rec['rate'])
                log('E4', k, v, 'eff %.3f feas %.2f' % (sum(a * b for a, b in zip(rec['rate'], rec['feas'])) / n,
                                                         sum(rec['feas']) / n))
            out[k] = dict(vals=vals, rows=rows)
            save('E4_bw_cmax', out)




# ------------------------------------------------------------------ E6: ablation (where does the gain come from?)
def E6(MC=120):
    out = {k: dict(rate=[], feas=[], rmse_th=[]) for k in ('prop', 'noinit', 'nodisp', 'flat')}
    for bi in range(MC // BT):
        use_precision(False)
        cfg = Cfg(Ng=32, **BASE)
        ch = gen_channels(cfg, BT, seed=6000 + bi)
        rp = solve(cfg, ch, 'prop', seed=bi)
        # (i) same AL-PG without the rainbow stage (resonance-centred random start, same iteration count)
        use_precision(True)
        c32 = cast(ch)
        p = cast(init_params(cfg, BT, 'circuit', bi))
        p = al_pg(cfg, c32, 'circuit', p, 8, 75)
        rn = evaluate(cfg, ch, p, 'circuit')
        # (ii) remove the dispersion of the proposed circuit: Theta(fc) on every subcarrier, W re-optimised
        q0 = cast(rp['p'])
        q = al_pg(cfg, c32, 'circuit_nb', q0, 4, 50, freeze_circuit=True)
        rd = best_of(cfg, ch, [(q0, 'circuit_nb'), (q, 'circuit_nb')])
        rf = solve(cfg, ch, 'flat', seed=bi)
        for k, r in (('prop', rp), ('noinit', rn), ('nodisp', rd), ('flat', rf)):
            out[k]['rate'] += tolist(r['rate']); out[k]['rmse_th'] += tolist(r['rmse_th'])
            out[k]['feas'] += tolist(feasible(r, cfg).double())
        n = len(out['prop']['rate'])
        log('E6', {k: round(sum(a * b for a, b in zip(v['rate'], v['feas'])) / n, 3) for k, v in out.items()})
        save('E6_ablation', out)


if __name__ == '__main__':
    name = sys.argv[1]
    MC = int(sys.argv[2]) if len(sys.argv) > 2 else None
    f = globals()[name]
    f(MC) if MC else f()
