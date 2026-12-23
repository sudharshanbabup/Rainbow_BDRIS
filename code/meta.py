"""Learned circuit prior (meta-learned warm start) for ALPG.

Offline: learn ONE circuit (beta, sigma of every element) that minimises the expected augmented Lagrangian over a
training distribution of channels and user drops: both ALPG stages are run with the circuit shared by all training
channels (precoders per channel), i.e. empirical risk minimisation of a channel-independent parameter vector.
Online: for a new channel, start from the learned circuit, zero-forcing user precoders and a swept sensing beam,
and run ALPG with a small iteration budget. Compared with cold-start ALPG (rainbow stage + AL stage) at equal
numbers of gradient evaluations on unseen test channels."""
import json, os, sys, time
import torch
from du import DUPG, shared_prior
from solvers import *

RES = os.path.join(os.path.dirname(__file__), '..', 'results')
lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
MC = int(sys.argv[1]) if len(sys.argv) > 1 else 120
BT = 40
cfg = Cfg(Ng=32, snr_c_dB=-20.0, eps_th_deg=0.5, eps_r_m=0.5)
t0 = time.time()
prior = shared_prior(cfg, Bt=32, seed=0)          # training channels: seed 90000 (disjoint from test seeds)
t_train = time.time() - t0
torch.save(prior, os.path.join(RES, 'learned_prior_Ng32.pt'))
lg('prior learned in %.0f s' % t_train)
helper = DUPG(cfg, 1, prior)                       # only its init_W (ZF users + swept sensing beam) is used
budgets = [(1, 20), (3, 20), (4, 25), (4, 50), (8, 50)]   # outer x inner AL steps
out = dict(budget=[], meta={}, cold={}, t_train=t_train)
for O, I in budgets:
    out['budget'].append(O * I if (O, I) != (8, 50) else 600)
rec = {m: {str(b): dict(rate=[], feas=[], rmse_th=[], time=[]) for b in out['budget']} for m in ('meta', 'cold')}
for bi in range(MC // BT):
    use_precision(False)
    ch64 = gen_channels(cfg, BT, seed=7000 + bi)
    use_precision(True)
    ch = cast(ch64)
    for (O, I), b in zip(budgets, out['budget']):
        # learned prior + short ALPG (budget = O*I gradient evaluations; for b=600 the same 8x50 + 200 extra AL steps)
        t = time.time()
        q = {k: v.unsqueeze(0).expand(BT, *v.shape).clone() for k, v in prior.items()}
        with torch.no_grad():
            q['Wr'], q['Wi'] = helper.init_W(q, ch)
            q = {k: v.detach().clone() for k, v in helper._proj(q).items()}
        q = al_pg(cfg, ch, 'circuit', q, O, I if b != 600 else 75)
        rm = evaluate(cfg, ch64, q, 'circuit'); tm = (time.time() - t) / BT
        # cold start ALPG with the same number of gradient evaluations (stage 1 gets 1/3 of the budget)
        t = time.time()
        s1 = b // 3
        rc = solve(cfg, ch64, 'prop', seed=bi, outer=O, inner=max(1, (b - s1) // O), init_steps=s1)
        tc = (time.time() - t) / BT
        for m, r, tt in (('meta', rm, tm), ('cold', rc, tc)):
            d = rec[m][str(b)]
            d['rate'] += r['rate'].tolist(); d['rmse_th'] += r['rmse_th'].tolist()
            d['feas'] += feasible(r, cfg).double().tolist(); d['time'].append(tt)
        e = lambda d: sum(a * c for a, c in zip(d['rate'], d['feas'])) / len(d['rate'])
        lg('batch', bi, 'budget', b, 'meta %.3f cold %.3f' % (e(rec['meta'][str(b)]), e(rec['cold'][str(b)])))
    out['meta'], out['cold'] = rec['meta'], rec['cold']
    json.dump(out, open(os.path.join(RES, 'E5_meta.json'), 'w'))
lg('done')
