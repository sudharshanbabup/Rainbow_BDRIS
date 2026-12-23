"""Exact conditional CRB for ONE OFDM symbol (L = 1) with random unit variance streams.
R_n = W W^H is the ensemble covariance; a realized symbol has W s s^H W^H (rank one). metrics() is linear in W W^H,
so passing W s (M x 1) gives the exact conditional FIM of that symbol."""
import sys, json, os, math, torch
from dense_v5 import *
from rainbow import metrics
import robust
RES_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
D = torch.load(os.path.join(RES_, 'v5_designs.pt'))
DR = 20
out = {}
torch.set_grad_enabled(False)
for tag, Ng, mode in (('prop32_e0.5', 32, 'circuit'), ('flat_e0.5', 32, 'flat'), ('prop8_e0.5', 8, 'circuit')):
    co, cv = cfgs(Ng, 0.5)
    for mod in ('qpsk', 'gauss'):
        A = dict(nom_th=[], nom_r=[], th=[], r=[], ratio_th=[], ratio_r=[], avg_th=[], avg_r=[])
        for bi, p in enumerate(D[tag]):
            use_precision(False); ch = channels(cv, bi)
            Th, T, W = build({k: v.double() for k, v in p.items()}, ch, cv, mode)
            _, c0, r0 = metrics(T, W, ch, cv)
            g = torch.Generator().manual_seed(77 + bi); at = 0; ar = 0
            for d in range(DR):
                sh = W.shape[:2] + (W.shape[-1], 1)
                if mod == 'qpsk':
                    q = torch.randint(0, 4, sh, generator=g); s = torch.exp(1j * (math.pi / 4 + math.pi / 2 * q.double()))
                else:
                    s = torch.complex(torch.randn(sh, generator=g, dtype=torch.float64), torch.randn(sh, generator=g, dtype=torch.float64)) / math.sqrt(2)
                Ws = torch.cat([W @ s, torch.zeros_like(W[..., 1:])], -1)
                _, c, r = metrics(T, Ws, ch, cv)
                th = torch.rad2deg(c.sqrt()); rr = r.sqrt()
                A['th'] += th.max(1).values.tolist(); A['r'] += rr.max(1).values.tolist()
                A['ratio_th'] += (c / c0).sqrt().flatten()[::7].tolist(); A['ratio_r'] += (r / r0).sqrt().flatten()[::7].tolist()
                at = at + c; ar = ar + r
            A['avg_th'] += torch.rad2deg((at / DR).sqrt()).max(1).values.tolist(); A['avg_r'] += (ar / DR).sqrt().max(1).values.tolist()
            A['nom_th'] += torch.rad2deg(c0.sqrt()).max(1).values.tolist(); A['nom_r'] += r0.sqrt().max(1).values.tolist()
        import numpy as np
        print(tag, mod, {k: [round(float(np.quantile(v, q)), 3) for q in (.1, .5, .9)] for k, v in A.items()}, flush=True)
        A.pop('ratio_th'); A.pop('ratio_r'); out[tag + '_' + mod] = A
json.dump(out, open(os.path.join(RES_, 'v6_wave.json'), 'w'))
