"""Tails of the exact conditional RCRBs of ONE OFDM symbol (L = 1).
A realized symbol has covariance W s s^H W^H. For each of the 80 drops, DR random symbols; per symbol we keep the
largest RCRB over the 241 angles and the RCRB at the angle where the averaged FIM is worst.
usage: tail_v11.py designs.pt key mode margin_tag DR mod   ->   results/v11_tail_<tag>_<mod>.npz"""
import sys, os, math
ARG = sys.argv[1:]
import numpy as np, torch
from dense_v5 import *
from rainbow import metrics
torch.set_grad_enabled(False)
des, key, mode, tag, DR, mod = ARG[0], ARG[1], ARG[2], ARG[3], int(ARG[4]), ARG[5]
D = torch.load(os.path.join(RES, des)); D = D[key] if isinstance(D, dict) else D
co, cv = cfgs(32, 0.5)
A = {k: [] for k in ('nom_th', 'nom_r', 'th', 'r', 'th_hard', 'r_hard', 'rate')}
for bi, p in enumerate(D):
    use_precision(False); ch = channels(cv, bi)
    Th, T, W = build({k: v.double() for k, v in p.items()}, ch, cv, mode)
    R0, c0, r0 = metrics(T, W, ch, cv)
    A['nom_th'].append(torch.rad2deg(c0.sqrt()).max(1).values.numpy()); A['nom_r'].append(r0.sqrt().max(1).values.numpy())
    A['rate'].append(R0.numpy()); it, ir = c0.argmax(1), r0.argmax(1); ii = torch.arange(len(it))
    g = torch.Generator().manual_seed(9000 + bi); acc = {k: [] for k in ('th', 'r', 'th_hard', 'r_hard')}
    for d in range(DR):
        sh = W.shape[:2] + (W.shape[-1], 1)
        if mod == 'qpsk': s = torch.exp(1j * (math.pi / 4 + math.pi / 2 * torch.randint(0, 4, sh, generator=g).double()))
        else: s = torch.complex(torch.randn(sh, generator=g, dtype=torch.float64), torch.randn(sh, generator=g, dtype=torch.float64)) / math.sqrt(2)
        _, c, r = metrics(T, torch.cat([W @ s, torch.zeros_like(W[..., 1:])], -1), ch, cv)
        th = torch.rad2deg(c.sqrt()); rr = r.sqrt()
        acc['th'].append(th.max(1).values.numpy()); acc['r'].append(rr.max(1).values.numpy())
        acc['th_hard'].append(th[ii, it].numpy()); acc['r_hard'].append(rr[ii, ir].numpy())
    for k in acc: A[k].append(np.stack(acc[k], 1))          # drops x symbols
np.savez(os.path.join(RES, 'v11_tail_%s_%s.npz' % (tag, mod)), **{k: np.concatenate(v, 0) for k, v in A.items()})
print('done', tag, mod, flush=True)
