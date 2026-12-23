"""Adds the rainbow-stage map (fully connected, before the joint AL stage) to E1_maps.json."""
import json, math, torch, os
from solvers import *
R = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1_maps.json')
out = json.load(open(R))
use_precision(False)
cfg = Cfg(Ng=32, snr_c_dB=-20.0, eps_th_deg=0.5, eps_r_m=0.5)
ch = gen_channels(cfg, 4, seed=101)
use_precision(True)
p = rainbow_init(cfg, cast(ch), steps=200, seed=1)
use_precision(False)
p = {k: v.double() for k, v in p.items()}
_, T, W = build(p, ch, cfg, 'circuit')
_, rr = cfg.freqs()
uf = torch.tensor(out['u'])
a = steer(cfg.N, uf, rr)
b = torch.einsum('bnmk,nqk->bnqm', T.transpose(-1, -2), a)
Rw = W @ W.conj().transpose(-1, -2)
ill = torch.einsum('bnqi,bnij,bnqj->bnq', b, Rw, b.conj()).real * (b.abs() ** 2).sum(-1)
r = evaluate(cfg, ch, p, 'circuit')
i0 = 0
out['stage1_32'] = dict(map=(10 * torch.log10(ill[i0] / ill[i0].max())).tolist(), rate=r['rate'][i0].item(),
                        rmse_th=r['rmse_th'][i0].item())
json.dump(out, open(R, 'w'))
print('ok', out['stage1_32']['rmse_th'])
