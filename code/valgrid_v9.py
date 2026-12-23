"""Re-validate stored designs on 241, 481 and 961 angles (does the 241-angle check miss anything?).
-> results/v9_valgrid.json"""
import os, json, numpy as np, torch
import dense_v5 as d
from dense_v5 import *
from rainbow import metrics
torch.set_grad_enabled(False)
out = {}
for f, key, mode, off in (('v5_designs.pt', 'prop32_e0.5', 'circuit', 0), ('v9_designs.pt', 'prop_Q161_m0.95', 'circuit', 0),
                     ('v9_designs.pt', 'flat_Q161_m0.95', 'flat', 0), ('v9_fresh_designs.pt', 'prop_Q161_m0.95', 'circuit', 10)):
    D = torch.load(os.path.join(RES, f))[key]
    for Q in (241, 481, 961):
        d.Q_VAL = Q; _, cv = d.cfgs(32, 0.5); m = []
        for bi, p in enumerate(D):
            use_precision(False); ch = channels(cv, bi + off)
            _, T, W = build({k: v.double() for k, v in p.items()}, ch, cv, mode)
            _, c, r = metrics(T, W, ch, cv)
            m.append(torch.maximum(torch.rad2deg(c.sqrt()).max(1).values / .5, r.sqrt().max(1).values / .5).numpy())
        m = np.concatenate(m); k = '%s%s_%d' % (key, '_fresh' if off else '', Q); out[k] = m.tolist()
        print(k, 'feasible', int((m <= 1.02).sum()), 'median %.4f max %.4f' % (np.median(m), m.max()), flush=True)
json.dump(out, open(os.path.join(RES, 'v9_valgrid.json'), 'w'))
