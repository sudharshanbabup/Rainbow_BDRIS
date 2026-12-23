"""Tunes the fixed inductor value of the capacitor-only baseline on 40 drops that no other study uses (seed 8020)."""
from main_v11 import *
import main_v11 as m
f = os.path.join(RES, "v11_varc_tune.json"); out = json.load(open(f)) if os.path.exists(f) else {}
for y0 in (0.05, 0.1, 0.2, 0.3, 0.4, 0.9, 1.7, 2.8, 4.4):
    if str(y0) in out: continue
    m.Y0[0] = y0; m.KIND[0] = 'varc'; co, cv = m.cfgs(32, .5, 'varc')
    r = solve(co, channels(co, 20), 'prop', seed=0, outer=12); s = summ(ev(cv, channels(cv, 20), r['p'], 'circuit'), cv)
    out[str(y0)] = s; lg('varc y0 %.1f' % y0, 'eff %.3f' % (sum(a * b for a, b in zip(s['rate'], s['feas'])) / 40), 'feas', sum(s['feas']), 'med th %.3f' % sorted(s['rmse_th'])[20], 'med r %.3f' % sorted(s['rmse_r'])[20])
json.dump({str(k): v for k, v in out.items()}, open(os.path.join(RES, 'v11_varc_tune.json'), 'w'))
