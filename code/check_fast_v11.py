import torch, time, math
import rainbow as rb, solvers, fast_v11 as F
from robust import *
co = Cfg(Ng=32, Q=161, snr_c_dB=-20.0)
ch = channels(co, 0); ch = {k: (v[:8] if k in ('G','H','uk') else v) for k, v in ch.items()}
D = torch.load(os.path.join(RES, 'v9_designs.pt'))
for key, mode in (('prop_Q161_m0.95', 'circuit'), ('flat_Q161_m0.95', 'flat')):
    p = {k: v[:8].double() for k, v in D[key][0].items()}
    for R in ((0., .5) if mode == 'circuit' else (0.,)):
        c = replace(co, R_ohm=R)
        for v in p.values(): v.requires_grad_(True)
        out = []
        for b, m in ((rb.build, rb.metrics), (F.build, F.metrics)):
            _, T, W = b(p, ch, c, mode); r, x, y = m(T, W, ch, c)
            g = torch.autograd.grad((r.sum() + x.log().sum() + y.log().sum()), list(p.values())); out.append((r, x, y, *g))
        print(key, R, ['%.1e' % ((u - v).abs().max() / u.abs().max()).item() for u, v in zip(*out)])
        for v in p.values(): v.requires_grad_(False)
use_precision(True)
ch = channels(co, 0); use_precision(True); ch = cast(ch); p = cast(D['prop_Q161_m0.95'][0])
for nm, b, m in (('old', rb.build, rb.metrics), ('new', F.build, F.metrics)):
    for v in p.values(): v.requires_grad_(True)
    t = time.time()
    for _ in range(3):
        _, T, W = b(p, ch, co, 'circuit'); r, x, y = m(T, W, ch, co); torch.autograd.grad(r.sum() + x.log().sum(), list(p.values()))
    print(nm, 'ms per drop-evaluation %.2f' % ((time.time() - t) / 3 / 40 * 1e3))

# C path in float32 against the float64 reference
for mode, key, R, fc in (('circuit','prop_Q161_m0.95',0.,28.),('circuit','prop_Q161_m0.95',.5,28.),('flat','flat_Q161_m0.95',0.,28.),('circuit','prop_Q161_m0.95',0.,10.)):
    c = replace(co, R_ohm=R, fc=fc); G = []
    for single, b, m in ((False, rb.build, rb.metrics), (True, F.build, F.metrics)):
        use_precision(False); ch = gen_channels(c, 8, 8000); use_precision(single); ch = cast(ch); p = {k: v[:8] for k, v in cast(D[key][0]).items()}
        for v in p.values(): v.requires_grad_(True)
        _, T, W = b(p, ch, c, mode); r, x, y = m(T, W, ch, c)
        g = torch.autograd.grad(r.sum() + x.log().sum() + y.log().sum(), list(p.values())); G.append([z.detach().double() for z in (r, x, y, *g)])
    print('C', mode, R, fc, ['%.1e' % ((u - v).abs().max() / u.abs().max()).item() for u, v in zip(*G)])
