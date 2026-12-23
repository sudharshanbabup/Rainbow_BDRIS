"""Studies on 81 design angles: the mechanism and group size studies, the illumination maps
with RMS bandwidth per angle, varactor quantization and unknown block gains on the dense designs."""
import sys, os, json, math, functools, torch
sys.argv = sys.argv[:1]
import rainbow as rb
import solvers
from robust import *
from dense_v5 import cfgs, Q_OPT, Q_VAL, OUTER

OUT = os.path.join(RES, 'v5_queue2.json')
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def dump(): json.dump(res, open(OUT, 'w'))
med = lambda v: sorted(v)[len(v) // 2]


def mech(MC=40):
    if 'mech' in res: return
    out = {}
    for tag, Ng, mode, fixW in (('dris_fixW', 1, 'circuit', True), ('dris_freeW', 1, 'circuit', False),
                                ('flat_fixW', 32, 'flat', True), ('flat_freeW', 32, 'flat', False),
                                ('fc_fixW', 32, 'circuit', True), ('fc_freeW', 32, 'circuit', False)):
        co, cv = cfgs(Ng)
        acc = dict(th=[], r=[])
        for bi in range(MC // BT):
            ch64 = channels(co, bi); use_precision(True); ch = cast(ch64)
            p = rainbow_init(co, ch, steps=200, seed=bi) if mode == 'circuit' else cast(init_params(co, BT, 'flat', bi))
            if fixW:
                p['Wr'] = p['Wr'][:, :1].clone(); p['Wi'] = p['Wi'][:, :1].clone(); project(p, co)
            p = sens_opt(co, ch, mode, p, 300 if mode == 'circuit' else 500, dict(LR_FLAT if mode == 'flat' else LR_CIRC))
            e = ev(cv, channels(cv, bi), p, mode); acc['th'] += L(e['rmse_th']); acc['r'] += L(e['rmse_r'])
        out[tag] = acc; lg('mech', tag, 'med th %.3f' % med(acc['th']))
    res['mech'] = out; dump()


def ngsens(MC=40):
    if 'ngsens' in res: return
    out = {}
    for Ng in (1, 2, 4, 8, 16, 32):
        co, cv = cfgs(Ng); acc = dict(th=[], r=[])
        for bi in range(MC // BT):
            ch64 = channels(co, bi); use_precision(True); ch = cast(ch64)
            p = rainbow_init(co, ch, steps=200, seed=bi)
            p = sens_opt(co, ch, 'circuit', p, 300, dict(LR_CIRC))
            e = ev(cv, channels(cv, bi), p, 'circuit'); acc['th'] += L(e['rmse_th']); acc['r'] += L(e['rmse_r'])
        out[str(Ng)] = acc; lg('ngsens', Ng, 'med th %.3f' % med(acc['th']))
    res['ngsens'] = out; dump()


def maps():
    if 'maps' in res: return
    out = {}; ufine = torch.linspace(-0.6, 0.6, 241)
    co, cv = cfgs(32)
    ch = gen_channels(co, 4, seed=101)
    _, rr = co.freqs(); df = co.freqs()[0]
    a = steer(co.N, ufine, rr)
    for tag, sch in (('flat', 'flat'), ('stage1_32', 'stage1'), ('prop32', 'prop')):
        use_precision(False)
        if sch == 'stage1':
            use_precision(True); p = rainbow_init(co, cast(ch), steps=200, seed=0); mode = 'circuit'
        else:
            r = solve(co, ch, sch, seed=0, outer=OUTER); p = r['p']; mode = r['mode']
        use_precision(False)
        q = {k: v.double() for k, v in p.items()}
        _, T, W = build(q, ch, co, mode)
        b = torch.einsum('bnmk,nqk->bnqm', T.transpose(-1, -2), a)
        R = W @ W.conj().transpose(-1, -2)
        ill = torch.einsum('bnqi,bnij,bnqj->bnq', b, R, b.conj()).real * (b.abs() ** 2).sum(-1)
        e = ev(cv, gen_channels(cv, 4, seed=101), q, mode)
        f = feasible(e, cv).double()
        i0 = int(torch.argmax(e['rate'] * (f + 0.01))) if sch != 'stage1' else 0
        E = ill[i0]                                    # [Nc,U]
        w = E / E.sum(0, keepdim=True)
        fbar = (w * df.view(-1, 1)).sum(0)
        brms = ((w * (df.view(-1, 1) - fbar) ** 2).sum(0)).sqrt() * 1000  # MHz
        out[tag] = dict(map=L(10 * torch.log10(E / E.max())), brms=L(brms), rate=e['rate'][i0].item(), feas=f[i0].item())
        lg('maps', tag, out[tag]['rate'], out[tag]['feas'])
    out['u'] = L(ufine); out['sector_u'] = [math.sin(math.radians(-15)), math.sin(math.radians(15))]
    res['maps'] = out; dump()


def quant():
    if 'quant' in res: return
    D = torch.load(os.path.join(RES, 'v5_designs.pt'))['prop32_e0.5']
    co, cv = cfgs(32); out = {}
    for b in (4, 5, 6, 7, 8, 10):
        acc = dict(rate=[], feas=[], th=[])
        for bi, p in enumerate(D):
            q = {k: v.clone().double() for k, v in p.items()}
            for kind in ('s', 'm'):
                x = (q['s' + kind] + q['b' + kind]) / 2; y = (q['s' + kind] - q['b' + kind]) / 2
                lev = 2 ** b - 1
                xq = torch.round(x.clamp(0, cv.xbar) / cv.xbar * lev) / lev * cv.xbar
                q['b' + kind], q['s' + kind] = xq - y, xq + y
            s = summ(ev(cv, channels(cv, bi), q, 'circuit'), cv)
            acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['th'] += s['rmse_th']
        out[str(b)] = acc; n = len(acc['rate'])
        lg('quant', b, 'feas %.3f med th %.3f' % (sum(acc['feas']) / n, med(acc['th'])))
    res['quant'] = out; dump()


def blocks():
    if 'blocks' in res: return
    D = torch.load(os.path.join(RES, 'v5_designs.pt')); out = {}
    for nb in (2, 4, 8):
        for tag in ('prop32', 'flat'):
            co, cv = cfgs(32); mode = 'flat' if tag == 'flat' else 'circuit'
            acc = dict(th=[], r=[], feas=[])
            for bi, p in enumerate(D['%s_e0.5' % tag]):
                s = summ(ev(cv, channels(cv, bi), p, mode, alpha_blocks=nb), cv)
                acc['th'] += s['rmse_th']; acc['r'] += s['rmse_r']; acc['feas'] += s['feas']
            out['%s_nb%d' % (tag, nb)] = acc
            lg('blocks', tag, nb, 'med th %.3f med r %.3f' % (med(acc['th']), med(acc['r'])))
    # designs that know the block model (nb = 2), angle target relaxed to 1.0 deg and range to 1.0 m
    for tag, sch in (('prop32', 'prop'), ('flat', 'flat')):
        co, cv = cfgs(32, 1.0, 1.0); mode = 'flat' if sch == 'flat' else 'circuit'
        solvers.metrics = functools.partial(rb.metrics, alpha_blocks=2)
        acc = dict(rate=[], feas=[], th=[], r=[])
        for bi in range(2):
            r = solve(co, channels(co, bi), sch, seed=bi, outer=OUTER)
            s = summ(ev(cv, channels(cv, bi), r['p'], mode, alpha_blocks=2), cv)
            for k, kk in (('rate', 'rate'), ('feas', 'feas'), ('th', 'rmse_th'), ('r', 'rmse_r')): acc[k] += s[kk]
        solvers.metrics = rb.metrics
        out['%s_aware_nb2_e1.0' % tag] = acc; n = len(acc['rate'])
        lg('blocks aware', tag, 'eff %.3f feas %.3f' % (sum(a * f for a, f in zip(acc['rate'], acc['feas'])) / n, sum(acc['feas']) / n))
    res['blocks'] = out; dump()


def lossy_eval():
    """lossless dense designs (prop32_e0.5) evaluated with a series resistance R in every branch"""
    if 'lossy_eval' in res: return
    D = torch.load(os.path.join(RES, 'v5_designs.pt'))['prop32_e0.5']; out = {}
    for R in (0.1, 0.5, 1.0, 2.0):
        co, cv = cfgs(32, 0.5, R_ohm=R); acc = dict(rate=[], feas=[], th=[], refl=[])
        for bi, p in enumerate(D):
            q = {k: v.clone().double() for k, v in p.items()}
            e = ev(cv, channels(cv, bi), q, 'circuit'); s = summ(e, cv)
            acc['rate'] += s['rate']; acc['feas'] += s['feas']; acc['th'] += s['rmse_th']
            acc['refl'] += L((e['Th'].abs() ** 2).sum((-1, -2, -3)).mean(1) / cv.N)
        out[str(R)] = acc; n = len(acc['rate'])
        lg('lossy_eval', R, 'feas %.3f med th %.3f refl %.3f' % (sum(acc['feas']) / n, med(acc['th']), sum(acc['refl']) / n))
    res['lossy_eval'] = out; dump()


if __name__ == '__main__':
    for job in ('maps', 'lossy_eval', 'quant', 'blocks', 'mech', 'ngsens'):
        globals()[job]()
