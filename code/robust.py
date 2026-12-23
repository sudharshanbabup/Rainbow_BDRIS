"""Impairments, detection and convergence studies. Usage: python3 robust.py <name> [MC]
  designs      saved design set (proposed Ng=32, Ng=8, ideal flat) at eps = 0.5 deg, seeds 8000+
  tolerance    component tolerances 1, 5, 10 %           (evaluation of saved designs)
  losses       series resistance 0.1 ... 2 Ohm             (evaluation of saved designs)
  reflect      frequency dependent target reflectivity     (evaluation of saved designs)
  doppler      exact single symbol OFDM model with ICI and unknown Doppler (CRB), user ICI in the rate
  multitarget  matched filter / CLEAN estimator, 1-5 targets: detection probability, RMSE, RMSE vs root CRB
  csi          designs computed from imperfect channel estimates (NMSE 0.05 ... 0.3), evaluated on true channels
  mechanisms   RIS dispersion vs BS precoder diversity (fixed / per subcarrier precoder, dispersive / flat surface)
  convergence  stage 1 parametrisations, stage 2 algorithms, multipliers, initialisation sensitivity
  lcpgen       learned prior: number of training drops, training seeds, distribution shifts
  components   C_max x L_min table (best achievable sector coverage)
  timing       per iteration cost breakdown
Results: ../results/v2_<name>.json"""
import json, math, os, sys, time
import torch
import rainbow as rb
from rainbow import *
from solvers import *

RES = os.path.join(os.path.dirname(__file__), '..', 'results')
BT = 40
BASE = dict(snr_c_dB=-20.0, eps_th_deg=0.5, eps_r_m=0.5)
lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, 'v2_' + name + '.json'), 'w'))


def L(x):
    return x.detach().double().cpu().tolist()


def summ(r, cfg, wn=None):
    f = feasible(r, cfg).double()
    return dict(rate=L(r['rate']), feas=L(f), rmse_th=L(r['rmse_th']), rmse_r=L(r['rmse_r']))


def ev(cfg, ch, p, mode, **kw):
    """float64 evaluation with optional lossy / perturbed circuit / reflectivity weights / user ICI"""
    prev = torch.get_default_dtype()
    use_precision(False)
    q = {k: v.double() for k, v in p.items()}
    ch = {k: (v.to(torch.complex128) if torch.is_tensor(v) and v.is_complex() else (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)) for k, v in ch.items()}
    wn = kw.pop('wn', None); ici = kw.pop('ici', 0.0); ab = kw.pop('alpha_blocks', None)
    with torch.no_grad():
        Th, T, W = build(q, ch, cfg, mode, **kw)
        rate, cth, cr = metrics(T, W, ch, cfg, wn=wn, ici=ici, alpha_blocks=ab)
    use_precision(prev == torch.float32)
    return dict(rate=rate, rmse_th=cth.max(-1).values.sqrt() * 180 / math.pi, rmse_r=cr.max(-1).values.sqrt(),
                crb_th=cth, crb_r=cr, Th=Th)


SCHEMES = [('prop32', 32, 'prop'), ('prop8', 8, 'prop'), ('flat', 32, 'flat')]


def load_designs():
    return torch.load(os.path.join(RES, 'v2_designs.pt'))


def channels(cfg, bi):
    use_precision(False)
    return gen_channels(cfg, BT, seed=8000 + bi)


# ------------------------------------------------------------------------------------------- design set
def designs(MC=120):
    D = {}
    for tag, Ng, sch in SCHEMES:
        D[tag] = []
        for bi in range(MC // BT):
            cfg = Cfg(Ng=Ng, **BASE)
            r = solve(cfg, channels(cfg, bi), sch, seed=bi)
            D[tag].append(r['p'])
            lg('design', tag, bi, 'eff %.3f' % (r['rate'] * feasible(r, cfg).double()).mean())
    torch.save(D, os.path.join(RES, 'v2_designs.pt'))


# ------------------------------------------------------------------------------------------- tolerances
def tolerance(MC=None, draws=5):
    D = load_designs(); out = {}
    for tag, Ng, sch in SCHEMES[:2]:
        cfg = Cfg(Ng=Ng, **BASE)
        out[tag] = {}
        for t in (0.0, 0.01, 0.05, 0.10):
            acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[])
            for bi, p in enumerate(D[tag]):
                ch = channels(cfg, bi)
                for d in range(draws if t > 0 else 1):
                    tol = tolerance_draw(p, cfg, t, seed=100 * bi + d) if t > 0 else None
                    s = summ(ev(cfg, ch, p, 'circuit', tol=tol), cfg)
                    for k in acc: acc[k] += s[k]
            out[tag][str(t)] = acc
            n = len(acc['rate'])
            lg('tol', tag, t, 'eff %.3f feas %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n, sum(acc['feas']) / n))
    save('tolerance', out)


# ------------------------------------------------------------------------------------------- losses
def losses(MC=None):
    D = load_designs(); out = {}
    for tag, Ng, sch in SCHEMES[:2]:
        cfg = Cfg(Ng=Ng, **BASE)
        out[tag] = {}
        for R in (0.0, 0.1, 0.5, 1.0, 2.0):
            acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[], eff_refl=[], span=[])
            for bi, p in enumerate(D[tag]):
                ch = channels(cfg, bi)
                r = ev(cfg, ch, p, 'circuit', R_ohm=R)
                s = summ(r, cfg)
                for k in s: acc[k] += s[k]
                Th = r['Th']  # reflected power fraction of a unit incident wave (mean over random waves = ||Theta||_F^2/N)
                acc['eff_refl'] += L((Th.abs() ** 2).sum((-1, -2, -3)).mean(1) / cfg.N)
                # angular span of the peak round trip gain
                _, T, W = build({k: v.double() for k, v in p.items()}, ch, cfg, 'circuit', R_ohm=R)
                acc['span'] += L(peak_span(cfg, T, W))
            out[tag][str(R)] = acc
            n = len(acc['rate'])
            lg('loss', tag, R, 'eff %.3f feas %.3f refl %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n,
                                                               sum(acc['feas']) / n, sum(acc['eff_refl']) / n))
    save('losses', out)


def peak_dirs(cfg, T, W, uf=None):
    _, rr = cfg.freqs()
    uf = torch.linspace(-0.8, 0.8, 641) if uf is None else uf
    a = steer(cfg.N, uf, rr)
    b = torch.einsum('bnmk,nqk->bnqm', T.transpose(-1, -2), a)
    R = W @ W.conj().transpose(-1, -2)
    ill = torch.einsum('bnqi,bnij,bnqj->bnq', b, R, b.conj()).real * (b.abs() ** 2).sum(-1)
    return uf[ill.argmax(-1)]


def peak_span(cfg, T, W):
    u = peak_dirs(cfg, T, W)
    return (u.max(-1).values - u.min(-1).values) / (2 / cfg.N)


# ------------------------------------------------------------------------------------------- reflectivity
def reflect(MC=None, draws=5, win=8):
    D = load_designs(); out = {}
    for tag, Ng, sch in SCHEMES:
        cfg = Cfg(Ng=Ng, **BASE)
        mode = 'flat' if sch == 'flat' else 'circuit'
        out[tag] = {}
        for s_ in (0.0, 0.1, 0.3, 0.5):
            acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[])
            for bi, p in enumerate(D[tag]):
                ch = channels(cfg, bi)
                for d in range(draws if s_ > 0 else 1):
                    g = torch.Generator().manual_seed(1000 * bi + d)
                    z = (torch.randn(BT, cfg.Nc + win, generator=g) + 1j * torch.randn(BT, cfg.Nc + win, generator=g)) / math.sqrt(2)
                    k = torch.ones(win) / math.sqrt(win)  # moving average keeps unit variance, correlation over win subcarriers
                    zs = torch.stack([(z[:, i:i + win] * k).sum(-1) for i in range(cfg.Nc)], -1)
                    wn = (1 + s_ * zs).abs() ** 2
                    sm = summ(ev(cfg, ch, p, mode, wn=wn), cfg)
                    for kk in acc: acc[kk] += sm[kk]
            out[tag][str(s_)] = acc
            n = len(acc['rate'])
            lg('reflect', tag, s_, 'feas %.3f med rmse %.3f' % (sum(acc['feas']) / n, sorted(acc['rmse_th'])[n // 2]))
    save('reflect', out)


# ------------------------------------------------------------------------------------------- Doppler
def doppler(MC=None, nch=20, seed=0):
    """Exact single symbol model after the FFT: y_n = sum_m C_nm(eps) alpha e^{-j w_m tau} A_m x_m + z_n,
    C_nm(eps) = (1/Nc) sum_t exp(j 2 pi (m - n + eps) t / Nc), eps = f_D / subcarrier spacing.
    Unknown parameters [theta, tau, f_D, Re alpha, Im alpha]; FIM by automatic differentiation (float64).
    Known QPSK symbols with S S^H/L != I exactly (one symbol), so the static column uses the same symbols."""
    use_precision(False)
    D = load_designs(); out = {}
    vels = [0, 10, 30, 60, 100]  # km/h
    c = 299792458.0
    for tag, Ng, sch in SCHEMES[0:1] + SCHEMES[2:3]:
        cfg = Cfg(Ng=Ng, **BASE)
        mode = 'flat' if sch == 'flat' else 'circuit'
        p = {k: v[:nch].double() for k, v in D[tag][0].items()}
        ch = {k: (v[:nch] if torch.is_tensor(v) and v.dim() >= 3 and v.shape[0] == BT else v) for k, v in channels(cfg, 0).items()}
        Th, T, W = build(p, ch, cfg, mode)
        g = torch.Generator().manual_seed(seed)
        S = (torch.randint(0, 2, (nch, cfg.Nc, cfg.K + 1, 1), generator=g) * 2 - 1 +
             1j * (torch.randint(0, 2, (nch, cfg.Nc, cfg.K + 1, 1), generator=g) * 2 - 1)) / math.sqrt(2)
        X = (W @ S.to(rb.CDT))[..., 0]  # [nch,Nc,M]
        df_sc = cfg.B / cfg.Nc * 1e9  # Hz
        alpha = math.sqrt(10 ** ((cfg.snr_s_dB - cfg.snr_c_dB) / 10))
        dfn = cfg.freqs()[0] * 1e9
        rr = cfg.freqs()[1]
        tgrid = torch.arange(cfg.Nc, dtype=torch.float64)
        KMN = (torch.arange(cfg.Nc).view(1, -1, 1) - torch.arange(cfg.Nc).view(-1, 1, 1)).double()  # m - n
        res = {str(v): dict(rmse_th=[], rmse_r=[], rmse_th_static=[], rmse_r_static=[]) for v in vels}
        for b in range(nch):
            Tb, Xb = T[b], X[b]
            for q in range(cfg.Q):
                th0 = ch['th'][q].item()
                for v in vels:
                    fD = 2 * (v / 3.6) * cfg.fc * 1e9 / c

                    def mu(xi):
                        th, tau, fd, aR, aI = xi[0], xi[1], xi[2], xi[3], xi[4]
                        idx = torch.arange(cfg.N, dtype=torch.float64)
                        a = torch.exp(1j * math.pi * rr.view(-1, 1) * idx * torch.sin(th))
                        bb = torch.einsum('nkm,nk->nm', Tb, a)
                        sm = bb * (bb * Xb).sum(-1, keepdim=True)  # A_m x_m
                        ph = torch.exp(-2j * math.pi * dfn * tau * 1e-9).view(-1, 1)
                        eps = fd / df_sc
                        C = torch.exp(2j * math.pi * tgrid.view(1, 1, -1) * (KMN + eps) / cfg.Nc).mean(-1)  # [n,m]
                        y = C @ ((aR + 1j * aI) * ph * sm)
                        return torch.cat([y.real.flatten(), y.imag.flatten()])
                    xi0 = torch.tensor([th0, 5.0, fD, alpha, 0.0], dtype=torch.float64)
                    Jm = torch.autograd.functional.jacobian(mu, xi0, strategy='forward-mode', vectorize=True)  # [2*Nc*M, 5]
                    F = 2 * Jm.T @ Jm  # (2/sigma^2) Re(J^H J) with real stacking: sigma^2/2 per real dimension
                    Ci = torch.linalg.inv(F)
                    Cs = torch.linalg.inv(F[[0, 1, 3, 4]][:, [0, 1, 3, 4]])  # f_D known (static model)
                    res[str(v)]['rmse_th'].append(math.sqrt(Ci[0, 0]) * 180 / math.pi)
                    res[str(v)]['rmse_r'].append(math.sqrt(Ci[1, 1]) * C_LIGHT / 2)
                    res[str(v)]['rmse_th_static'].append(math.sqrt(Cs[0, 0]) * 180 / math.pi)
                    res[str(v)]['rmse_r_static'].append(math.sqrt(Cs[1, 1]) * C_LIGHT / 2)
        # user mobility: inter carrier interference fraction (pi eps)^2 / 3 (small eps), users at the same speeds
        rates = {}
        for v in vels:
            eps = 2 * (v / 3.6) * cfg.fc * 1e9 / c / 2 / df_sc  # one way Doppler for users
            ici = (math.pi * eps) ** 2 / 3
            rates[str(v)] = dict(ici=ici, rate=L(metrics(T, W, ch, cfg, ici=ici)[0]))
        out[tag] = dict(sensing=res, rates=rates, eps_max=2 * (100 / 3.6) * cfg.fc * 1e9 / c / df_sc)
        lg('doppler', tag, {v: (round(max(res[str(v)]['rmse_th']), 4), round(max(res[str(v)]['rmse_th_static']), 4)) for v in vels})
    save('doppler', out)


# ------------------------------------------------------------------------------------------- multi target
def multitarget(MC=None, trials=200, nU=241, nfft=1024, gains_dB=(0.0, 6.0, 12.0)):
    """Echo of Kt point targets, one OFDM symbol with known QPSK symbols; matched filter in angle and delay with
    successive cancellation (CLEAN); threshold for a 1 % probability of any false peak from noise only runs."""
    use_precision(False)
    D = load_designs(); out = {}
    for tag, Ng, sch in SCHEMES[0:1] + SCHEMES[2:3]:
        cfg = Cfg(Ng=Ng, **BASE)
        mode = 'flat' if sch == 'flat' else 'circuit'
        p = {k: v.double() for k, v in D[tag][0].items()}
        ch = channels(cfg, 0)
        with torch.no_grad():
            Th, T, W = build(p, ch, cfg, mode)
        alpha = math.sqrt(10 ** ((cfg.snr_s_dB - cfg.snr_c_dB) / 10))
        dfn, rr = cfg.freqs()
        thg = torch.linspace(math.radians(-16), math.radians(16), nU)
        a = steer(cfg.N, torch.sin(thg), rr)  # [Nc,U,N]
        rmax = C_LIGHT / 2 * cfg.Nc / cfg.B  # unambiguous range (m)
        tau_grid = torch.arange(nfft) * (cfg.Nc / cfg.B) / nfft  # ns
        res = {}
        g = torch.Generator().manual_seed(7)

        def stat_and_v(Y, X, Tb):
            bb = torch.einsum('nkm,nuk->num', Tb, a)               # b_n(theta) [Nc,U,M]
            v = bb * (bb * X.unsqueeze(1)).sum(-1, keepdim=True)   # A_n(theta) x_n
            z = (v.conj() * Y.unsqueeze(1)).sum(-1)                # [Nc,U]
            en = (v.abs() ** 2).sum((0, 2))                         # [U]
            # delay profile: sum_n z_n exp(+j 2 pi df_n tau)
            ph = torch.exp(2j * math.pi * dfn.view(-1, 1) * tau_grid.view(1, -1))  # [Nc,T]
            prof = (z.T @ ph).abs() ** 2 / en.view(-1, 1)          # [U,T]
            return prof, v, en

        def one(Kt, b, noise_only=False):
            Tb = T[b]
            S = (torch.randint(0, 2, (cfg.Nc, cfg.K + 1, 1), generator=g) * 2 - 1 +
                 1j * (torch.randint(0, 2, (cfg.Nc, cfg.K + 1, 1), generator=g) * 2 - 1)) / math.sqrt(2)
            X = (W[b] @ S.to(rb.CDT))[..., 0]
            Y = (torch.randn(cfg.Nc, cfg.M, generator=g) + 1j * torch.randn(cfg.Nc, cfg.M, generator=g)) / math.sqrt(2)
            th_t = math.radians(-15) + math.radians(30) * torch.rand(Kt, generator=g)
            r_t = 1.0 + (rmax - 2.0) * torch.rand(Kt, generator=g)
            if not noise_only:
                for t in range(Kt):
                    at = steer(cfg.N, torch.sin(th_t[t:t + 1]), rr)[:, 0]
                    bt = torch.einsum('nkm,nk->nm', Tb, at)
                    sig = bt * (bt * X).sum(-1, keepdim=True)
                    ph = torch.exp(-2j * math.pi * dfn * (2 * r_t[t] / C_LIGHT)).view(-1, 1)
                    phase = torch.exp(2j * math.pi * torch.rand(1, generator=g))
                    Y = Y + alpha * phase * ph * sig
            return Y, X, th_t, r_t

        # threshold: 99th percentile of the largest normalised peak under noise only
        mx = []
        for it in range(100):
            Y, X, _, _ = one(1, it % BT, noise_only=True)
            prof, _, _ = stat_and_v(Y, X, T[it % BT])
            mx.append(prof.max().item())
        thr = sorted(mx)[98]
        a0 = alpha
        for gdb in gains_dB:  # coherent integration of 10^(g/10) symbols = echo SNR gain of g dB
          alpha = a0 * 10 ** (gdb / 20)
          res_g = {}
          for Kt in (1, 2, 3, 5):
              det = 0; tot = 0; fa = 0; e_th = []; e_r = []; crb1 = []
              for it in range(trials):
                  b = it % BT
                  Y, X, th_t, r_t = one(Kt, b)
                  Yr = Y.clone(); found = []
                  for k in range(Kt + 2):
                      prof, v, en = stat_and_v(Yr, X, T[b])
                      pk = prof.max()
                      if pk < thr:
                          break
                      iu, it_ = divmod(int(prof.argmax()), nfft)
                      th_h, tau_h = thg[iu].item(), tau_grid[it_].item()
                      ph = torch.exp(-2j * math.pi * dfn * tau_h).view(-1, 1)
                      vv = v[:, iu] * ph
                      ah = (vv.conj() * Yr).sum() / (vv.abs() ** 2).sum()
                      Yr = Yr - ah * vv
                      found.append((th_h, tau_h * C_LIGHT / 2))
                  used = set()
                  for t in range(Kt):
                      best = None
                      for i, (th_h, r_h) in enumerate(found):
                          if i in used: continue
                          dth = abs(math.degrees(th_h - th_t[t].item())); dr = abs(r_h - r_t[t].item())
                          if dth < 1.5 and dr < 0.5 and (best is None or dth < best[1]):
                              best = (i, dth, dr)
                      tot += 1
                      if best is not None:
                          used.add(best[0]); det += 1; e_th.append(best[1]); e_r.append(best[2])
                  fa += len(found) - len(used)
              rm = lambda e: math.sqrt(sum(x * x for x in e) / max(len(e), 1))
              res_g[str(Kt)] = dict(pd=det / tot, fa_per_trial=fa / trials, rmse_th=rm(e_th), rmse_r=rm(e_r), n=len(e_th))
              lg('multi', tag, gdb, Kt, res_g[str(Kt)])
          res[str(gdb)] = res_g
          # root CRB at this SNR (averaged over the grid) for the single target comparison
          res[str(gdb) + '_rcrb_th_mean'] = (r_ := ev(cfg, ch, p, mode))['crb_th'].sqrt().mean().item() * 180 / math.pi / 10 ** (gdb / 20)
        # root CRB averaged over the sector for comparison with Kt = 1
        res['rcrb_th_mean'] = (r_ := ev(cfg, ch, p, mode))['crb_th'].sqrt().mean().item() * 180 / math.pi
        res['rcrb_r_mean'] = r_['crb_r'].sqrt().mean().item()
        res['threshold'] = thr
        out[tag] = res
    save('multitarget', out)


# ------------------------------------------------------------------------------------------- imperfect CSI
def csi(MC=80):
    out = {}
    for tag, Ng, sch in SCHEMES[0:1] + SCHEMES[2:3]:
        cfg = Cfg(Ng=Ng, **BASE)
        out[tag] = {}
        for nmse in (0.0, 0.05, 0.1, 0.2, 0.3):
            acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[])
            for bi in range(MC // BT):
                ch = channels(cfg, bi)
                g = torch.Generator().manual_seed(9000 + bi)
                cg = lambda x: (torch.randn(x.shape, generator=g) + 1j * torch.randn(x.shape, generator=g)) / math.sqrt(2)
                est = dict(ch); est['G'] = ch['G'] + math.sqrt(nmse) * cg(ch['G']); est['H'] = ch['H'] + math.sqrt(nmse) * cg(ch['H'])
                r = solve(cfg, est, sch, seed=bi)
                s = summ(ev(cfg, ch, r['p'], r['mode']), cfg)   # evaluated on the true channels
                for k in acc: acc[k] += s[k]
            out[tag][str(nmse)] = acc
            n = len(acc['rate'])
            lg('csi', tag, nmse, 'eff %.3f feas %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n, sum(acc['feas']) / n))
            save('csi', out)


# ------------------------------------------------------------------------------------------- mechanisms
def sens_opt(cfg, ch, mode, p, steps, lrs, beta=8.0):
    """minimise the smooth maximum of log(CRB/eps^2) over angle and range at all grid angles (sensing only)"""
    p = {k: v.clone() for k, v in p.items()}
    opt = Adam(p, dict(lrs))
    for it in range(steps):
        for v in p.values(): v.requires_grad_(True)
        _, T, W = build(p, ch, cfg, mode)
        rate, cth, cr = metrics(T, W, ch, cfg)
        g = al_terms(rate, cth, cr, cfg)
        obj = (torch.logsumexp(beta * g, -1) / beta).sum()
        gr = torch.autograd.grad(obj, list(p.values()), allow_unused=True)
        gr = {k: (x if x is not None else torch.zeros_like(p[k])) for k, x in zip(p.keys(), gr)}
        for v in p.values(): v.requires_grad_(False)
        opt.step(p, gr); project(p, cfg)
    return p


def mechanisms(MC=80):
    """Sensing only coverage (best worst case root CRBs) for: surface {diagonal circuit, FC circuit, ideal flat}
    x precoder {fixed over subcarriers (fixed incident wavefront), per subcarrier}."""
    out = {}
    confs = [('dris_fixW', 1, 'circuit', True), ('dris_freeW', 1, 'circuit', False),
             ('flat_fixW', 32, 'flat', True), ('flat_freeW', 32, 'flat', False),
             ('fc_fixW', 32, 'circuit', True), ('fc_freeW', 32, 'circuit', False)]
    for tag, Ng, mode, fixW in confs:
        cfg = Cfg(Ng=Ng, **BASE)
        acc = dict(rmse_th=[], rmse_r=[], span=[], feas=[])
        for bi in range(MC // BT):
            ch64 = channels(cfg, bi)
            use_precision(True); ch = cast(ch64)
            if mode == 'circuit':
                p = rainbow_init(cfg, ch, steps=200, seed=bi)
            else:
                p = cast(init_params(cfg, BT, 'flat', bi))
            if fixW:  # one precoder for all subcarriers
                p['Wr'] = p['Wr'][:, :1].clone(); p['Wi'] = p['Wi'][:, :1].clone(); project(p, cfg)
            lrs = dict(LR_FLAT if mode == 'flat' else LR_CIRC)
            p = sens_opt(cfg, ch, mode, p, 300 if mode == 'circuit' else 500, lrs)
            r = ev(cfg, ch64, p, mode)
            acc['rmse_th'] += L(r['rmse_th']); acc['rmse_r'] += L(r['rmse_r']); acc['feas'] += L(feasible(r, cfg).double())
            use_precision(False)
            q = {k: v.double() for k, v in p.items()}
            _, T, W = build(q, ch64, cfg, mode)
            acc['span'] += L(peak_span(cfg, T, W))
        out[tag] = acc
        n = len(acc['rmse_th'])
        lg('mech', tag, 'med rmse_th %.3f med rmse_r %.3f span %.2f feas %.2f' % (
            sorted(acc['rmse_th'])[n // 2], sorted(acc['rmse_r'])[n // 2], sum(acc['span']) / n, sum(acc['feas']) / n))
        save('mechanisms', out)


# ------------------------------------------------------------------------------------------- convergence
def traced_al(cfg, ch, mode, p0, outer, inner, lrs, plain=False, fixed_rho=None, map_xy=False):
    """ALPG stage 2 with traces. plain: projected gradient without Adam scaling (fixed steps lrs);
    fixed_rho: quadratic penalty with fixed weight and no multiplier updates."""
    Bt = ch['G'].shape[0]
    p = {k: v.clone() for k, v in p0.items()}
    opt = Adam(p, dict(lrs))
    lam = torch.zeros(Bt, 2 * cfg.Q); rho = (fixed_rho or 1.0) * torch.ones(Bt, 1)
    tr = dict(rate=[], viol=[], rmse=[], lam=[])
    total = outer * inner; itg = 0
    for o in range(outer):
        for it in range(inner):
            fac = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * itg / total))
            for v in p.values(): v.requires_grad_(True)
            _, T, W = build(p, ch, cfg, mode)
            rate, cth, cr = metrics(T, W, ch, cfg)
            g = al_terms(rate, cth, cr, cfg)
            obj = al_value(rate, g, lam, rho).sum()
            gr = torch.autograd.grad(obj, list(p.values()), allow_unused=True)
            gr = {k: (x if x is not None else torch.zeros_like(p[k])) for k, x in zip(p.keys(), gr)}
            for v in p.values(): v.requires_grad_(False)
            if plain:
                with torch.no_grad():
                    for k in p: p[k].sub_(lrs[k] * fac * gr[k])
            else:
                for k in lrs: opt.lrs[k] = lrs[k] * fac
                opt.step(p, gr)
            project(p, cfg); itg += 1
            tr['rate'].append(rate.detach().double().mean().item())
            tr['viol'].append(g.detach().clamp(min=0).max(-1).values.double().mean().item())
            tr['rmse'].append((cth.detach().max(-1).values.sqrt() * 180 / math.pi).double().median().item())
            tr['lam'].append(lam.sum(-1).double().mean().item())
        if fixed_rho is None:
            with torch.no_grad():
                _, T, W = build(p, ch, cfg, mode)
                rate, cth, cr = metrics(T, W, ch, cfg)
                gc = al_terms(rate, cth, cr, cfg)
                lam = torch.clamp(lam + rho * gc, min=0.0)
                viol = gc.clamp(min=0).max(-1).values
                rho = torch.where(viol.view(-1, 1) > 0.02, rho * 2.0, rho).clamp(max=1e3)
    return p, tr


def stage1_traced(cfg, ch, p0, steps, lrs, xy=False, plain=False):
    """rainbow stage with trace of the objective (mean log round trip gain toward the swept angles).
    xy=True: Adam acts on (x, y) instead of (beta, sigma)."""
    p = {k: v.clone() for k, v in p0.items()}
    if xy:
        q = {'Wr': p['Wr'], 'Wi': p['Wi']}
        for kind in ('s', 'm'):
            q['x' + kind] = (p['s' + kind] + p['b' + kind]) / 2; q['y' + kind] = (p['s' + kind] - p['b' + kind]) / 2
        p = q
    opt = Adam(p, dict(lrs))
    _, r = cfg.freqs()
    th = torch.linspace(cfg.th_lo, cfg.th_hi, cfg.Nc) * math.pi / 180
    an = steer(cfg.N, torch.sin(th), r)[torch.arange(cfg.Nc), torch.arange(cfg.Nc)].to(rb.CDT)
    trace = []

    def to_bs(pp):
        if not xy: return pp
        o = {'Wr': pp['Wr'], 'Wi': pp['Wi']}
        for kind in ('s', 'm'):
            o['b' + kind] = pp['x' + kind] - pp['y' + kind]; o['s' + kind] = pp['x' + kind] + pp['y' + kind]
        return o
    for it in range(steps):
        for v in p.values(): v.requires_grad_(True)
        _, T, W = build(to_bs(p), ch, cfg, 'circuit')
        b = torch.einsum('bnmk,nk->bnm', T.transpose(-1, -2), an)
        Rw = W @ W.conj().transpose(-1, -2)
        ill = torch.einsum('bni,bnij,bnj->bn', b, Rw, b.conj()).real * (b.abs() ** 2).sum(-1)
        f = torch.log(ill + 1e-30).mean(-1)
        gr = torch.autograd.grad(-f.sum(), list(p.values()), allow_unused=True)
        gr = {k: (x if x is not None else torch.zeros_like(p[k])) for k, x in zip(p.keys(), gr)}
        for v in p.values(): v.requires_grad_(False)
        if plain:
            with torch.no_grad():
                for k in p: p[k].sub_(lrs[k] * gr[k])
        else:
            opt.step(p, gr)
        with torch.no_grad():
            if xy:
                for kind in ('s', 'm'):
                    p['x' + kind].clamp_(0, cfg.xbar); p['y' + kind].clamp_(0, cfg.ybar)
                nrm = (p['Wr'] ** 2 + p['Wi'] ** 2).sum((-1, -2), keepdim=True).sqrt(); sc = torch.clamp(1 / nrm, max=1)
                p['Wr'].mul_(sc); p['Wi'].mul_(sc)
            else:
                project(p, cfg)
        trace.append(f.detach().double().mean().item())
    return to_bs(p), trace


def convergence(MC=40):
    use_precision(False)
    cfg = Cfg(Ng=32, **BASE)
    ch64 = gen_channels(cfg, MC, seed=8500)
    use_precision(True); ch = cast(ch64)
    p0 = cast(init_params(cfg, MC, 'circuit', 1))
    out = {'stage1': {}, 'stage2': {}}
    # stage 1: three parametrisations / step rules, 200 steps each, same start
    lr_bs = dict(LR_CIRC)
    lr_xy = {'Wr': 0.01, 'Wi': 0.01, 'xs': 0.01, 'ys': 0.01, 'xm': 0.01, 'ym': 0.01}
    pA, out['stage1']['beta_sigma_blockAdam'] = stage1_traced(cfg, ch, p0, 200, lr_bs)
    _, out['stage1']['x_y_Adam'] = stage1_traced(cfg, ch, p0, 200, lr_xy, xy=True)
    _, out['stage1']['beta_sigma_singleAdam'] = stage1_traced(cfg, ch, p0, 200, {k: 0.01 for k in lr_bs})
    best = None
    for s in (1e-3, 1e-2, 1e-1):   # plain projected gradient: best of three step sizes
        _, tr = stage1_traced(cfg, ch, p0, 200, {k: s for k in lr_bs}, plain=True)
        if best is None or tr[-1] > best[1][-1]: best = (s, tr)
    out['stage1']['beta_sigma_plainPG'] = best[1]; out['stage1']['plainPG_step'] = best[0]
    lg('stage1 done', {k: round(v[-1], 3) for k, v in out['stage1'].items() if isinstance(v, list)})
    # stage 2 from the common stage 1 point
    for name, kw in (('ALPG', {}), ('fixed_penalty_rho10', dict(fixed_rho=10.0)), ('fixed_penalty_rho100', dict(fixed_rho=100.0))):
        p, tr = traced_al(cfg, ch, 'circuit', pA, 8, 50, LR_CIRC, **kw)
        r = ev(cfg, ch64, p, 'circuit')
        tr['final_eff'] = (r['rate'] * feasible(r, cfg).double()).mean().item(); tr['final_feas'] = feasible(r, cfg).double().mean().item()
        out['stage2'][name] = tr
        lg('stage2', name, tr['final_eff'], tr['final_feas'])
    best = None
    for s in (1e-4, 1e-3, 1e-2):
        p, tr = traced_al(cfg, ch, 'circuit', pA, 8, 50, {k: s for k in LR_CIRC}, plain=True)
        r = ev(cfg, ch64, p, 'circuit')
        tr['final_eff'] = (r['rate'] * feasible(r, cfg).double()).mean().item(); tr['final_feas'] = feasible(r, cfg).double().mean().item()
        tr['step'] = s
        if best is None or tr['final_eff'] > best['final_eff']: best = tr
    out['stage2']['plain_projected_gradient'] = best
    lg('stage2 plainPG', best['final_eff'], best['final_feas'], best['step'])
    save('convergence', out)
    # initialisation sensitivity: 8 channels x 10 initial points (resonance centred random starts)
    use_precision(False)
    chs = gen_channels(cfg, 8, seed=8600)
    rep = {k: (v.repeat_interleave(10, 0) if torch.is_tensor(v) and v.dim() >= 3 and v.shape[0] == 8 else v) for k, v in chs.items()}
    effs = []
    for half in range(2):
        sl = slice(40 * half, 40 * (half + 1))
        sub = {k: (v[sl] if torch.is_tensor(v) and v.dim() >= 3 and v.shape[0] == 80 else v) for k, v in rep.items()}
        use_precision(True)
        r = solve(cfg, sub, 'prop', seed=100 + half)
        # each channel appears 10 times with different seeds; the per sample generator differs because samples differ in index
        effs += L(r['rate'] * feasible(r, cfg).double())
    out['init'] = effs
    save('convergence', out)
    lg('init sensitivity done')


# ------------------------------------------------------------------------------------------- learned prior generalisation
def lcpgen(MC=80):
    from du import DUPG, shared_prior
    import du
    out = {'ntrain': {}, 'shift': {}}
    base_cfg = Cfg(Ng=32, **BASE)

    def test(cfg, prior, budget=200, tag=''):
        helper = DUPG(cfg, 1, prior)
        acc = dict(meta=[], cold=[], meta_feas=[], cold_feas=[])
        for bi in range(MC // BT):
            use_precision(False)
            ch64 = gen_channels(cfg, BT, seed=7000 + bi)
            use_precision(True); ch = cast(ch64)
            q = {k: v.unsqueeze(0).expand(BT, *v.shape).clone() for k, v in prior.items()}
            with torch.no_grad():
                q['Wr'], q['Wi'] = helper.init_W(q, ch)
                q = {k: v.detach().clone() for k, v in helper._proj(q).items()}
            q = al_pg(cfg, ch, 'circuit', q, 4, budget // 4)
            rm = ev(cfg, ch64, q, 'circuit')
            acc['meta'] += L(rm['rate'] * feasible(rm, cfg).double()); acc['meta_feas'] += L(feasible(rm, cfg).double())
            if tag != 'skipcold':
                rc = solve(cfg, ch64, 'prop', seed=bi, outer=4, inner=(budget - budget // 3) // 4, init_steps=budget // 3)
                acc['cold'] += L(rc['rate'] * feasible(rc, cfg).double()); acc['cold_feas'] += L(feasible(rc, cfg).double())
        return acc
    # (a) number of training drops and training seeds (test: in distribution, budget 200)
    for ntr in (8, 16, 32, 64):
        out['ntrain'][str(ntr)] = []
        for sd in range(3):
            t0 = time.time()
            du.gen_channels = lambda c, b, seed: gen_channels(c, b, seed=seed + 1000 * sd)  # different training drops per seed
            prior = shared_prior(base_cfg, Bt=ntr, seed=sd)
            du.gen_channels = gen_channels
            acc = test(base_cfg, prior, tag='skipcold' if (ntr, sd) != (32, 0) else '')
            out['ntrain'][str(ntr)].append(dict(eff=sum(acc['meta']) / len(acc['meta']), feas=sum(acc['meta_feas']) / len(acc['meta']),
                                                 cold=(sum(acc['cold']) / len(acc['cold'])) if acc['cold'] else None, t=time.time() - t0))
            lg('lcpgen ntrain', ntr, sd, out['ntrain'][str(ntr)][-1])
            save('lcpgen', out)
    # (b) distribution shifts with the prior trained at the nominal setting (32 drops, seed 0)
    prior = shared_prior(base_cfg, Bt=32, seed=0)
    shifts = {'nominal': {}, 'kappaG_0dB': dict(KG_dB=0.0), 'kappaG_20dB': dict(KG_dB=20.0),
              'users_narrow': dict(user_u_lo=-0.3, user_u_hi=0.3), 'users_one_side': dict(user_u_lo=0.3, user_u_hi=0.9),
              'B_200MHz': dict(B=0.2), 'B_800MHz': dict(B=0.8), 'sector_0_30': dict(th_lo=0.0, th_hi=30.0)}
    for name, kw in shifts.items():
        cfg = Cfg(Ng=32, **{**BASE, **kw})
        acc = test(cfg, prior)
        n = len(acc['meta'])
        out['shift'][name] = dict(meta=sum(acc['meta']) / n, cold=sum(acc['cold']) / n, meta_feas=sum(acc['meta_feas']) / n,
                                  cold_feas=sum(acc['cold_feas']) / n)
        lg('lcpgen shift', name, out['shift'][name])
        save('lcpgen', out)


# ------------------------------------------------------------------------------------------- component ranges
def components(MC=40):
    out = {}
    use_precision(False)
    for C in (0.25, 0.5, 1.0):
        for Lm in (0.025, 0.05, 0.1, 0.2):
            cfg = Cfg(Ng=32, Cmax_pF=C, Lmin_nH=Lm, **BASE)
            ch64 = gen_channels(cfg, MC, seed=8700)
            use_precision(True); ch = cast(ch64)
            p = rainbow_init(cfg, ch, steps=200, seed=0)
            p = sens_opt(cfg, ch, 'circuit', p, 200, LR_CIRC)
            r = ev(cfg, ch64, p, 'circuit')
            use_precision(False)
            _, T, W = build({k: v.double() for k, v in p.items()}, ch64, cfg, 'circuit')
            sp = peak_span(cfg, T, W)
            from experiments import budget
            out['%g_%g' % (C, Lm)] = dict(rmse_th=L(r['rmse_th']), rmse_r=L(r['rmse_r']), span=L(sp), budget=budget(cfg),
                                         feas=L(feasible(r, cfg).double()))
            lg('comp', C, Lm, 'med rmse %.3f span %.2f budget %.2f' % (r['rmse_th'].median(), sp.mean(), budget(cfg)))
            save('components', out)


# ------------------------------------------------------------------------------------------- timing
def timing(MC=None, reps=20):
    use_precision(True)
    cfg = Cfg(Ng=32, **BASE)
    ch = cast(gen_channels(cfg, 1, seed=1))
    p = cast(init_params(cfg, 1, 'circuit', 0))
    T_ = {}

    def tm(f):
        f(); t = time.time()
        for _ in range(reps): f()
        return (time.time() - t) / reps * 1e3
    ZB = circuit_ZB(p, cfg, ch['r'])
    T_['cayley'] = tm(lambda: theta_from_ZB(circuit_ZB(p, cfg, ch['r'])))
    Th = theta_from_ZB(ZB); T = apply_theta(Th, ch['G'], cfg)
    W = 0.1 * (p['Wr'] + 1j * p['Wi'])
    T_['product_ThetaG'] = tm(lambda: apply_theta(Th, ch['G'], cfg))
    T_['rate_and_FIM'] = tm(lambda: metrics(T, W, ch, cfg))

    def full():
        q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
        _, T, W = build(q, ch, cfg, 'circuit'); rate, cth, cr = metrics(T, W, ch, cfg)
        torch.autograd.grad(al_value(rate, al_terms(rate, cth, cr, cfg), torch.zeros(1, 2 * cfg.Q), torch.ones(1, 1)).sum(), list(q.values()), allow_unused=True)
    T_['forward_plus_gradient'] = tm(full)
    save('timing', T_)
    lg(T_)




# ------------------------------------------------------------------------------------------- hardware aware designs
def lossaware(MC=80):
    """Designs optimised on the lossy model (series R in every branch), evaluated on the same lossy model."""
    out = {}
    for R in (0.1, 0.5, 1.0, 2.0):
        for tag, Ng, sch in (('prop32', 32, 'prop'), ('prop8', 8, 'prop'), ('unaware', 32, 'unaware')):
            cfg = Cfg(Ng=Ng, R_ohm=R, **BASE)
            acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[], eff_refl=[])
            for bi in range(MC // BT):
                ch = channels(cfg, bi)
                r = solve(cfg, ch, sch, seed=bi)
                rr = ev(cfg, ch, r['p'], 'circuit')
                s = summ(rr, cfg)
                for k in s: acc[k] += s[k]
                acc['eff_refl'] += L((rr['Th'].abs() ** 2).sum((-1, -2, -3)).mean(1) / cfg.N)
            out.setdefault(tag, {})[str(R)] = acc
            n = len(acc['rate'])
            lg('lossaware', R, tag, 'eff %.3f feas %.3f med %.3f refl %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n,
               sum(acc['feas']) / n, sorted(acc['rmse_th'])[n // 2], sum(acc['eff_refl']) / n))
            save('lossaware', out)


def calibration(MC=None, steps=100, draws=1):
    """Component tolerances t on every C and L. The built surface is measured; the varactor capacitances (x) and
    the precoders are then re-tuned with a short ALPG run while the inductors stay as built."""
    D = load_designs(); out = {}
    for tag, Ng, sch in SCHEMES[:2]:
        cfg = Cfg(Ng=Ng, **BASE)
        out[tag] = {}
        for t in (0.01, 0.05, 0.10):
            acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[])
            for bi, p in enumerate(D[tag]):
                ch64 = channels(cfg, bi)
                tol = tolerance_draw(p, cfg, t, seed=100 * bi)
                xs, ys, xm, ym = xy_of(p)
                # as built element values
                xs_b, xm_b = xs * tol['cs'], xm * tol['cm']; ys_b, ym_b = ys / tol['ls'], ym / tol['lm']
                use_precision(True)
                ch = cast(ch64)
                q = {'xs': xs_b.float(), 'xm': xm_b.float(), 'Wr': p['Wr'].float(), 'Wi': p['Wi'].float()}
                Yf = {'s': ys_b.float(), 'm': ym_b.float()}
                lam = torch.zeros(BT, 2 * cfg.Q); rho = 4.0 * torch.ones(BT, 1)
                opt = Adam(q, {'xs': 0.005, 'xm': 0.005, 'Wr': 0.005, 'Wi': 0.005})

                def to_p(qq):
                    return {'bs': qq['xs'] - Yf['s'], 'ss': qq['xs'] + Yf['s'], 'bm': qq['xm'] - Yf['m'], 'sm': qq['xm'] + Yf['m'],
                            'Wr': qq['Wr'], 'Wi': qq['Wi']}
                for o in range(4):
                    for it in range(steps // 4):
                        for v in q.values(): v.requires_grad_(True)
                        _, T, W = build(to_p(q), ch, cfg, 'circuit')
                        rate, cth, cr = metrics(T, W, ch, cfg)
                        obj = al_value(rate, al_terms(rate, cth, cr, cfg), lam, rho).sum()
                        gr = torch.autograd.grad(obj, list(q.values()), allow_unused=True)
                        gr = {k: (x if x is not None else torch.zeros_like(q[k])) for k, x in zip(q.keys(), gr)}
                        for v in q.values(): v.requires_grad_(False)
                        opt.step(q, gr)
                        with torch.no_grad():
                            q['xs'].clamp_(0, cfg.xbar); q['xm'].clamp_(0, cfg.xbar)
                            nrm = (q['Wr'] ** 2 + q['Wi'] ** 2).sum((-1, -2), keepdim=True).sqrt(); sc = torch.clamp(1 / nrm, max=1)
                            q['Wr'].mul_(sc); q['Wi'].mul_(sc)
                    with torch.no_grad():
                        _, T, W = build(to_p(q), ch, cfg, 'circuit'); rate, cth, cr = metrics(T, W, ch, cfg)
                        gc = al_terms(rate, cth, cr, cfg); lam = torch.clamp(lam + rho * gc, min=0)
                        rho = torch.where(gc.clamp(min=0).max(-1).values.view(-1, 1) > 0.02, rho * 2, rho).clamp(max=1e3)
                s = summ(ev(cfg, ch64, {k: v.double() for k, v in to_p(q).items()}, 'circuit'), cfg)
                for k in acc: acc[k] += s[k]
            out[tag][str(t)] = acc
            n = len(acc['rate'])
            lg('calib', tag, t, 'eff %.3f feas %.3f med %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n,
                                                                sum(acc['feas']) / n, sorted(acc['rmse_th'])[n // 2]))
            save('calibration', out)


def csi_margin(MC=80):
    """Robust design by back-off: optimise for eps_design < 0.5 deg on the estimated channels, check 0.5 deg on true."""
    out = {}
    for tag, Ng, sch in (('prop32', 32, 'prop'), ('flat', 32, 'flat')):
        for ed in ((0.45, 0.40) if tag == 'prop32' else (0.40,)):
            for nmse in (0.05, 0.1, 0.2):
                cfg_d = Cfg(Ng=Ng, **{**BASE, 'eps_th_deg': ed})
                cfg_e = Cfg(Ng=Ng, **BASE)
                acc = dict(rate=[], feas=[], rmse_th=[], rmse_r=[])
                for bi in range(MC // BT):
                    ch = channels(cfg_e, bi)
                    g = torch.Generator().manual_seed(9000 + bi)
                    cg = lambda x: (torch.randn(x.shape, generator=g) + 1j * torch.randn(x.shape, generator=g)) / math.sqrt(2)
                    est = dict(ch); est['G'] = ch['G'] + math.sqrt(nmse) * cg(ch['G']); est['H'] = ch['H'] + math.sqrt(nmse) * cg(ch['H'])
                    r = solve(cfg_d, est, sch, seed=bi)
                    s = summ(ev(cfg_e, ch, r['p'], r['mode']), cfg_e)
                    for k in acc: acc[k] += s[k]
                out.setdefault(tag, {}).setdefault(str(ed), {})[str(nmse)] = acc
                n = len(acc['rate'])
                lg('margin', tag, ed, nmse, 'eff %.3f feas %.3f med %.3f' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n,
                                                                             sum(acc['feas']) / n, sorted(acc['rmse_th'])[n // 2]))
                save('csi_margin', out)


if __name__ == '__main__':
    f = globals()[sys.argv[1]]
    f(int(sys.argv[2])) if len(sys.argv) > 2 else f()
