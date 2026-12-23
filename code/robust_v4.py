"""Rainbow versus an eight beam sweep at equal transmit energy (multi target detection),
and the main comparison at a 10 GHz carrier with lossy components."""
import sys, json, math, os, torch
sys.argv = sys.argv[:1]
import rainbow as rb
from robust import *


def sweep_vs_rainbow(trials=200, nU=241, nfft=1024, budgets=(8, 16, 32), n_beams=8):
    use_precision(False)
    D = load_designs(); cfg = Cfg(Ng=32, **BASE)
    p = {k: v.double() for k, v in D['prop32'][0].items()}
    ch = channels(cfg, 0)
    with torch.no_grad():
        _, T_rb, W_rb = build(p, ch, cfg, 'circuit')
    a0 = math.sqrt(10 ** ((cfg.snr_s_dB - cfg.snr_c_dB) / 10))
    P = 10 ** (cfg.snr_c_dB / 10)
    dfn, rr = cfg.freqs()
    thg = torch.linspace(math.radians(-16), math.radians(16), nU); ug = torch.sin(thg)
    A = steer(cfg.N, ug, rr)                                     # [Nc,U,N]
    rmax = C_LIGHT / 2 * cfg.Nc / cfg.B
    tau_grid = torch.arange(nfft) * (cfg.Nc / cfg.B) / nfft
    PH = torch.exp(2j * math.pi * dfn.view(-1, 1) * tau_grid.view(1, -1))
    uq = torch.linspace(math.sin(math.radians(-15)), math.sin(math.radians(15)), n_beams)
    half = (uq[1] - uq[0]) / 2
    G = ch['G']                                                  # [Bt,Nc,N,M]

    def sweep_beams(b):
        """Phase only beam q: co-phase the dominant incident wave with a(theta_q); MRT at the BS per subcarrier."""
        Gc = G[b, cfg.Nc // 2]
        w0 = torch.linalg.svd(Gc)[2][0].conj()                   # dominant right singular vector
        c = Gc @ w0
        beams = []
        for q in range(n_beams):
            aq = steer(cfg.N, uq[q:q + 1], torch.ones(1))[0, 0]
            Th = torch.diag(torch.exp(-1j * torch.angle(aq * c)))
            Tq = Th.unsqueeze(0) @ G[b]                          # [Nc,N,M]
            bq = torch.einsum('nkm,nk->nm', Tq, steer(cfg.N, uq[q:q + 1], rr)[:, 0])
            Xq = math.sqrt(P) * bq.conj() / bq.norm(dim=-1, keepdim=True)
            mask = (ug >= uq[q] - half - 1e-9) & (ug < uq[q] + half + 1e-9)
            if q == 0: mask = ug < uq[q] + half
            if q == n_beams - 1: mask = ug >= uq[q] - half
            beams.append((Tq, Xq, mask))
        return beams

    def rainbow_beam(b, g):
        S = (torch.randint(0, 2, (cfg.Nc, cfg.K + 1, 1), generator=g) * 2 - 1 +
             1j * (torch.randint(0, 2, (cfg.Nc, cfg.K + 1, 1), generator=g) * 2 - 1)) / math.sqrt(2)
        X = (W_rb[b] @ S.to(rb.CDT))[..., 0]
        return [(T_rb[b], X, torch.ones(nU, dtype=torch.bool))]

    def profile(Y, Tq, Xq, mask):
        bb = torch.einsum('nkm,nuk->num', Tq, A[:, mask])
        v = bb * (bb * Xq.unsqueeze(1)).sum(-1, keepdim=True)
        z = (v.conj() * Y.unsqueeze(1)).sum(-1)
        en = (v.abs() ** 2).sum((0, 2))
        return (z.T @ PH).abs() ** 2 / en.view(-1, 1), v

    def echo(Tq, Xq, targets, alpha, g):
        Y = (torch.randn(cfg.Nc, cfg.M, generator=g) + 1j * torch.randn(cfg.Nc, cfg.M, generator=g)) / math.sqrt(2)
        for th, r, ph0 in targets:
            at = steer(cfg.N, torch.sin(torch.tensor([th])), rr)[:, 0]
            bt = torch.einsum('nkm,nk->nm', Tq, at)
            sig = bt * (bt * Xq).sum(-1, keepdim=True)
            Y = Y + alpha * ph0 * torch.exp(-2j * math.pi * dfn * (2 * r / C_LIGHT)).view(-1, 1) * sig
        return Y

    def detect(beams, targets, alpha, thr, g):
        found = []
        for Tq, Xq, mask in beams:
            Y = echo(Tq, Xq, targets, alpha, g); Yr = Y.clone(); idx = mask.nonzero()[:, 0]
            for _ in range(len(targets) + 2):
                prof, v = profile(Yr, Tq, Xq, mask)
                if prof.max() < thr: break
                iu, it_ = divmod(int(prof.argmax()), nfft)
                ph = torch.exp(-2j * math.pi * dfn * tau_grid[it_]).view(-1, 1)
                vv = v[:, iu] * ph; ah = (vv.conj() * Yr).sum() / (vv.abs() ** 2).sum(); Yr = Yr - ah * vv
                found.append((thg[idx[iu]].item(), tau_grid[it_].item() * C_LIGHT / 2))
        return found

    def noise_max(beams, g):
        m = 0.0
        for Tq, Xq, mask in beams:
            Y = (torch.randn(cfg.Nc, cfg.M, generator=g) + 1j * torch.randn(cfg.Nc, cfg.M, generator=g)) / math.sqrt(2)
            m = max(m, profile(Y, Tq, Xq, mask)[0].max().item())
        return m

    out = {}
    g = torch.Generator().manual_seed(11)
    SW = [sweep_beams(b) for b in range(BT)]
    thr = {'rainbow': sorted(noise_max(rainbow_beam(it % BT, g), g) for it in range(100))[98],
           'sweep': sorted(noise_max(SW[it % BT], g) for it in range(100))[98]}
    for S in budgets:
        for scheme in ('rainbow', 'sweep'):
            per_beam = S if scheme == 'rainbow' else S / n_beams
            alpha = a0 * math.sqrt(per_beam)
            for Kt in (1, 5):
                det = tot = 0; eth = []; er = []
                for it in range(trials):
                    b = it % BT
                    th_t = (math.radians(-15) + math.radians(30) * torch.rand(Kt, generator=g)).tolist()
                    r_t = (1.0 + (rmax - 2.0) * torch.rand(Kt, generator=g)).tolist()
                    ph = torch.exp(2j * math.pi * torch.rand(Kt, generator=g)).tolist()
                    tg = list(zip(th_t, r_t, ph))
                    beams = rainbow_beam(b, g) if scheme == 'rainbow' else SW[b]
                    found = detect(beams, tg, alpha, thr[scheme], g); used = set()
                    for th, r, _ in tg:
                        best = None
                        for i, (th_h, r_h) in enumerate(found):
                            if i in used: continue
                            dth = abs(math.degrees(th_h - th)); dr = abs(r_h - r)
                            if dth < 1.5 and dr < 0.5 and (best is None or dth < best[1]): best = (i, dth, dr)
                        tot += 1
                        if best: used.add(best[0]); det += 1; eth.append(best[1]); er.append(best[2])
                rm = lambda e: math.sqrt(sum(x * x for x in e) / max(len(e), 1))
                out['%s_S%d_K%d' % (scheme, S, Kt)] = dict(pd=det / tot, rmse_th=rm(eth), rmse_r=rm(er))
                lg('sweep', scheme, S, Kt, out['%s_S%d_K%d' % (scheme, S, Kt)])
                json.dump(out, open(os.path.join(RES, 'v4_sweep.json'), 'w'))




def fr3(MC=80):
    """Main comparison at fc = 10 GHz, B = 400 MHz (4 % fractional bandwidth), lossless and with R per branch."""
    out = {}
    for tag, Ng, sch, Rv in (('prop32', 32, 'prop', 0.0), ('flat', 32, 'flat', 0.0), ('unaware', 32, 'unaware', 0.0),
                             ('prop32_R0.5', 32, 'prop', 0.5), ('unaware_R0.5', 32, 'unaware', 0.5), ('prop32_R1', 32, 'prop', 1.0)):
        cfg = Cfg(Ng=Ng, fc=10.0, R_ohm=Rv, **BASE)
        acc = dict(rate=[], feas=[], rmse_th=[], arc=[], refl=[])
        for bi in range(MC // BT):
            ch = channels(cfg, bi)
            r = solve(cfg, ch, sch, seed=bi)
            rr_ = ev(cfg, ch, r['p'], 'flat' if sch == 'flat' else 'circuit')
            s = summ(rr_, cfg)
            for k in ('rate', 'feas', 'rmse_th'): acc[k] += s[k]
            if sch != 'flat' and 'Th' in rr_:
                Th = rr_['Th']; d = Th[:, 1:] - Th[:, :-1]
                acc['arc'] += L(torch.linalg.matrix_norm(d, ord=2).max(-1).values.sum(-1))
                acc['refl'] += L((Th.abs() ** 2).sum((-1, -2, -3)).mean(1) / cfg.N)
        out[tag] = acc
        n = len(acc['rate'])
        lg('fr3', tag, 'eff %.3f feas %.3f arc %s refl %s' % (sum(a * b for a, b in zip(acc['rate'], acc['feas'])) / n, sum(acc['feas']) / n,
           ('%.2f' % (sum(acc['arc']) / n)) if acc['arc'] else '-', ('%.3f' % (sum(acc['refl']) / n)) if acc['refl'] else '-'))
        json.dump(out, open(os.path.join(RES, 'v4_fr3.json'), 'w'))


if __name__ == '__main__':
    {'sweep': sweep_vs_rainbow, 'fr3': fr3}[os.environ.get('JOB', 'fr3')]()
