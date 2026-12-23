"""Schemes for the rainbow BD-RIS ISAC problem (proposed and baselines) and float64 evaluation."""
import math
import time
import torch
import rainbow as rb
from rainbow import Cfg, gen_channels, init_params, build, metrics, project, realize, Adam, steer, al_terms, al_value

LR_CIRC = {'Wr': 0.01, 'Wi': 0.01, 'bs': 0.01, 'bm': 0.01, 'ss': 0.02, 'sm': 0.02}
LR_FLAT = {'Wr': 0.02, 'Wi': 0.02, 'Zf': 0.05}
LR_NB = dict(LR_CIRC)


def use_precision(single):
    if single:
        torch.set_default_dtype(torch.float32); rb.CDT = torch.complex64
    else:
        torch.set_default_dtype(torch.float64); rb.CDT = torch.complex128


def cast(d):
    dt = torch.get_default_dtype()
    return {k: (v.to(rb.CDT) if torch.is_tensor(v) and v.is_complex() else (v.to(dt) if torch.is_tensor(v) else v))
            for k, v in d.items()}


def _grad(obj, p):
    g = torch.autograd.grad(obj, list(p.values()), allow_unused=True)
    return {k: (x if x is not None else torch.zeros_like(p[k])) for k, x in zip(p.keys(), g)}


def rainbow_init(cfg, ch, steps=200, seed=1, p0=None):
    """Stage 1 of the proposed method: make subcarrier n illuminate (and collect from) angle u_n, where
    u_n sweeps the sector linearly. Objective: sum_n log(round trip gain toward u_n)."""
    Bt = ch['G'].shape[0]
    p = p0 if p0 is not None else init_params(cfg, Bt, 'circuit', seed)
    p = {k: v.clone() for k, v in p.items()}
    opt = Adam(p, dict(LR_CIRC))
    _, r = cfg.freqs()
    th = torch.linspace(cfg.th_lo, cfg.th_hi, cfg.Nc) * math.pi / 180
    an = steer(cfg.N, torch.sin(th), r)[torch.arange(cfg.Nc), torch.arange(cfg.Nc)].to(rb.CDT)  # [Nc,N]
    for it in range(steps):
        for v in p.values():
            v.requires_grad_(True)
        _, T, W = build(p, ch, cfg, 'circuit')
        b = torch.einsum('bnmk,nk->bnm', T.transpose(-1, -2), an)
        Rw = W @ W.conj().transpose(-1, -2)
        ill = torch.einsum('bni,bnij,bnj->bn', b, Rw, b.conj()).real * (b.abs() ** 2).sum(-1)
        g = _grad(-torch.log(ill + 1e-30).sum(), p)
        for v in p.values():
            v.requires_grad_(False)
        opt.step(p, g)
        project(p, cfg)
    return p


def al_pg(cfg, ch, mode, p0, outer=8, inner=50, sensing=True, lrs=None, freeze_circuit=False, rho0=1.0,
          trace=None):
    """Augmented Lagrangian projected (adaptive) gradient. Returns optimised params."""
    Bt = ch['G'].shape[0]
    p = {k: v.clone() for k, v in p0.items()}
    base = dict(lrs or (LR_FLAT if mode == 'flat' else LR_CIRC))
    if mode == 'circuit_nb':  # slope does not enter the narrowband model
        base.update({'ss': 0.0, 'sm': 0.0})
    if freeze_circuit:
        base = {k: (v if k in ('Wr', 'Wi') else 0.0) for k, v in base.items()}
    opt = Adam(p, dict(base))
    lam = torch.zeros(Bt, 2 * cfg.Q)
    rho = rho0 * torch.ones(Bt, 1)
    total = outer * inner
    it_glob = 0
    for o in range(outer):
        for it in range(inner):
            fac = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * it_glob / total))  # cosine step decay
            for k in base:
                opt.lrs[k] = base[k] * fac
            for v in p.values():
                v.requires_grad_(True)
            _, T, W = build(p, ch, cfg, mode)
            rate, cth, cr = metrics(T, W, ch, cfg)
            if sensing:
                obj = al_value(rate, al_terms(rate, cth, cr, cfg), lam, rho).sum()
            else:
                obj = -rate.sum()
            g = _grad(obj, p)
            for v in p.values():
                v.requires_grad_(False)
            opt.step(p, g)
            project(p, cfg)
            it_glob += 1
            if trace is not None:
                trace.append((rate.detach().double().mean().item(),
                              (cth.detach().max(-1).values.sqrt() * 180 / math.pi).double().median().item()))
        if sensing:
            with torch.no_grad():
                _, T, W = build(p, ch, cfg, mode)
                rate, cth, cr = metrics(T, W, ch, cfg)
                gc = al_terms(rate, cth, cr, cfg)
                lam = torch.clamp(lam + rho * gc, min=0.0)
                viol = gc.clamp(min=0).max(-1).values
                rho = torch.where(viol.view(-1, 1) > 0.02, rho * 2.0, rho).clamp(max=1e3)
    return p


def evaluate(cfg, ch64, p, mode):
    """float64 evaluation of a solution (channels given in float64)."""
    prev = torch.get_default_dtype()
    use_precision(False)
    q = {k: v.double() for k, v in p.items()}
    with torch.no_grad():
        Th, T, W = build(q, ch64, cfg, mode)
        rate, cth, cr = metrics(T, W, ch64, cfg)
    use_precision(prev == torch.float32)
    return dict(rate=rate, rmse_th=cth.max(-1).values.sqrt() * 180 / math.pi, rmse_r=cr.max(-1).values.sqrt(),
                crb_th=cth, crb_r=cr)


def solve(cfg, ch64, scheme, seed=1, outer=8, inner=50, init_steps=200, single=True):
    """scheme in {'prop', 'flat', 'unaware', 'rateonly', 'random'}; diagonal RIS = 'prop' with cfg.Ng = 1."""
    use_precision(single)
    ch = cast(ch64)
    Bt = ch['G'].shape[0]
    t0 = time.time()
    if scheme == 'prop':
        p = rainbow_init(cfg, ch, steps=init_steps, seed=seed)
        p = al_pg(cfg, ch, 'circuit', p, outer, inner)
        mode = 'circuit'
    elif scheme == 'flat':      # ideal frequency-flat BD-RIS (unphysical upper reference for narrowband designs)
        p = cast(init_params(cfg, Bt, 'flat', seed))
        p = al_pg(cfg, ch, 'flat', p, outer, inner + init_steps // outer)
        mode = 'flat'
    elif scheme == 'unaware':   # circuit-level narrowband design (Theta(fc) on all subcarriers), then the
        # least dispersive realisation sigma = |beta| (one L or one C per element), W re-optimised on the true model
        p = cast(init_params(cfg, Bt, 'circuit', seed))
        p = al_pg(cfg, ch, 'circuit_nb', p, outer, inner + init_steps // outer)
        with torch.no_grad():
            p['ss'].copy_(p['bs'].abs()); p['sm'].copy_(p['bm'].abs()); project(p, cfg)
        q = al_pg(cfg, ch, 'circuit', p, 4, inner, freeze_circuit=True)
        # keep, per channel, the better of "as designed" and "precoders re-optimised on the true model"
        res = best_of(cfg, ch64, [(p, 'circuit'), (q, 'circuit')])
        res['time'] = (time.time() - t0) / Bt
        return res
    elif scheme == 'rateonly':
        p = cast(init_params(cfg, Bt, 'circuit', seed))
        p = al_pg(cfg, ch, 'circuit', p, 1, outer * inner + init_steps, sensing=False)
        mode = 'circuit'
    elif scheme == 'random':    # random components, W optimised (AL)
        p = cast(init_params(cfg, Bt, 'random', seed))
        p = al_pg(cfg, ch, 'circuit', p, outer, inner, freeze_circuit=True)
        mode = 'circuit'
    else:
        raise ValueError(scheme)
    res = evaluate(cfg, ch64, p, mode)
    res['time'] = (time.time() - t0) / Bt
    res['p'] = {k: v.detach().double() for k, v in p.items()}
    res['mode'] = mode
    return res


def best_of(cfg, ch64, cands):
    """Per realisation, keep the candidate with the larger effective rate (rate if feasible, else 0);
    ties (both infeasible) are broken by the smaller worst-case angle RMSE."""
    rs = [evaluate(cfg, ch64, p, m) for p, m in cands]
    best = rs[0]
    pbest = {k: v.detach().double().clone() for k, v in cands[0][0].items()}
    for (p, m), r in zip(cands[1:], rs[1:]):
        e_new = r['rate'] * feasible(r, cfg).double(); e_old = best['rate'] * feasible(best, cfg).double()
        take = (e_new > e_old) | ((e_new == e_old) & (r['rmse_th'] < best['rmse_th']))
        best = {k: torch.where(take.view(-1, *([1] * (best[k].dim() - 1))), r[k], best[k]) for k in
                ('rate', 'rmse_th', 'rmse_r', 'crb_th', 'crb_r')}
        for k in pbest:
            v = p[k].detach().double()
            pbest[k] = torch.where(take.view(-1, *([1] * (v.dim() - 1))), v, pbest[k])
    best['p'] = pbest
    best['mode'] = cands[0][1]
    return best


def feasible(res, cfg, tol=1.02):
    return (res['rmse_th'] <= cfg.eps_th_deg * tol) & (res['rmse_r'] <= cfg.eps_r_m * tol)
