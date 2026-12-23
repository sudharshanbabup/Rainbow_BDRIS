"""Deep-unfolded projected gradient (DU-PG) for rainbow BD-RIS ISAC.

Layer j:  v <- Proj( v - diag(mu_j) * grad F_j(v) / rms(grad F_j(v)) ),  F_j = -R + nu_j sum_q softplus(k g_q)/k
Learnable: per layer and per variable block step sizes mu_j (W, beta_shunt, beta_series, sigma_shunt, sigma_series),
           a circuit prior (initial component values shared by all channels; the BS-RIS geometry and the sector are fixed),
           the initial power split between users and the sensing stream.
Training is unsupervised (no labels from AL-PG): loss = -R_J + eta * sum_q relu(g_q,J)^2 over random channels.
The unfolding is first order: inner gradients are treated as constants in back propagation (no Hessians),
so a training step costs about J+1 gradient evaluations.
"""
import json
import math
import os
import sys
import time

import torch
import rainbow as rb
from rainbow import Cfg, gen_channels, build, metrics, project, steer, al_terms, init_params
from solvers import use_precision, cast, rainbow_init, al_pg, evaluate, feasible, solve

KEYS = ('Wr', 'bs', 'bm', 'ss', 'sm')  # step blocks ('Wi' shares the W step)


class DUPG(torch.nn.Module):
    def __init__(self, cfg, J, prior):
        super().__init__()
        self.cfg, self.J = cfg, J
        self.log_mu = torch.nn.Parameter(torch.log(torch.tensor([[0.03, 0.03, 0.03, 0.05, 0.05]] * J)))
        self.prior = torch.nn.ParameterDict({k: torch.nn.Parameter(prior[k].clone()) for k in ('bs', 'bm', 'ss', 'sm')})
        self.split = torch.nn.Parameter(torch.tensor(1.0))  # sigmoid -> user power share
        self.nu = [2.0 ** (4.0 * j / max(J - 1, 1)) for j in range(J)]  # fixed penalty schedule 1 -> 16

    def init_W(self, p, ch):
        """regularised ZF for users, swept-direction beam for the sensing stream (channel dependent)."""
        cfg = self.cfg
        with torch.no_grad():
            _, T, _ = build({**p, 'Wr': torch.zeros(1), 'Wi': torch.zeros(1)}, ch, cfg, 'circuit')
            Heff = ch['H'] @ T  # [Bt,Nc,K,M]
            A = Heff @ Heff.conj().transpose(-1, -2) + 1e-2 * torch.eye(cfg.K, dtype=rb.CDT) * \
                Heff.abs().pow(2).sum((-1, -2), keepdim=True) / cfg.K
            Wu = Heff.conj().transpose(-1, -2) @ torch.linalg.inv(A)  # [Bt,Nc,M,K]
            Wu = Wu / Wu.norm(dim=-2, keepdim=True)
            _, r = cfg.freqs()
            th = torch.linspace(cfg.th_lo, cfg.th_hi, cfg.Nc) * math.pi / 180
            an = steer(cfg.N, torch.sin(th), r)[torch.arange(cfg.Nc), torch.arange(cfg.Nc)].to(rb.CDT)
            bs = torch.einsum('bnmk,nk->bnm', T.transpose(-1, -2), an).conj()
            bs = bs / bs.norm(dim=-1, keepdim=True)
        z = torch.sigmoid(self.split)
        W = torch.cat([torch.sqrt(1 - z) * bs.unsqueeze(-1), torch.sqrt(z / cfg.K) * Wu], dim=-1)
        return W.real, W.imag

    def forward(self, ch, J=None, keep_all=False):
        cfg = self.cfg
        Bt = ch['G'].shape[0]
        p = {k: self.prior[k].unsqueeze(0).expand(Bt, *self.prior[k].shape) for k in ('bs', 'bm', 'ss', 'sm')}
        p['Wr'], p['Wi'] = self.init_W(p, ch)
        p = self._proj(p)
        mids = []
        for j in range(J or self.J):
            q = {k: v.detach().requires_grad_(True) for k, v in p.items()}
            _, T, W = build(q, ch, cfg, 'circuit')
            rate, cth, cr = metrics(T, W, ch, cfg)
            g = al_terms(rate, cth, cr, cfg)
            F = (-rate + self.nu[j] * (torch.nn.functional.softplus(5 * g) / 5).sum(-1)).sum()
            gr = torch.autograd.grad(F, list(q.values()), allow_unused=True)
            gr = {k: (x if x is not None else torch.zeros_like(q[k])) for k, x in zip(q.keys(), gr)}
            mu = torch.exp(self.log_mu[j])
            new = {}
            for k in p:
                blk = 'Wr' if k in ('Wr', 'Wi') else k
                gk = gr[k] if k not in ('Wr', 'Wi') else gr[k]
                # per realisation RMS normalisation of each block (W real/imag share a normaliser)
                if k in ('Wr', 'Wi'):
                    rms = torch.sqrt((gr['Wr'] ** 2 + gr['Wi'] ** 2).flatten(1).mean(1) / 2 + 1e-20)
                else:
                    rms = torch.sqrt((gk ** 2).flatten(1).mean(1) + 1e-20) if gk.numel() > 0 else torch.ones(Bt)
                rms = rms.view(-1, *([1] * (gk.dim() - 1)))
                new[k] = p[k] - mu[KEYS.index(blk)] * gk.detach() / rms.detach()
            p = self._proj(new)
            if keep_all:
                mids.append({k: v.detach() for k, v in p.items()})
        return (p, mids) if keep_all else p

    def _proj(self, p):
        cfg = self.cfg
        out = dict(p)
        for kind in ('s', 'm'):
            x = ((p['s' + kind] + p['b' + kind]) / 2).clamp(0.0, cfg.xbar)
            y = ((p['s' + kind] - p['b' + kind]) / 2).clamp(0.0, cfg.ybar)
            out['b' + kind], out['s' + kind] = x - y, x + y
        nrm = (p['Wr'] ** 2 + p['Wi'] ** 2).sum((-1, -2), keepdim=True).sqrt()
        sc = torch.clamp(1.0 / nrm, max=1.0)
        out['Wr'], out['Wi'] = p['Wr'] * sc, p['Wi'] * sc
        return out


def loss_fn(p, ch, cfg, eta=5.0):
    _, T, W = build(p, ch, cfg, 'circuit')
    rate, cth, cr = metrics(T, W, ch, cfg)
    g = al_terms(rate, cth, cr, cfg)
    return (-rate + eta * (torch.relu(g) ** 2).sum(-1)).mean(), rate, g


def shared_prior(cfg, Bt=16, seed=0):
    """Circuit prior: run both ALPG stages with ONE circuit shared by Bt training channels (per channel W).
    The circuit tensors have batch size 1 and broadcast over the channels; their gradient sums over channels."""
    use_precision(False)
    ch0 = gen_channels(cfg, Bt, seed=90000)
    use_precision(True)
    ch0 = cast(ch0)
    p = init_params(cfg, Bt, 'circuit', seed)
    p = {k: (v[:1].clone() if k in ('bs', 'bm', 'ss', 'sm') else v) for k, v in p.items()}
    p = cast(p)
    p = rainbow_init(cfg, ch0, steps=200, p0=p)
    p = al_pg(cfg, ch0, 'circuit', p, 8, 50)
    return {k: p[k][0].detach() for k in ('bs', 'bm', 'ss', 'sm')}


def train(cfg, J=20, steps=150, Bt=16, seed=0, log=print):
    use_precision(True)
    prior = shared_prior(cfg, Bt, seed)
    net = DUPG(cfg, J, prior)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for it in range(steps):
        use_precision(False)
        ch = gen_channels(cfg, Bt, seed=100000 + it)  # fresh channels every step (no reuse)
        use_precision(True)
        ch = cast(ch)
        p = net(ch)
        L, rate, g = loss_fn(p, ch, cfg)
        opt.zero_grad()
        L.backward()
        opt.step()
        sched.step()
        hist.append((L.item(), rate.mean().item(), (g.max(-1).values <= 0.04).float().mean().item()))
        if it % 10 == 0:
            log('train it %d loss %.3f rate %.3f feas %.2f' % (it, *hist[-1]))
    return net, hist


if __name__ == '__main__':
    RES = os.path.join(os.path.dirname(__file__), '..', 'results')
    MC = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    BT = 40
    cfg = Cfg(Ng=32, snr_c_dB=-20.0, eps_th_deg=0.5, eps_r_m=0.5)
    lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    t0 = time.time()
    net, hist = train(cfg, log=lg)
    t_train = time.time() - t0
    torch.save(net.state_dict(), os.path.join(RES, 'dupg_Ng32.pt'))
    out = dict(train_hist=hist, t_train=t_train, J=net.J, mu=net.log_mu.exp().tolist())
    # test: DU-PG vs AL-PG (full and truncated to the same number of gradient evaluations)
    recs = {k: dict(rate=[], feas=[], rmse_th=[], rmse_r=[], time=[]) for k in
            ('du', 'alpg', 'alpg_trunc', 'du_layers')}
    layer_curve = [[0.0, 0.0] for _ in range(net.J)]
    for bi in range(MC // BT):
        use_precision(False)
        ch64 = gen_channels(cfg, BT, seed=5000 + bi)
        use_precision(True)
        ch = cast(ch64)
        t = time.time()
        with torch.enable_grad():
            p, mids = net(ch, keep_all=True)
        tdu = (time.time() - t) / BT
        r = evaluate(cfg, ch64, {k: v.detach() for k, v in p.items()}, 'circuit')
        for k, v in (('rate', r['rate']), ('rmse_th', r['rmse_th']), ('rmse_r', r['rmse_r']),
                     ('feas', feasible(r, cfg).double())):
            recs['du'][k] += v.tolist()
        recs['du']['time'].append(tdu)
        for j, m in enumerate(mids):  # effective rate after each layer
            rj = evaluate(cfg, ch64, m, 'circuit')
            layer_curve[j][0] += (rj['rate'] * feasible(rj, cfg).double()).sum().item()
            layer_curve[j][1] += feasible(rj, cfg).double().sum().item()
        # full AL-PG
        ra = solve(cfg, ch64, 'prop', seed=bi)
        for k, v in (('rate', ra['rate']), ('rmse_th', ra['rmse_th']), ('rmse_r', ra['rmse_r']),
                     ('feas', feasible(ra, cfg).double())):
            recs['alpg'][k] += v.tolist()
        recs['alpg']['time'].append(ra['time'])
        # AL-PG truncated to J gradient evaluations (5 rainbow-init steps + 3 x 5 AL steps = 20)
        rt = solve(cfg, ch64, 'prop', seed=bi, outer=3, inner=5, init_steps=5)
        for k, v in (('rate', rt['rate']), ('rmse_th', rt['rmse_th']), ('rmse_r', rt['rmse_r']),
                     ('feas', feasible(rt, cfg).double())):
            recs['alpg_trunc'][k] += v.tolist()
        recs['alpg_trunc']['time'].append(rt['time'])
        n = len(recs['du']['rate'])
        lg('test batch', bi, {k: round(sum(a * b for a, b in zip(recs[k]['rate'], recs[k]['feas'])) / n, 3)
                              for k in ('du', 'alpg', 'alpg_trunc')})
    n = len(recs['du']['rate'])
    out['layer_eff_rate'] = [c[0] / n for c in layer_curve]
    out['layer_feas'] = [c[1] / n for c in layer_curve]
    out['test'] = recs
    json.dump(out, open(os.path.join(RES, 'E5_du.json'), 'w'))
    lg('done')
