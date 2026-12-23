"""Gradient checks: (1) Jacobian of the scattering matrix, lossless and lossy, by central differences; (2) closed form gradient
against reverse mode; (3) directional finite difference check of the full augmented Lagrangian
gradient over step sizes 1e-1 ... 1e-9 (float64). Writes ../results/gradcheck.json."""
import json, math, torch
from rainbow import *
torch.manual_seed(0)
out = {}
cfg = Cfg(Nc=16, Q=5, Ng=8)
ch = gen_channels(cfg, 2, seed=3)
p = init_params(cfg, 2, 'circuit', 0)
I = torch.eye(cfg.Ng, dtype=CDT)
# (1) Jacobian
A = circuit_ZB(p, cfg, ch['r'])[0, 3, 1]
T0 = theta_from_ZB(A)
dA = torch.randn(cfg.Ng, cfg.Ng); dA = dA + dA.T
rows = []
for h in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
    fd = (theta_from_ZB(A + h * dA) - theta_from_ZB(A - h * dA)) / (2 * h)
    pred = -0.5j * (I + T0) @ dA.to(CDT) @ (I + T0)
    wrong = -2j * (I + T0) @ dA.to(CDT) @ (I + T0)
    rows.append(dict(h=h, err=((fd - pred).norm() / fd.norm()).item(), err_minus2j=((fd - wrong).norm() / fd.norm()).item()))
out['jacobian_lossless'] = rows
# lossy: dTheta = -(1/2)(I+Theta) d(Z0 Y) (I+Theta)
ZY = circuit_ZY(p, cfg, ch['r'], R_ohm=1.0)[0, 3, 1]
T1 = theta_from_ZY(ZY)
dY = (torch.randn(cfg.Ng, cfg.Ng) + 1j * torch.randn(cfg.Ng, cfg.Ng)); dY = dY + dY.T
h = 1e-6
fd = (theta_from_ZY(ZY + h * dY) - theta_from_ZY(ZY - h * dY)) / (2 * h)
pred = -0.5 * (I + T1) @ dY @ (I + T1)
out['jacobian_lossy_err'] = ((fd - pred).norm() / fd.norm()).item()
out['lossy_max_sv'] = torch.linalg.matrix_norm(T1, ord=2).item()
out['lossy_sym_err'] = (T1 - T1.T).abs().max().item()
# (2) closed form gradient vs reverse mode, F = rate, wrt beta and sigma of the shunt and series elements
q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
Th = theta_from_ZB(circuit_ZB(q, cfg, ch['r']))
T = apply_theta(Th, ch['G'], cfg)
W = math.sqrt(10 ** (cfg.snr_c_dB / 10)) * (q['Wr'] + 1j * q['Wi'])
rate, cth, cr = metrics(T, W, ch, cfg)
F = rate.sum()
g_auto = torch.autograd.grad(F, [q['bs'], q['ss'], q['bm'], q['sm']], retain_graph=True)
GTh = torch.autograd.grad(F, Th)[0]          # PyTorch returns conj of dF/dTheta (= 2 dF/dTheta* for real F)... check below
z = torch.tensor(1.0 + 2j, requires_grad=True); gz = torch.autograd.grad((z.abs() ** 2), z)[0]
conv = (gz / z.detach()).real.item()          # = 2 if torch returns 2*dF/dz*, since dF/dz* = z
Gamma = GTh / conv                            # Gamma = dF/dTheta*
Mg = ((I + Th) @ Gamma.conj() @ (I + Th)).imag.detach()   # dF/dA
_, r = cfg.freqs()
cp = 0.5 * (r + 1 / r); cm = 0.5 * (r - 1 / r)
# shunt element i: <M, e_i e_i^T> = M_ii ; series (i,j): M_ii + M_jj - M_ij - M_ji
Mii = torch.diagonal(Mg, dim1=-2, dim2=-1)                # [Bt,Nc,G,Ng]
i, j = tri_idx(cfg.Ng)
Mse = Mg[..., i, i] + Mg[..., j, j] - Mg[..., i, j] - Mg[..., j, i]
cf = lambda c, X: (c.view(1, -1, 1, 1) * X).sum(1)
g_cf = [cf(cp, Mii), cf(cm, Mii), cf(cp, Mse), cf(cm, Mse)]
out['closed_form_grad_rel_err'] = [((a - b).norm() / a.norm()).item() for a, b in zip(g_auto, g_cf)]
out['torch_conj_wirtinger_factor'] = conv
# (3) directional FD of the full augmented Lagrangian (rate + CRB constraints) over step sizes
lam = torch.rand(2, 2 * cfg.Q); rho = 3.0 * torch.ones(2, 1)
def L(pp):
    _, T, W = build(pp, ch, cfg, 'circuit'); rate, cth, cr = metrics(T, W, ch, cfg)
    return al_value(rate, al_terms(rate, cth, cr, cfg), lam, rho).sum()
q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
g = torch.autograd.grad(L(q), list(q.values()))
d = {k: torch.randn_like(v) for k, v in p.items()}
dd = sum((gi * d[k]).sum() for gi, k in zip(g, q.keys())).item()
rows = []
for h in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]:
    with torch.no_grad():
        fp = L({k: v + h * d[k] for k, v in p.items()}).item(); fm = L({k: v - h * d[k] for k, v in p.items()}).item()
    rows.append(dict(h=h, rel_err=abs((fp - fm) / (2 * h) - dd) / max(abs(dd), 1e-12)))
out['directional_fd_AL'] = rows
json.dump(out, open('../results/gradcheck.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
