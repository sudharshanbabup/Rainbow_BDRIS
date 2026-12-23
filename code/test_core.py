"""Unit tests: Theta physics, Jacobian, FIM vs finite differences, speed."""
import math, time, torch
from rainbow import *

cfg = Cfg(Nc=16, Q=5)
ch = gen_channels(cfg, 3, seed=1)
p = init_params(cfg, 3, 'circuit', 0)
Th, T, W = build(p, ch, cfg, 'circuit')
I = torch.eye(cfg.Ng, dtype=CDT)
print('unitary err', (Th.conj().transpose(-1,-2)@Th - I).abs().max().item())
print('symmetric err', (Th - Th.transpose(-1,-2)).abs().max().item())
# Foster: dB/dw PSD
xs,ys,xm,ym = xy_of(p); X = laplacian(xs,xm,cfg.Ng); Y = laplacian(ys,ym,cfg.Ng)
for r in (0.99, 1.0, 1.01):
    print('min eig dZB/dr at r', r, torch.linalg.eigvalsh(X + Y/r**2).min().item())
# Jacobian dTheta = -(j/2)(I+Th) dZB (I+Th)
ZB = circuit_ZB(p, cfg, ch['r'])[0,0,0]
dZ = torch.randn(cfg.Ng,cfg.Ng); dZ = (dZ+dZ.T)*1e-6
T0 = theta_from_ZB(ZB); T1 = theta_from_ZB(ZB+dZ)
pred = -0.5j*(I+T0)@dZ.to(CDT)@(I+T0)
print('Jacobian rel err', ((T1-T0)-pred).abs().max().item()/pred.abs().max().item())

# FIM vs finite differences of the mean echo mu_n(xi) for a single realisation and angle
alpha = math.sqrt(10**((cfg.snr_s_dB-cfg.snr_c_dB)/10))
b_idx, q = 0, 2
Tn = T[b_idx]; Wn = W[b_idx]
df = ch['df']
def mu(th, tau, aR, aI):
    r = ch['r']; u = math.sin(th)
    idx = torch.arange(cfg.N, dtype=torch.float64)
    a = torch.exp(1j*math.pi*r.view(-1,1)*idx*u)  # [Nc,N]
    bb = torch.einsum('nkm,nk->nm', Tn, a)        # b = T^T a
    A = bb.unsqueeze(-1)*bb.unsqueeze(-2)
    ph = torch.exp(-2j*math.pi*df*tau).view(-1,1,1)
    return (aR+1j*aI)*ph*(A@Wn)                    # X = W (S = I, L = M?  use R = W W^H)
xi0 = [ch['th'][q].item(), 3.0, alpha, 0.0]
eps = [1e-7, 1e-5, alpha*1e-6, alpha*1e-6]
D = []
for i in range(4):
    xp = list(xi0); xm = list(xi0); xp[i]+=eps[i]; xm[i]-=eps[i]
    D.append((mu(*xp)-mu(*xm))/(2*eps[i]))
Jfd = torch.zeros(4,4)
for i in range(4):
    for j in range(4):
        Jfd[i,j] = 2*cfg.L*(D[i].conj()*D[j]).sum().real
# (with X = W and S S^H/L = I, tr(X^H P^H P X) = tr(P^H P W W^H))
rate, cth, cr = metrics(T, W, ch, cfg)
Jfd_inv = torch.linalg.inv(Jfd)
print('CRB_th analytic', cth[b_idx,q].item(), ' FD', Jfd_inv[0,0].item())
print('CRB_r  analytic', cr[b_idx,q].item(), ' FD', (Jfd_inv[1,1]*(C_LIGHT/2)**2).item())
# speed at full size
cfg = Cfg()
ch = gen_channels(cfg, 32, seed=2)
p = init_params(cfg, 32, 'circuit', 0)
for v in p.values(): v.requires_grad_(True)
t=time.time()
for _ in range(3):
    Th, T, W = build(p, ch, cfg, 'circuit'); rate, cth, cr = metrics(T, W, ch, cfg)
    g = torch.autograd.grad((-rate + torch.log(cth).sum(-1)).sum(), list(p.values()))
print('time per grad step, Bt=32, full size: %.3f s' % ((time.time()-t)/3))
