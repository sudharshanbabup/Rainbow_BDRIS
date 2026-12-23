"""Same objective as rainbow.metrics / rainbow.build, evaluated faster.
 1. T = Theta G = 2 (I + jA)^{-1} G - G needs M right-hand sides instead of N_g.
 2. Every FIM entry is a band-limited function of the angle (phase range of +-50 rad over the sector, so a degree above about 70 suffices), so it is
    computed at NODE Chebyshev angles and interpolated to the Q design angles (error checked in check_fast_v11.py)."""
import math, torch
import rainbow as rb
from rainbow import circuit_ZB, circuit_ZY, steer, C_LIGHT

NODE = 76
_c = {}


def _nodes(cfg, r):
    k = (cfg.Q, cfg.th_lo, cfg.th_hi, cfg.N, cfg.fc, cfg.B, torch.get_default_dtype())
    if k not in _c:
        dt = torch.get_default_dtype(); torch.set_default_dtype(torch.float64)
        lo, hi = math.radians(cfg.th_lo), math.radians(cfg.th_hi); j = torch.arange(NODE).double()
        x = torch.cos(math.pi * (2 * j + 1) / (2 * NODE)); w = (-1.0) ** j * torch.sin(math.pi * (2 * j + 1) / (2 * NODE))
        th = (lo + hi) / 2 + (hi - lo) / 2 * x; tq = torch.linspace(lo, hi, cfg.Q)
        d = tq.view(-1, 1) - th.view(1, -1); hit = d.abs() < 1e-13; d = torch.where(hit, torch.ones_like(d), d)
        P = w / d; P = P / P.sum(1, keepdim=True); P = torch.where(hit.any(1, keepdim=True), hit.double(), P)
        rr = r.double(); a = steer(cfg.N, torch.sin(th), rr)
        ad = a * (1j * math.pi * rr.view(-1, 1, 1) * torch.arange(cfg.N).double() * torch.cos(th).view(1, -1, 1))
        torch.set_default_dtype(dt)
        _c[k] = (P.to(dt), a.to(rb.CDT), ad.to(rb.CDT))
    return _c[k]


def metrics(T, W, ch, cfg):
    if cfg.Q <= NODE: return rb.metrics(T, W, ch, cfg)
    P, a, ad = _nodes(cfg, ch['r'])
    pw = (ch['H'] @ T @ W).abs() ** 2
    sig = torch.diagonal(pw[..., 1:], dim1=-2, dim2=-1)
    rate = torch.log2(1 + sig / (pw.sum(-1) - sig + 1.0)).sum(-1).mean(-1)
    b = a.unsqueeze(0) @ T; bd = ad.unsqueeze(0) @ T                       # [Bt,Nc,node,M]
    y, yd = b @ W, bd @ W                                                 # b^T W : q(u,v) = u^T W (v^T W)^H
    nb = (b.abs() ** 2).sum(-1); nbd = (bd.abs() ** 2).sum(-1); c = (b.conj() * bd).sum(-1)
    qbb = (y.abs() ** 2).sum(-1); qdd = (yd.abs() ** 2).sum(-1); qdb = (yd * y.conj()).sum(-1)
    tA = nb * qbb; tAd = c * qbb + nb * qdb
    tdd = nbd * qbb + 2 * (c.conj() * qdb).real + nb * qdd
    al = math.sqrt(10 ** ((cfg.snr_s_dB - cfg.snr_c_dB) / 10)); k = 2 * cfg.L
    w = 2 * math.pi * ch['df'].view(1, -1, 1); s = lambda z: z.sum(1)
    e = [al * al * s(tdd), -al * al * s(w * tAd.imag), al * s(tAd.real), al * s(tAd.imag),
         al * al * s(w * w * tA), -al * s(w * tA), s(tA)]
    e = [k * (z @ P.T) for z in e]
    o = torch.zeros_like(e[0])
    J = torch.stack([e[0], e[1], e[2], e[3], e[1], e[4], o, e[5], e[2], o, e[6], o, e[3], e[5], o, e[6]], -1)
    J = J.reshape(*e[0].shape, 4, 4) + 1e-12 * torch.eye(4)
    Ji = torch.linalg.inv(J)
    return rate, Ji[..., 0, 0], Ji[..., 1, 1] * (C_LIGHT / 2) ** 2


def build(p, ch, cfg, mode, **kw):
    Bt, Nc, N, M = ch['G'].shape; G = ch['G'].view(Bt, Nc, cfg.G, cfg.Ng, M)
    I = torch.eye(cfg.Ng, dtype=rb.CDT)
    if mode == 'flat': A = (1j * 0.5 * (p['Zf'] + p['Zf'].transpose(-1, -2))).unsqueeze(1)
    else:
        r = torch.ones(1) if mode == 'circuit_nb' else ch['r']
        A = circuit_ZY(p, cfg, r, cfg.R_ohm) if cfg.R_ohm > 0 else 1j * circuit_ZB(p, cfg, r)
    if A.shape[1] == 1:
        g = G.permute(0, 2, 3, 1, 4).reshape(Bt, 1, cfg.G, cfg.Ng, Nc * M)
        X = torch.linalg.solve(I + A, 2 * g).reshape(Bt, cfg.G, cfg.Ng, Nc, M).permute(0, 3, 1, 2, 4)
    else: X = torch.linalg.solve(I + A, 2 * G)
    T = (X - G).reshape(Bt, Nc, N, M)
    W = math.sqrt(10 ** (cfg.snr_c_dB / 10)) * torch.complex(p['Wr'], p['Wi'])
    return None, T, W


# ---------------------------------------------------------------- float32 path in C (kern_v11.c)
import ctypes, os, subprocess
_d = os.path.dirname(os.path.abspath(__file__)); _so = '/tmp/kern_v11b.so'
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(os.path.join(_d, 'kern_v11.c')):
    subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-funroll-loops', '-shared', '-fPIC', '-o', _so + str(os.getpid()), os.path.join(_d, 'kern_v11.c')])
    os.replace(_so + str(os.getpid()), _so)
_L = ctypes.CDLL(_so); _p = lambda t: ctypes.c_void_p(t.data_ptr()) if t is not None else None
_t = {}
build64, metrics64 = build, metrics


class Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, G):          # A [B,nA,G,n,n], G [B,Nc,G,n,8]
        A = A.resolve_conj().contiguous(); G = G.contiguous(); X = torch.empty_like(G); B, nA, g, n, _ = A.shape
        _L.solve(B, nA, G.shape[1], g, n, _p(A), _p(G), _p(X), None, None); ctx.save_for_backward(A, X); return X

    @staticmethod
    def backward(ctx, Xb):
        A, X = ctx.saved_tensors; B, nA, g, n, _ = A.shape; Ab = torch.empty_like(A); Xb = Xb.resolve_conj().contiguous()
        _L.solve(B, nA, X.shape[1], g, n, _p(A), None, _p(X), _p(Xb), _p(Ab)); return Ab, None


class Fim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, T, W, U, Ud, C, w):
        T = T.contiguous(); W = W.contiguous(); B, Nc, N, _ = T.shape; P, r = C.shape; e = torch.empty(B, 7, P, dtype=torch.float32)
        _L.fim(B, Nc, N, W.shape[-1], P, r, _p(T), _p(W), _p(U), _p(Ud), _p(C), _p(w), _p(e), None, None, None)
        ctx.save_for_backward(T, W, U, Ud, C, w); return e

    @staticmethod
    def backward(ctx, eb):
        T, W, U, Ud, C, w = ctx.saved_tensors; B, Nc, N, _ = T.shape; P, r = C.shape; Tb = torch.empty_like(T); Wb = torch.empty_like(W); eb = eb.contiguous()
        _L.fim(B, Nc, N, W.shape[-1], P, r, _p(T), _p(W), _p(U), _p(Ud), _p(C), _p(w), None, _p(eb), _p(Tb), _p(Wb))
        return Tb, Wb, None, None, None, None


def _tab(cfg, r, df):
    k = (cfg.Q, cfg.th_lo, cfg.th_hi, cfg.N, cfg.fc, cfg.B)
    if k not in _t:
        lo, hi = math.radians(cfg.th_lo), math.radians(cfg.th_hi); D = torch.float64
        if cfg.Q > NODE:
            j = torch.arange(NODE, dtype=D); x = torch.cos(math.pi * (2 * j + 1) / (2 * NODE)); wt = (-1.0) ** j * torch.sin(math.pi * (2 * j + 1) / (2 * NODE))
            th = (lo + hi) / 2 + (hi - lo) / 2 * x; tq = torch.linspace(lo, hi, cfg.Q, dtype=D); d = tq.view(-1, 1) - th.view(1, -1)
            hit = d.abs() < 1e-13; d = torch.where(hit, torch.ones_like(d), d); P = wt / d; P = P / P.sum(1, keepdim=True)
            P = torch.where(hit.any(1, keepdim=True), hit.to(D), P)
        else: raise ValueError('use the float64 path')
        # common phase exp(-j pi (N-1)/2 u) removed: it only rotates alpha, so both CRBs are unchanged
        g = (1 + (torch.arange(cfg.Nc, dtype=D) - (cfg.Nc - 1) / 2) * cfg.B / cfg.Nc / cfg.fc).view(-1, 1, 1) * torch.arange(cfg.N, dtype=D) - (cfg.N - 1) / 2
        a = torch.exp(1j * math.pi * g * torch.sin(th).view(1, -1, 1)); ad = a * 1j * math.pi * g * torch.cos(th).view(1, -1, 1)
        Z = torch.cat([z[n] for n in range(cfg.Nc) for z in (a.real, a.imag, ad.real / 50, ad.imag / 50)], 1)
        ev, C = torch.linalg.eigh(Z @ Z.T); rk = int((ev > ev[-1] * 1e-13).sum()); rk = min(len(ev), (rk + 3) // 4 * 4); C = C[:, -rk:]
        U = torch.einsum('qr,nqk->nrk', C.to(torch.complex128), a); Ud = torch.einsum('qr,nqk->nrk', C.to(torch.complex128), ad)
        assert C.shape[0] % 4 == 0 and (torch.einsum('qr,nrk->nqk', C.to(torch.complex128), Ud) - ad).abs().max() < 2e-4 and C.shape[1] <= 48
        c64 = torch.complex64; f = torch.float32
        _t[k] = (P.to(f), C.contiguous().to(f), U.contiguous().to(c64), Ud.contiguous().to(c64), (2 * math.pi * df).to(f).contiguous())
    return _t[k]


def build(p, ch, cfg, mode, **kw):
    if rb.CDT != torch.complex64 or cfg.M != 8: return build64(p, ch, cfg, mode, **kw)
    Bt, Nc, N, M = ch['G'].shape; G = ch['G'].view(Bt, Nc, cfg.G, cfg.Ng, M)
    if mode == 'flat': A = torch.complex(torch.zeros_like(p['Zf']), 0.5 * (p['Zf'] + p['Zf'].transpose(-1, -2))).unsqueeze(1)
    else:
        r = torch.ones(1) if mode == 'circuit_nb' else ch['r']
        if cfg.R_ohm > 0: A = circuit_ZY(p, cfg, r, cfg.R_ohm)
        else: Z = circuit_ZB(p, cfg, r); A = torch.complex(torch.zeros_like(Z), Z)
    T = (Solve.apply(A, G) - G).reshape(Bt, Nc, N, M)
    W = math.sqrt(10 ** (cfg.snr_c_dB / 10)) * torch.complex(p['Wr'], p['Wi'])
    return None, T, (W.expand(-1, Nc, -1, -1) if W.shape[1] == 1 else W)


def metrics(T, W, ch, cfg):
    if rb.CDT != torch.complex64 or cfg.M != 8 or cfg.Q <= NODE: return metrics64(T, W, ch, cfg)
    P, C, U, Ud, w = _tab(cfg, ch['r'], ch['df'])
    pw = (ch['H'] @ T @ W).abs() ** 2
    sig = torch.diagonal(pw[..., 1:], dim1=-2, dim2=-1)
    rate = torch.log2(1 + sig / (pw.sum(-1) - sig + 1.0)).sum(-1).mean(-1)
    al = math.sqrt(10 ** ((cfg.snr_s_dB - cfg.snr_c_dB) / 10)); k = 2.0 * cfg.L
    E = Fim.apply(T, W, U, Ud, C, w) @ P.T * (k * torch.tensor([al * al, al * al, al, al, al * al, al, 1.0]).view(1, 7, 1))
    e = E.unbind(1); o = torch.zeros_like(e[0])
    J = torch.stack([e[0], e[1], e[2], e[3], e[1], e[4], o, e[5], e[2], o, e[6], o, e[3], e[5], o, e[6]], -1)
    Ji = torch.linalg.inv(J.reshape(*e[0].shape, 4, 4) + 1e-12 * torch.eye(4))
    return rate, Ji[..., 0, 0], Ji[..., 1, 1] * (C_LIGHT / 2) ** 2
