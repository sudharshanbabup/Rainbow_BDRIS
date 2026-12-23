"""
Rainbow BD-RIS: wideband circuit-level ISAC.

Core model: circuit (LC) parametrised BD-RIS, OFDM channels, sum rate, wideband CRB of (angle, range),
augmented Lagrangian projected gradient (AL-PG) and the baselines.  All quantities are batched over
Monte Carlo realisations (first dimension Bt) so that one call optimises Bt independent problems.

Units: frequencies relative to fc (r_n = f_n/fc), delays in ns, frequency offsets in GHz.
"""
import math
import time
from dataclasses import dataclass, field, replace

import torch

torch.set_default_dtype(torch.float64)
CDT = torch.complex128
C_LIGHT = 0.299792458  # m/ns


# ----------------------------------------------------------------------------- configuration
@dataclass
class Cfg:
    M: int = 8            # BS antennas
    N: int = 32           # BD-RIS ports
    Ng: int = 8           # group size (1 = diagonal RIS, N = fully connected)
    K: int = 3            # users
    Nc: int = 64          # subcarriers
    fc: float = 28.0      # GHz
    B: float = 0.4        # GHz
    # component ranges (normalised): x = Z0 w0 C, y = Z0 / (w0 L)
    Cmax_pF: float = 1.0
    Lmin_nH: float = 0.05
    Z0: float = 50.0
    # sensing sector (degrees) and grid
    th_lo: float = -15.0
    th_hi: float = 15.0
    Q: int = 13
    # channels
    LG: int = 4           # NLoS paths BS-RIS
    Lh: int = 4           # NLoS paths RIS-user
    KG_dB: float = 10.0
    Kh_dB: float = 5.0
    tau_max: float = 30.0  # ns, excess delay spread
    u_bs_los: float = 0.3  # sin of LoS AoD at BS
    u_ris_in: float = -0.5  # sin of LoS AoA at RIS
    user_u_lo: float = -0.9
    user_u_hi: float = 0.9
    # SNRs
    snr_c_dB: float = -25.0   # P beta_c / sigma_c^2 (unit-normalised channels)
    snr_s_dB: float = -62.0   # P |alpha|^2 / sigma_s^2
    L: int = 1                # snapshots (OFDM symbols) per CRB
    # constraints
    eps_th_deg: float = 0.5   # RMSE target, angle (degrees)
    eps_r_m: float = 0.5      # RMSE target, range (m)
    R_ohm: float = 0.0        # series resistance of every L and C branch (lossy design model when > 0)

    @property
    def xbar(self):
        return self.Z0 * 2 * math.pi * self.fc * 1e9 * self.Cmax_pF * 1e-12

    @property
    def ybar(self):
        return self.Z0 / (2 * math.pi * self.fc * 1e9 * self.Lmin_nH * 1e-9)

    @property
    def G(self):
        return self.N // self.Ng

    @property
    def E(self):
        return self.Ng * (self.Ng - 1) // 2

    def freqs(self):
        df = (torch.arange(self.Nc) - (self.Nc - 1) / 2) * self.B / self.Nc  # GHz
        return df, 1.0 + df / self.fc  # offsets (GHz), ratios r_n


# ----------------------------------------------------------------------------- arrays and channels
def steer(n_el, u, r):
    """a(u, f) with half-wavelength spacing at fc. u: [...], r: [Nc] -> [Nc, ..., n_el]"""
    idx = torch.arange(n_el, dtype=torch.get_default_dtype())
    ph = math.pi * r.view(-1, *([1] * u.dim()), 1) * u.unsqueeze(-1).unsqueeze(0) * idx
    return torch.exp(1j * ph)


def gen_channels(cfg, Bt, seed):
    """Rician wideband channels with beam squint. Returns dict with
    G: [Bt,Nc,N,M], H: [Bt,Nc,K,N] (rows are h_k^T), plus target steering a, adot: [Nc,Q,N]."""
    g = torch.Generator().manual_seed(seed)
    df, r = cfg.freqs()
    N, M, K = cfg.N, cfg.M, cfg.K

    def cgauss(*shape):
        return (torch.randn(*shape, generator=g) + 1j * torch.randn(*shape, generator=g)) / math.sqrt(2)

    def mpc(Bt_, n_paths, u_rx_los, u_tx_los, Kf_dB, rx_n, tx_n):
        """sum of paths: sqrt(Kf/(1+Kf)) LoS + sqrt(1/(1+Kf)) NLoS; shapes [Bt,Nc,rx,tx]"""
        Kf = 10 ** (Kf_dB / 10)
        out = torch.zeros(Bt_, cfg.Nc, rx_n, tx_n, dtype=CDT)
        # LoS (zero excess delay)
        ar = steer(rx_n, u_rx_los, r)  # [Nc,Bt,rx]
        at = steer(tx_n, u_tx_los, r)  # [Nc,Bt,tx]
        los = ar.unsqueeze(-1) * at.conj().unsqueeze(-2)  # [Nc,Bt,rx,tx]
        out += math.sqrt(Kf / (1 + Kf)) * los.permute(1, 0, 2, 3)
        for _ in range(n_paths):
            ur = 2 * torch.rand(Bt_, generator=g) - 1
            ut = 2 * torch.rand(Bt_, generator=g) - 1
            tau = cfg.tau_max * torch.rand(Bt_, generator=g)
            c = cgauss(Bt_)
            ph = torch.exp(-2j * math.pi * df.view(1, -1) * tau.view(-1, 1))  # [Bt,Nc]
            p = steer(rx_n, ur, r).unsqueeze(-1) * steer(tx_n, ut, r).conj().unsqueeze(-2)
            out += math.sqrt(1 / ((1 + Kf) * n_paths)) * (c.view(-1, 1, 1, 1) * ph.unsqueeze(-1).unsqueeze(-1)
                                                       * p.permute(1, 0, 2, 3))
        return out

    uG_r = torch.full((Bt,), cfg.u_ris_in)
    uG_t = torch.full((Bt,), cfg.u_bs_los)
    G = mpc(Bt, cfg.LG, uG_r, uG_t, cfg.KG_dB, N, M)
    # users: RIS -> user, h_k (N) : treat as [Bt,Nc,1,N] channel with tx = RIS
    uk = cfg.user_u_lo + (cfg.user_u_hi - cfg.user_u_lo) * torch.rand(Bt, K, generator=g)
    Hs = []
    for k in range(K):
        # by reciprocity h_k equals the uplink channel user -> RIS (rx = RIS ports, tx = single antenna)
        hk = mpc(Bt, cfg.Lh, uk[:, k], torch.zeros(Bt), cfg.Kh_dB, N, 1)  # [Bt,Nc,N,1]
        Hs.append(hk.transpose(-1, -2))  # row h_k^T
    H = torch.cat(Hs, dim=2)  # [Bt,Nc,K,N]
    th = torch.linspace(cfg.th_lo, cfg.th_hi, cfg.Q) * math.pi / 180
    u = torch.sin(th)
    a = steer(N, u, r)  # [Nc,Q,N]
    idx = torch.arange(N, dtype=torch.get_default_dtype())
    adot = a * (1j * math.pi * r.view(-1, 1, 1) * idx * torch.cos(th).view(1, -1, 1))  # d a / d theta
    return dict(G=G, H=H, a=a, adot=adot, uk=uk, df=df, r=r, th=th)


# ----------------------------------------------------------------------------- circuit model
def tri_idx(Ng):
    return torch.triu_indices(Ng, Ng, offset=1)


def laplacian(xs, xm, Ng):
    """xs: [...,Ng] self weights, xm: [...,E] mutual weights -> symmetric [...,Ng,Ng]
    X = diag(xs) + sum_e xm_e (e_i - e_j)(e_i - e_j)^T"""
    shp = xs.shape[:-1]
    X = torch.zeros(*shp, Ng, Ng, dtype=xs.dtype)
    if Ng > 1:
        i, j = tri_idx(Ng)
        X[..., i, j] = -xm
        X[..., j, i] = -xm
        X = X - torch.diag_embed(X.sum(-1))  # row sums of off-diagonals are -deg -> add deg on diagonal
    return X + torch.diag_embed(xs)


def theta_from_ZB(ZB):
    """Theta = (I + j ZB)^-1 (I - j ZB), batched over leading dims."""
    I = torch.eye(ZB.shape[-1], dtype=CDT)
    A = I + 1j * ZB.to(CDT)
    Bm = I - 1j * ZB.to(CDT)
    return torch.linalg.solve(A, Bm)


def xy_of(p):
    """element values from (centre susceptance beta = x - y, slope sigma = x + y), all in Z0-normalised units"""
    return ((p['ss'] + p['bs']) / 2, (p['ss'] - p['bs']) / 2, (p['sm'] + p['bm']) / 2, (p['sm'] - p['bm']) / 2)


def circuit_ZB(p, cfg, r):
    """p: dict with bs,ss [Bt,G,Ng] (shunt) and bm,sm [Bt,G,E] (series), Z0-normalised.
    Z0 b_e(r) = x_e r - y_e / r. Returns Z0 B(w_n): [Bt,Nc,G,Ng,Ng]"""
    xs, ys, xm, ym = xy_of(p)
    X = laplacian(xs, xm, cfg.Ng)
    Y = laplacian(ys, ym, cfg.Ng)
    rr = r.view(1, -1, 1, 1, 1)
    return rr * X.unsqueeze(1) - Y.unsqueeze(1) / rr


def circuit_ZY(p, cfg, r, R_ohm=0.0, tol=None):
    """Complex normalised admittance Z0*Y(w_n) with a series resistance R_ohm in each L and each C branch
    of every element (lossy, passive, reciprocal). R_ohm = 0 gives j*Z0*B of circuit_ZB.
    tol: optional dict of multiplicative perturbations {'c': [...], 'l': [...]} on C and L (same shapes as x, y)."""
    xs, ys, xm, ym = xy_of(p)
    if tol is not None:
        xs, xm = xs * tol['cs'], xm * tol['cm']
        ys, ym = ys / tol['ls'], ym / tol['lm']
    rho = R_ohm / cfg.Z0
    rr = r.view(1, -1, 1, 1)

    def y_el(x, y):  # Z0 * (j w C / (1 + j w C R) + 1 / (R + j w L)), normalised
        x = x.unsqueeze(1); y = y.unsqueeze(1)
        yc = 1j * x * rr / (1 + 1j * rho * x * rr)
        yl = y / (rho * y + 1j * rr)
        return yc + yl  # [Bt,Nc,G,n]

    ysh = y_el(xs, ys)
    yse = y_el(xm, ym) if cfg.Ng > 1 else None
    Ng = cfg.Ng
    shp = ysh.shape[:-1]
    Y = torch.zeros(*shp, Ng, Ng, dtype=CDT)
    if Ng > 1:
        i, j = tri_idx(Ng)
        Y[..., i, j] = -yse
        Y[..., j, i] = -yse
        Y = Y - torch.diag_embed(Y.sum(-1))
    return Y + torch.diag_embed(ysh)


def theta_from_ZY(ZY):
    """Theta = (I + Z0 Y)^-1 (I - Z0 Y) (general passive reciprocal network)."""
    I = torch.eye(ZY.shape[-1], dtype=CDT)
    return torch.linalg.solve(I + ZY, I - ZY)


def tolerance_draw(p, cfg, t, seed):
    """i.i.d. uniform relative errors in [-t, t] on every capacitance and inductance."""
    g = torch.Generator().manual_seed(seed)
    u = lambda ref: 1 + t * (2 * torch.rand(ref.shape, generator=g, dtype=ref.dtype) - 1)
    return dict(cs=u(p['bs']), ls=u(p['bs']), cm=u(p['bm']), lm=u(p['bm']))


def apply_theta(Th, Mtx, cfg):
    """Th: [Bt,Nc,G,Ng,Ng] (or [Bt,1,...]) block diag; Mtx: [Bt,Nc,N,M] -> Theta @ Mtx"""
    Bt, Nc, N, Mm = Mtx.shape
    Mg = Mtx.view(Bt, Nc, cfg.G, cfg.Ng, Mm)
    return (Th @ Mg).reshape(Bt, Nc, N, Mm)


# ----------------------------------------------------------------------------- performance metrics
def metrics(T, W, ch, cfg, wn=None, ici=0.0, alpha_blocks=None):
    """T = Theta G [Bt,Nc,N,M]; W [Bt,Nc,M,K+1] (column 0 = sensing stream).
    Returns rate per realisation [Bt] (bit/s/Hz, averaged over subcarriers), CRB_theta, CRB_r [Bt,Q]."""
    P = 10 ** (cfg.snr_c_dB / 10)  # we normalise sigma_c^2 = 1 and ||W_n||^2 <= P
    Heff = ch['H'] @ T  # [Bt,Nc,K,M]
    S = Heff @ W  # [Bt,Nc,K,K+1]
    pw = S.abs() ** 2
    K = cfg.K
    sig = torch.diagonal(pw[..., 1:], dim1=-2, dim2=-1)  # [Bt,Nc,K]
    intf = pw.sum(-1) - sig
    # ici: fraction of the received power leaking to other subcarriers (user Doppler); 0 in the static model
    rate = torch.log2(1 + sig * (1 - ici) / (intf + ici * pw.sum(-1) + 1.0)).sum(-1).mean(-1)  # [Bt]

    # sensing: b_q = T^T a_q, bdot = T^T adot
    Tt = T.transpose(-1, -2)  # [Bt,Nc,M,N]
    b = torch.einsum('bnmk,nqk->bnqm', Tt, ch['a'])
    bd = torch.einsum('bnmk,nqk->bnqm', Tt, ch['adot'])
    R = W @ W.conj().transpose(-1, -2)  # [Bt,Nc,M,M]
    # traces: t_AA = tr(A^H A R) = (b^H b)(b^T R b*)  etc.  With A = b b^T, Adot = bd b^T + b bd^T.
    # write A x = b (b^T x); use  tr(P1^H P2 R) = sum over rank-one terms.
    # define v^T R w* quantities: q(u,v) = u^T R v^*  (scalar)
    Rb = torch.einsum('bnij,bnqj->bnqi', R, b.conj())   # R b*
    Rbd = torch.einsum('bnij,bnqj->bnqi', R, bd.conj())  # R bd*
    q_bb = (b * Rb).sum(-1)      # b^T R b*   (real >= 0)
    q_bdbd = (bd * Rbd).sum(-1)  # bd^T R bd*
    q_bbd = (b * Rbd).sum(-1)    # b^T R bd*
    q_bdb = (bd * Rb).sum(-1)    # bd^T R b* = conj(q_bbd)? (R Hermitian) -> conj(b^T R bd*) yes
    n_b = (b.conj() * b).sum(-1)    # b^H b
    n_bd = (bd.conj() * bd).sum(-1)
    c_bbd = (b.conj() * bd).sum(-1)  # b^H bd
    # tr(A^H A R) with A = b b^T:  A^H A = b* b^H b b^T  -> tr = (b^H b) (b^T R b*)
    t_AA = n_b * q_bb
    # tr(A^H Adot R), Adot = bd b^T + b bd^T: A^H Adot = b* b^H (bd b^T + b bd^T)
    #  tr(b* (b^H bd) b^T R) + tr(b* (b^H b) bd^T R) = (b^H bd)(b^T R b*) + (b^H b)(bd^T R b*)
    t_AAd = c_bbd * q_bb + n_b * q_bdb
    # tr(Adot^H Adot R): Adot^H = b* bd^H + bd* b^H
    #  (b* bd^H + bd* b^H)(bd b^T + b bd^T)
    #  = b*(bd^H bd) b^T + b* (bd^H b) bd^T + bd* (b^H bd) b^T + bd* (b^H b) bd^T
    t_AdAd = n_bd * q_bb + c_bbd.conj() * q_bdb + c_bbd * q_bbd + n_b * q_bdbd
    if wn is not None:  # frequency dependent reflectivity alpha_n = alpha_0 h_n: every term scales by |h_n|^2
        wq = wn.view(wn.shape[0], -1, 1)
        t_AA, t_AAd, t_AdAd = t_AA * wq, t_AAd * wq, t_AdAd * wq
    # sigma_s^2 = 1; snr_s = P |alpha|^2 / sigma_s^2 and W already carries sqrt(P); alpha real (CRB is phase invariant)
    alpha = math.sqrt(10 ** ((cfg.snr_s_dB - cfg.snr_c_dB) / 10))
    cst = 2 * cfg.L
    w = 2 * math.pi * ch['df'].view(1, -1, 1)  # rad/ns
    # FIM entries (sum over subcarriers), xi = [theta, tau, aR, aI]
    J = torch.zeros(T.shape[0], cfg.Q, 4, 4)
    s = lambda z: z.sum(1)
    J[..., 0, 0] = cst * alpha ** 2 * s(t_AdAd.real)
    # theta-tau: Re{ conj(alpha) (-j w alpha) tr(Ad^H A R) } with tr(Ad^H A R) = conj(t_AAd)
    J[..., 0, 1] = cst * alpha ** 2 * s((-1j * w * t_AAd.conj()).real)
    J[..., 0, 2] = cst * alpha * s(t_AAd.conj().real)
    J[..., 0, 3] = cst * alpha * s((1j * t_AAd.conj()).real)
    J[..., 1, 1] = cst * alpha ** 2 * s((w ** 2) * t_AA.real)
    J[..., 1, 2] = cst * alpha * s((1j * w * t_AA).real)       # conj(-j w alpha) * 1 = j w alpha
    J[..., 1, 3] = cst * alpha * s((1j * w * 1j * t_AA).real)
    J[..., 2, 2] = cst * s(t_AA.real)
    J[..., 3, 3] = cst * s(t_AA.real)
    J = J + J.transpose(-1, -2) - torch.diag_embed(torch.diagonal(J, dim1=-2, dim2=-1))
    J = J + 1e-12 * torch.eye(4)
    if alpha_blocks:  # unknown complex gain on each block of Nc/alpha_blocks subcarriers: Schur complement per block
        nb = alpha_blocks; m = T.shape[1] // nb
        def blk(z): return z.reshape(z.shape[0], nb, m, *z.shape[2:]).sum(2)  # [Bt,nb,Q]
        wb = w.view(1, nb, m, 1)
        tAdAd = (t_AdAd.real).reshape(T.shape[0], nb, m, -1).sum(2)
        tAA = (t_AA.real).reshape(T.shape[0], nb, m, -1).sum(2)
        tAA_w = (w * t_AA).reshape(T.shape[0], nb, m, -1)
        Jb = torch.zeros(T.shape[0], nb, cfg.Q, 4, 4)
        tA = t_AAd.reshape(T.shape[0], nb, m, -1)
        Jb[..., 0, 0] = cst * alpha ** 2 * tAdAd
        Jb[..., 0, 1] = cst * alpha ** 2 * ((-1j * wb * tA.conj()).real).sum(2)
        Jb[..., 0, 2] = cst * alpha * (tA.conj().real).sum(2)
        Jb[..., 0, 3] = cst * alpha * ((1j * tA.conj()).real).sum(2)
        tAAc = t_AA.reshape(T.shape[0], nb, m, -1)
        Jb[..., 1, 1] = cst * alpha ** 2 * ((wb ** 2) * tAAc.real).sum(2)
        Jb[..., 1, 2] = cst * alpha * ((1j * wb * tAAc).real).sum(2)
        Jb[..., 1, 3] = cst * alpha * ((1j * wb * 1j * tAAc).real).sum(2)
        Jb[..., 2, 2] = cst * tAA
        Jb[..., 3, 3] = cst * tAA
        Jb = Jb + Jb.transpose(-1, -2) - torch.diag_embed(torch.diagonal(Jb, dim1=-2, dim2=-1)) + 1e-12 * torch.eye(4)
        Jee = Jb[..., :2, :2] - Jb[..., :2, 2:] @ torch.linalg.inv(Jb[..., 2:, 2:]) @ Jb[..., 2:, :2]
        Je = Jee.sum(1)  # [Bt,Q,2,2]
        Jei = torch.linalg.inv(Je + 1e-12 * torch.eye(2))
        return rate, Jei[..., 0, 0], Jei[..., 1, 1] * (C_LIGHT / 2) ** 2
    Ji = torch.linalg.inv(J)
    crb_th = Ji[..., 0, 0]
    crb_r = Ji[..., 1, 1] * (C_LIGHT / 2) ** 2  # m^2 (round trip)
    return rate, crb_th, crb_r


# ----------------------------------------------------------------------------- parameter handling
def init_params(cfg, Bt, mode, seed, ch=None):
    g = torch.Generator().manual_seed(seed + 7)
    p = {}
    if mode == 'random':  # uniformly random component values
        for kind, n in (('s', cfg.Ng), ('m', cfg.E)):
            x = cfg.xbar * torch.rand(Bt, cfg.G, n, generator=g)
            y = cfg.ybar * torch.rand(Bt, cfg.G, n, generator=g)
            p['b' + kind], p['s' + kind] = x - y, x + y
    elif mode == 'circuit':  # resonance centred: every element near resonance at fc with random detuning
        for kind, n in (('s', cfg.Ng), ('m', cfg.E)):
            sig = (0.3 + 0.6 * torch.rand(Bt, cfg.G, n, generator=g)) * min(cfg.xbar, cfg.ybar)  # x + y
            beta = (1.0 if kind == 's' else 0.5) * torch.randn(Bt, cfg.G, n, generator=g)        # x - y
            p['b' + kind] = beta
            p['s' + kind] = sig
    elif mode == 'flat':  # frequency independent symmetric Z0 B per group (ideal, unphysical)
        Z = torch.randn(Bt, cfg.G, cfg.Ng, cfg.Ng, generator=g)
        p['Zf'] = 0.5 * (Z + Z.transpose(-1, -2))
    Wr = torch.randn(Bt, cfg.Nc, cfg.M, cfg.K + 1, generator=g)
    Wi = torch.randn(Bt, cfg.Nc, cfg.M, cfg.K + 1, generator=g)
    p['Wr'], p['Wi'] = Wr, Wi
    project(p, cfg)
    return p


def realize(Zf, cfg, slack=1.0):
    """Map a frequency-flat symmetric Z0 B (per group) to element values that reproduce it exactly at fc.
    Element susceptances: mutual b_ij = -Z_ij, shunt b_ii = sum_j Z_ij. Each element gets x - y = b and
    x + y = |b| + slack * (remaining headroom) (slack = 0: single L or C, the least dispersive realisation)."""
    Ng = cfg.Ng
    Zf = 0.5 * (Zf + Zf.transpose(-1, -2))
    bs = Zf.sum(-1)
    p = {}
    if Ng > 1:
        i, j = tri_idx(Ng)
        bm = -Zf[..., i, j]
    else:
        bm = Zf.new_zeros(*Zf.shape[:-2], 0)
    for kind, b in (('s', bs), ('m', bm)):
        head = torch.clamp(torch.minimum(2 * cfg.xbar - b.abs(), 2 * cfg.ybar - b.abs()), min=0)
        sig = b.abs() + slack * head
        x = ((sig + b) / 2).clamp(0, cfg.xbar)
        y = ((sig - b) / 2).clamp(0, cfg.ybar)
        p['b' + kind], p['s' + kind] = x - y, x + y
    return p


def project(p, cfg):
    with torch.no_grad():
        for kind in ('s', 'm'):  # box on element values x in [0, xbar], y in [0, ybar]
            if 'b' + kind in p:
                x = ((p['s' + kind] + p['b' + kind]) / 2).clamp(0.0, cfg.xbar)
                y = ((p['s' + kind] - p['b' + kind]) / 2).clamp(0.0, cfg.ybar)
                p['b' + kind].copy_(x - y)
                p['s' + kind].copy_(x + y)
        if 'Wr' in p:
            nrm = (p['Wr'] ** 2 + p['Wi'] ** 2).sum((-1, -2), keepdim=True).sqrt()
            sc = torch.clamp(1.0 / nrm, max=1.0)  # ||W_n||_F <= 1 (unit), power applied in forward
            p['Wr'].mul_(sc)
            p['Wi'].mul_(sc)


def build(p, ch, cfg, mode, R_ohm=None, tol=None):
    """Return Theta [Bt,Nc|1,G,Ng,Ng], T = Theta G, W. R_ohm / tol: lossy or perturbed circuit (evaluation)."""
    if mode == 'flat':
        Zs = 0.5 * (p['Zf'] + p['Zf'].transpose(-1, -2))  # symmetric -> Theta unitary and symmetric
        Th = theta_from_ZB(Zs).unsqueeze(1)  # same for all subcarriers
        Th = Th.expand(-1, cfg.Nc, -1, -1, -1)
    elif mode == 'circuit_nb':  # narrowband design model: response at fc used on every subcarrier
        R_ = cfg.R_ohm if R_ohm is None else R_ohm
        if R_ > 0:
            Th = theta_from_ZY(circuit_ZY(p, cfg, torch.ones(1), R_)).expand(-1, cfg.Nc, -1, -1, -1)
        else:
            Th = theta_from_ZB(circuit_ZB(p, cfg, torch.ones(1))).expand(-1, cfg.Nc, -1, -1, -1)
    elif (cfg.R_ohm if R_ohm is None else R_ohm) > 0 or tol is not None:
        R_ohm = cfg.R_ohm if R_ohm is None else R_ohm
        Th = theta_from_ZY(circuit_ZY(p, cfg, ch['r'], R_ohm, tol))
    else:
        Th = theta_from_ZB(circuit_ZB(p, cfg, ch['r']))
    T = apply_theta(Th, ch['G'], cfg)
    P = 10 ** (cfg.snr_c_dB / 10)
    W = math.sqrt(P) * (p['Wr'] + 1j * p['Wi'])
    if W.dim() == 4 and W.shape[1] == 1 and cfg.Nc > 1:  # one precoder shared by all subcarriers (fixed incident wavefront)
        W = W.expand(-1, cfg.Nc, -1, -1)
    return Th, T, W


# ----------------------------------------------------------------------------- AL objective
def al_terms(rate, crb_th, crb_r, cfg):
    eth = (cfg.eps_th_deg * math.pi / 180) ** 2
    er = cfg.eps_r_m ** 2
    g1 = torch.log(crb_th / eth)  # <= 0 required
    g2 = torch.log(crb_r / er)
    return torch.cat([g1, g2], dim=-1)  # [Bt,2Q]


def al_value(rate, gcon, lam, rho):
    # PHR augmented Lagrangian for inequality constraints, per realisation
    z = torch.clamp(gcon + lam / rho, min=0.0)
    return -rate + 0.5 * rho * (z ** 2 - (lam / rho) ** 2).sum(-1)


class Adam:
    """Plain Adam on a dict of tensors (per realisation independent because it acts elementwise)."""

    def __init__(self, p, lrs, b1=0.9, b2=0.999):
        self.m = {k: torch.zeros_like(v) for k, v in p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in p.items()}
        self.lrs, self.b1, self.b2, self.t = lrs, b1, b2, 0

    def step(self, p, grads):
        self.t += 1
        with torch.no_grad():
            for k in p:
                gk = grads[k]
                self.m[k].mul_(self.b1).add_((1 - self.b1) * gk)
                self.v[k].mul_(self.b2).add_((1 - self.b2) * gk * gk)
                mh = self.m[k] / (1 - self.b1 ** self.t)
                vh = self.v[k] / (1 - self.b2 ** self.t)
                p[k].sub_(self.lrs[k] * mh / (vh.sqrt() + 1e-12))


def default_lrs(mode):
    lr = {'Wr': 0.02, 'Wi': 0.02}
    if mode == 'flat':
        lr['Zf'] = 0.05
    else:
        lr.update({'bs': 0.05, 'bm': 0.05, 'ss': 0.3, 'sm': 0.3})
    return lr


def optimise(cfg, ch, mode='circuit', sensing=True, outer=10, inner=60, rho0=1.0, seed=0,
             p0=None, freeze_circuit=False, lrs=None, verbose=False, trace=False):
    """AL-PG. mode: 'circuit' (proposed, dispersion aware), 'flat' (ideal frequency-flat BD-RIS).
    sensing=False gives the rate-only design. freeze_circuit optimises W only."""
    Bt = ch['G'].shape[0]
    p = p0 if p0 is not None else init_params(cfg, Bt, mode, seed)
    p = {k: v.clone() for k, v in p.items()}
    lr = lrs or default_lrs(mode)
    if freeze_circuit:
        lr = {k: (v if k in ('Wr', 'Wi') else 0.0) for k, v in lr.items()}
    opt = Adam(p, lr)
    lam = torch.zeros(Bt, 2 * cfg.Q)
    rho = rho0 * torch.ones(Bt, 1)
    hist = []
    for o in range(outer):
        for it in range(inner):
            for v in p.values():
                v.requires_grad_(True)
            _, T, W = build(p, ch, cfg, mode)
            rate, cth, cr = metrics(T, W, ch, cfg)
            if sensing:
                gcon = al_terms(rate, cth, cr, cfg)
                obj = al_value(rate, gcon, lam, rho).sum()
            else:
                obj = -rate.sum()
            grads = torch.autograd.grad(obj, list(p.values()), allow_unused=True)
            grads = {k: (gk if gk is not None else torch.zeros_like(p[k])) for k, gk in zip(p.keys(), grads)}
            for v in p.values():
                v.requires_grad_(False)
            opt.step(p, grads)
            project(p, cfg)
            if trace:
                hist.append((rate.detach().mean().item(),
                             (cth.detach().max(-1).values.sqrt() * 180 / math.pi).mean().item()))
        if sensing:
            with torch.no_grad():
                _, T, W = build(p, ch, cfg, mode)
                rate, cth, cr = metrics(T, W, ch, cfg)
                gcon = al_terms(rate, cth, cr, cfg)
                lam = torch.clamp(lam + rho * gcon, min=0.0)
                viol = gcon.clamp(min=0).max(-1).values
                rho = torch.where(viol.view(-1, 1) > 0.05, rho * 2.0, rho)
                rho = rho.clamp(max=1e3)
        if verbose:
            print(f'  outer {o}: rate {rate.mean():.3f}  max RMSE_th {(cth.max(-1).values.sqrt()*180/math.pi).mean():.3f} deg'
                  f'  max RMSE_r {cr.max(-1).values.sqrt().mean():.3f} m')
    with torch.no_grad():
        Th, T, W = build(p, ch, cfg, mode)
        rate, cth, cr = metrics(T, W, ch, cfg)
    out = dict(p=p, rate=rate, crb_th=cth, crb_r=cr, Th=Th)
    if trace:
        out['hist'] = hist
    return out


def summarize(res, cfg):
    rmse_th = res['crb_th'].max(-1).values.sqrt() * 180 / math.pi
    rmse_r = res['crb_r'].max(-1).values.sqrt()
    feas = (rmse_th <= cfg.eps_th_deg * 1.02) & (rmse_r <= cfg.eps_r_m * 1.02)
    return dict(rate=res['rate'].mean().item(), rmse_th=rmse_th.median().item(),
                rmse_th_mean=rmse_th.mean().item(), rmse_r=rmse_r.median().item(), feas=feas.double().mean().item())
