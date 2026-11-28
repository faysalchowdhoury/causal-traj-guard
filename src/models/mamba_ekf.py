"""
CausalTraj-Guard -- Hybrid Mamba-EKF forecaster with orthogonal
driver-vs-kinematic subspace factorisation.

Authors: Faysal A. Chowdhoury and Lu Sun (Rochester Institute of Technology)

* SelectiveSSM / MambaEncoder: pure-PyTorch selective state-space model
  (input-dependent Delta, B, C; diagonal A; causal depthwise conv; gated
  output) mapping per-frame BSM features to a 32-D latent z_t.
* OrthogonalCausalSubspace: two linear 32->16 heads, z_driver and z_kin,
  with the batch Frobenius decorrelation penalty
        L_orth = || Zd_hat^T Zk_hat ||_F^2
  where Zd_hat, Zk_hat are batch-centred, column-normalised latents.
  z_driver is supervised by episode-level driving-style descriptors
  (time-headway preference, acceleration spread, lateral activity).
* DiffEKF: differentiable EKF on x = [px, py, v, psi, a] with a unicycle /
  constant-acceleration transition (Jacobian F_t) and BSM measurement
  z = [px, py, v, a] (H_t constant selection matrix).  The process
  covariance is Q_t = diag(q0 * exp(W z_kin_{t-1})), i.e. it is modulated
  only by the kinematic subspace; R is a learned diagonal.
Training maximises the EKF innovation likelihood on benign data only.
No physics-informed neural network (PINN) loss is used anywhere.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DT = 0.1
H = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0],
                  [0, 0, 1, 0, 0], [0, 0, 0, 0, 1]], dtype=torch.float32)


class SelectiveSSM(nn.Module):
    def __init__(self, d: int, d_state: int = 16, expand: int = 2, d_conv: int = 4):
        super().__init__()
        di = expand * d
        self.di, self.ds, self.dc = di, d_state, d_conv
        self.dt_rank = max(1, math.ceil(d / 16))
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(di, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d)

    def _ssm_params(self, x):
        dbc = self.x_proj(x)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.ds, self.ds], -1)
        dt = F.softplus(self.dt_proj(dt))
        return dt, Bm, Cm

    def forward(self, u):  # (B, L, d)
        Bsz, L, _ = u.shape
        xz = self.in_proj(self.norm(u))
        x, z = xz.chunk(2, -1)
        x = self.conv(x.transpose(1, 2))[..., :L].transpose(1, 2)
        x = F.silu(x)
        dt, Bm, Cm = self._ssm_params(x)
        A = -torch.exp(self.A_log)
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # B,L,di,N
        dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
        h = u.new_zeros(Bsz, self.di, self.ds)
        hs = []
        # unbind (not slicing) keeps the backward pass O(L) in memory traffic
        for dA_t, dBx_t in zip(dA.unbind(1), dBx.unbind(1)):
            h = dA_t * h + dBx_t
            hs.append(h)
        y = (torch.stack(hs, 1) * Cm.unsqueeze(2)).sum(-1) + x * self.D
        return u + self.out_proj(y * F.silu(z))

    # ---- streaming (one frame, many vehicles) ---------------------------
    def init_cache(self, n):
        return (torch.zeros(n, self.di, self.dc - 1), torch.zeros(n, self.di, self.ds))

    def step(self, u, cache):  # u (n, d)
        conv_buf, h = cache
        xz = self.in_proj(self.norm(u))
        x, z = xz.chunk(2, -1)
        window = torch.cat([conv_buf, x.unsqueeze(-1)], -1)     # n,di,dc
        x = (window * self.conv.weight.squeeze(1)).sum(-1) + self.conv.bias
        x = F.silu(x)
        dt, Bm, Cm = self._ssm_params(x)
        A = -torch.exp(self.A_log)
        h = torch.exp(dt.unsqueeze(-1) * A) * h + dt.unsqueeze(-1) * Bm.unsqueeze(1) * x.unsqueeze(-1)
        y = (h * Cm.unsqueeze(1)).sum(-1) + x * self.D
        return u + self.out_proj(y * F.silu(z)), (window[..., 1:], h)


class MambaEncoder(nn.Module):
    def __init__(self, d_in=8, d_model=32, n_layers=2, d_latent=32):
        super().__init__()
        self.inp = nn.Linear(d_in, d_model)
        self.layers = nn.ModuleList([SelectiveSSM(d_model) for _ in range(n_layers)])
        self.out = nn.Linear(d_model, d_latent)

    def forward(self, f):
        h = self.inp(f)
        for l in self.layers:
            h = l(h)
        return self.out(h)

    def init_cache(self, n):
        return [l.init_cache(n) for l in self.layers]

    def step(self, f, cache):
        h = self.inp(f)
        new = []
        for l, c in zip(self.layers, cache):
            h, c = l.step(h, c)
            new.append(c)
        return self.out(h), new


class OrthogonalCausalSubspace(nn.Module):
    def __init__(self, d_latent=32, d_sub=16, n_style=3):
        super().__init__()
        self.Ud = nn.Linear(d_latent, d_sub, bias=False)
        self.Uk = nn.Linear(d_latent, d_sub, bias=False)
        self.style_head = nn.Linear(d_sub, n_style)

    def forward(self, z):
        return self.Ud(z), self.Uk(z)

    @staticmethod
    def orth_loss(zd, zk):
        zd = zd.reshape(-1, zd.shape[-1])
        zk = zk.reshape(-1, zk.shape[-1])
        zd = zd - zd.mean(0)
        zk = zk - zk.mean(0)
        zd = zd / (zd.norm(dim=0, keepdim=True) + 1e-6)
        zk = zk / (zk.norm(dim=0, keepdim=True) + 1e-6)
        return (zd.T @ zk).pow(2).sum()

    def lifted(self, zd, zk):
        """Embed both coordinates back into R^32 for per-sample cosine."""
        return zd @ self.Ud.weight, zk @ self.Uk.weight


def _f_jac(xs):
    """Transition and Jacobian for x=[px,py,v,psi,a]; xs (B,5)."""
    px, py, v, psi, a = xs.unbind(-1)
    c, s = torch.cos(psi), torch.sin(psi)
    d = v * DT + 0.5 * a * DT * DT
    nx = torch.stack([px + d * c, py + d * s, v + a * DT, psi, a], -1)
    B = xs.shape[0]
    Fm = torch.eye(5).repeat(B, 1, 1)
    Fm[:, 0, 2] = DT * c
    Fm[:, 0, 3] = -d * s
    Fm[:, 0, 4] = 0.5 * DT * DT * c
    Fm[:, 1, 2] = DT * s
    Fm[:, 1, 3] = d * c
    Fm[:, 1, 4] = 0.5 * DT * DT * s
    Fm[:, 2, 4] = DT
    return nx, Fm


class MambaEKF(nn.Module):
    """mode: 'full'   Q from z_kin only, orthogonality penalty on;
          'noorth' Q from [z_driver, z_kin] (driver style leaks into Q),
                   no orthogonality penalty (style supervision kept);
          'ekf'    constant learned Q (standard EKF baseline)."""

    def __init__(self, mode="full", d_in=8):
        super().__init__()
        self.mode = mode
        self.log_q0 = nn.Parameter(torch.log(torch.tensor([0.05, 0.05, 0.1, 0.002, 1.0])))
        self.log_r = nn.Parameter(torch.log(torch.tensor([0.3, 0.3, 0.2, 0.5])))
        if mode != "ekf":
            self.enc = MambaEncoder(d_in=d_in)
            self.sub = OrthogonalCausalSubspace()
            self.q_head = nn.Linear(16 if mode == "full" else 32, 5)
            nn.init.zeros_(self.q_head.weight)
            nn.init.zeros_(self.q_head.bias)
        self.register_buffer("f_mu", torch.zeros(d_in))
        self.register_buffer("f_sd", torch.ones(d_in))

    def latents(self, f):
        z = self.enc((f - self.f_mu) / self.f_sd)
        zd, zk = self.sub(z)
        return z, zd, zk

    def q_scale(self, z, zk):
        src = zk if self.mode == "full" else torch.cat([self.sub.Ud(z), zk], -1)
        return torch.exp(torch.clamp(self.q_head(src), -4, 4))

    def forward(self, meas, f):
        """meas (B,T,4) [x,y,v,a] relative to first frame; f (B,T,8).
        Returns innovations nu (B,T,4), S (B,T,4,4), latents."""
        B, T, _ = meas.shape
        if self.mode != "ekf":
            z, zd, zk = self.latents(f)
            qs = self.q_scale(z, zk)
            # causal: Q_t uses the latent of frame t-1
            qs = torch.cat([torch.ones_like(qs[:, :1]), qs[:, :-1]], 1)
        else:
            z = zd = zk = None
            qs = torch.ones(B, T, 5)
        q0 = torch.exp(self.log_q0)
        R = torch.diag_embed(torch.exp(self.log_r)).expand(B, 4, 4)
        Hm = H.expand(B, 4, 5)
        x = torch.zeros(B, 5)
        x[:, 0], x[:, 1], x[:, 2], x[:, 4] = meas[:, 0, 0], meas[:, 0, 1], meas[:, 0, 2], meas[:, 0, 3]
        P = torch.diag(torch.tensor([1.0, 1.0, 1.0, 0.01, 1.0])).repeat(B, 1, 1)
        nus = [torch.zeros(B, 4)]
        Ss = [torch.eye(4).repeat(B, 1, 1)]
        meas_t = meas.unbind(1)
        qs_t = qs.unbind(1)
        for t in range(1, T):
            x, Fm = _f_jac(x)
            Q = torch.diag_embed(q0 * qs_t[t])
            P = Fm @ P @ Fm.transpose(1, 2) + Q
            nu = meas_t[t] - x @ H.T
            S = Hm @ P @ Hm.transpose(1, 2) + R
            Kg = torch.linalg.solve(S, Hm @ P).transpose(1, 2)    # B,5,4
            x = x + (Kg @ nu.unsqueeze(-1)).squeeze(-1)
            IKH = torch.eye(5) - Kg @ Hm
            P = IKH @ P @ IKH.transpose(1, 2) + Kg @ R @ Kg.transpose(1, 2)
            nus.append(nu)
            Ss.append(S)
        return torch.stack(nus, 1), torch.stack(Ss, 1), (z, zd, zk)

    @staticmethod
    def nll(nu, S, t_min=5):
        nu, S = nu[:, t_min:], S[:, t_min:]
        sol = torch.linalg.solve(S, nu.unsqueeze(-1)).squeeze(-1)
        maha = (nu * sol).sum(-1)
        return 0.5 * (maha + torch.logdet(S)).mean()

    @staticmethod
    def mahalanobis(nu, S):
        sol = torch.linalg.solve(S, nu.unsqueeze(-1)).squeeze(-1)
        return torch.sqrt(torch.clamp((nu * sol).sum(-1), min=0))


def to_meas(rep: np.ndarray) -> torch.Tensor:
    m = rep.copy()
    m[..., 0] -= rep[:, :1, 0]
    m[..., 1] -= rep[:, :1, 1]
    return torch.from_numpy(m.astype(np.float32))


def train_mamba_ekf(mode, rep, feats, style, seed, epochs=8, batch=128,
                    lr=3e-3, w_orth=0.05, w_style=0.1, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MambaEKF(mode)
    f_all = feats.reshape(-1, feats.shape[-1])
    model.f_mu.copy_(torch.from_numpy(f_all.mean(0)))
    model.f_sd.copy_(torch.from_numpy(f_all.std(0) + 1e-3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    meas = to_meas(rep)
    ft = torch.from_numpy(feats)
    st = torch.from_numpy(style.astype(np.float32))
    n = len(rep)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = []
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            nu, S, (z, zd, zk) = model(meas[idx], ft[idx])
            loss = model.nll(nu, S)
            parts = {"nll": loss.item()}
            if mode != "ekf":
                lo = model.sub.orth_loss(zd[:, 5:], zk[:, 5:])
                pred = model.sub.style_head(zd[:, 20:]).mean(1)
                ls = F.mse_loss(pred, st[idx])
                loss = loss + w_style * ls
                if mode == "full":
                    loss = loss + w_orth * lo
                parts.update(orth=lo.item(), style=ls.item())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot.append(parts)
        mean = {k: float(np.mean([p[k] for p in tot])) for k in tot[0]}
        hist.append(mean)
        log(f"    [{mode}] epoch {ep + 1}/{epochs} " +
            " ".join(f"{k}={v:.4f}" for k, v in mean.items()))
    model.eval()
    return model, hist


@torch.no_grad()
def infer(model, rep, feats, batch=512):
    meas = to_meas(rep)
    ft = torch.from_numpy(feats)
    r1, zds, zks = [], [], []
    for i in range(0, len(rep), batch):
        nu, S, (z, zd, zk) = model(meas[i:i + batch], ft[i:i + batch])
        r1.append(model.mahalanobis(nu, S).numpy())
        if zd is not None:
            zds.append(zd.numpy())
            zks.append(zk.numpy())
    out = {"r1": np.concatenate(r1)}
    if zds:
        out["zd"] = np.concatenate(zds)
        out["zk"] = np.concatenate(zks)
    return out
