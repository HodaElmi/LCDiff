"""Window scores of LCDiff, all from one denoising pass at a fixed step t = T/2 (one fixed noise draw, z = mu).

Three components, each standardised on the normal validation windows:
  P  per-channel reconstruction error: the squared error of every channel is standardised by its normal mean and
     standard deviation, and the k largest are averaged (k = all channels by default);
  BG residual Mahalanobis distance: the mean residual x0 - x_recon of every channel, Mahalanobis distance across
     channels with a Ledoit-Wolf covariance fitted on the normal validation windows;
  Q  decoder score: the per-level cosine distance of the skip-free feature decoder, standardised per level and
     averaged over levels.
"""
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from .decoder import feature_distance


@torch.no_grad()
def window_features(model, sched, x: np.ndarray, L: int, starts, decoder=None, lens=None, t_ratio=0.5, batch=256):
    """per window: per-channel squared error e2 [N, C], per-channel mean residual m1 [N, C],
    decoder distances q [N, levels] (if a decoder is given)"""
    t_s = int(t_ratio * sched.T)
    g = torch.Generator().manual_seed(0)
    e2, m1, q = [], [], []
    for b in range(0, len(starts), batch):
        x0 = torch.from_numpy(np.stack([x[s:s + L].T for s in starts[b:b + batch]]).astype(np.float32))
        B = len(x0)
        t = torch.full((B,), t_s, dtype=torch.long)
        noise = torch.randn(x0.shape, generator=g)
        xr = model(sched.q_sample(x0, t, noise), t, x0, sample_z=False)["x_recon"]
        r = x0 - xr
        e2.append(r.pow(2).mean(-1).numpy())
        m1.append(r.mean(-1).numpy())
        if decoder is not None:
            feats, hc = model.encode_clean(x0)
            q.append(feature_distance(decoder(hc, lens), feats).numpy())
    out = {"e2": np.concatenate(e2), "m1": np.concatenate(m1)}
    if decoder is not None:
        out["q"] = np.concatenate(q)
    return out


def _z(te, va):
    return (te - va.mean()) / va.std(), (va - va.mean()) / va.std()


def topk_mean(z, k):
    return np.sort(z, 1)[:, -k:].mean(1)


def channel_z(te_e2, va_e2):
    mu, sd = va_e2.mean(0), va_e2.std(0) + 1e-8
    return (te_e2 - mu) / sd, (va_e2 - mu) / sd


def score_P(te, va, k=None):
    zt, zv = channel_z(te["e2"], va["e2"])
    k = zt.shape[1] if k is None else k
    return _z(topk_mean(zt, k), topk_mean(zv, k))


def score_BG(te, va):
    lw = LedoitWolf().fit(va["m1"])

    def d(X):
        D = X - lw.location_
        return np.einsum("ij,jk,ik->i", D, lw.precision_, D)
    return _z(d(te["m1"]), d(va["m1"]))


def score_Q(te, va):
    mv, sv = va["q"].mean(0), va["q"].std(0) + 1e-12
    return _z(((te["q"] - mv) / sv).mean(1), ((va["q"] - mv) / sv).mean(1))


def components(te, va, k=None):
    """{name: (test window score, validation window score)}, each z-scored on validation"""
    c = {"P": score_P(te, va, k), "BG": score_BG(te, va)}
    if "q" in te:
        c["Q"] = score_Q(te, va)
    return c


def fuse(c, w):
    """w = (a, b, c) on (P, Q, BG)"""
    out_te, out_va = 0.0, 0.0
    for name, x in zip(("P", "Q", "BG"), w):
        if x:
            out_te, out_va = out_te + x * c[name][0], out_va + x * c[name][1]
    return out_te, out_va


@torch.no_grad()
def latent_usage(model, sched, x: np.ndarray, L: int, n=128, t_ratio=0.5):
    """swap test (reconstruction error with the latent code of another window / with the window's own code) and
    active units (latent units whose window-mean posterior mean varies across windows by more than 0.01)"""
    starts = np.arange(0, len(x) - L + 1, max(1, (len(x) - L) // n))[:n]
    x0 = torch.from_numpy(np.stack([x[s:s + L].T for s in starts]).astype(np.float32))
    B = len(x0)
    t = torch.full((B,), int(t_ratio * sched.T), dtype=torch.long)
    xt = sched.q_sample(x0, t, torch.randn(x0.shape, generator=torch.Generator().manual_seed(7)))
    own = model(xt, t, x0, sample_z=False)
    other = model(xt, t, x0, sample_z=False, z_override=own["mu"][torch.roll(torch.arange(B), 1)])
    rec = lambda o: float((o["x_recon"] - x0).pow(2).mean())  # noqa: E731
    return {"swap_ratio": rec(other) / rec(own), "active_units": int((own["mu"].mean(-1).var(0) > 0.01).sum()),
            "latent_dim": int(own["mu"].shape[1])}
