"""Training of the LCDiff denoiser.

Loss per step:  beta_eps * ||eps_pred - eps||^2 + beta_rec * ||x_recon - x0||^2 + beta * KL_fb(q(z|x0) || p(z))
with t ~ U{0, ..., T-1}.

The KL term is delayed. Stage 1 (epochs 1..kl_start_epoch) trains without it, so that the decoder learns to use the
latent code. At the start of stage 2:
  * the fixed Gaussian prior p(z) is set to the moments of the aggregate posterior of all training windows and frozen;
  * the KL weight is set once by a loss ratio, beta = min(eta * L_task / L_KL, beta_kl_max), on 128 training windows;
  * free bits: a latent unit receives no KL gradient while its batch-mean KL per position is below `free_bits`.
The checkpoint holds the EMA weights (decay 0.995).
"""
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import WindowDataset, split_normal
from .model import AttnVAEBottleneck1D, build


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def update_ema(ema, model, decay=0.995):
    es, ms = ema.state_dict(), model.state_dict()
    for k, v in es.items():
        if "prior_mu" in k or "prior_logvar" in k or "bottleneck_gate" in k or not torch.is_floating_point(v):
            es[k] = ms[k]
        else:
            v.mul_(decay).add_(ms[k], alpha=1.0 - decay)
    ema.load_state_dict(es)


@torch.no_grad()
def moment_matched_prior(model, x: np.ndarray, L: int, starts, batch=256):
    """mu_p = E[mu], sigma_p^2 = E[sigma^2 + mu^2] - mu_p^2 per latent unit, over all training windows and positions"""
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    s1 = s2 = n = 0
    for b in range(0, len(starts), batch):
        xb = np.stack([x[s:s + L].T for s in starts[b:b + batch]]).astype(np.float32)
        _, hc = model.encode_clean(torch.from_numpy(xb).to(dev))
        mu, logvar = model.vae_bottleneck.encode(hc)
        s1, s2 = s1 + mu.sum(dim=(0, 2)), s2 + (logvar.exp() + mu ** 2).sum(dim=(0, 2))
        n = n + mu.numel() // mu.size(1)
    model.train(was)
    pm = s1 / n
    return pm, (s2 / n - pm ** 2).clamp_min(1e-8).log()


def set_prior(model, pm, plv):
    b = model.vae_bottleneck
    b.base_prior_mu.data.copy_(pm)
    b.base_prior_logvar.data.copy_(plv)
    b.base_prior_mu.requires_grad_(False)
    b.base_prior_logvar.requires_grad_(False)


def loss_ratio_beta(model, sched, X0: torch.Tensor, cfg):
    """beta = min(eta * L_task / L_KL, beta_kl_max) on a fixed batch; uses a forked RNG (training randomness unchanged)"""
    tc = cfg["train"]
    B = len(X0)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(1000)
        t = torch.randint(0, sched.T, (B,)).to(X0.device)
        noise = torch.randn(X0.shape).to(X0.device)
        out = model(sched.q_sample(X0, t, noise), t, X0, sample_z=True)  # train mode, as in the training steps
        task = tc["beta_eps"] * F.mse_loss(out["eps_pred"], noise) + tc["beta_rec"] * F.mse_loss(out["x_recon"], X0)
        pm, plv = model.vae_bottleneck.prior(out["mu"])
        kl = AttnVAEBottleneck1D.kl(out["mu"], out["logvar"], pm, plv).sum(1).mean()
    return min(tc["eta"] * float(task) / (float(kl) + 1e-8), tc["beta_kl_max"]), float(task), float(kl)


def kl_loss(out, model, free_bits):
    pm, plv = model.vae_bottleneck.prior(out["mu"])
    kl = AttnVAEBottleneck1D.kl(out["mu"], out["logvar"], pm, plv)        # [B, Z, Lb]
    if free_bits > 0:
        kl = kl * (kl.mean(dim=(0, 2), keepdim=True) >= free_bits).float().detach()
    return kl.sum(1).mean(1).mean()


def train(cfg: dict, data_dir, out_dir, seed: int = 0, device: str = "cpu", log=print):
    tc, L, T_ = cfg["train"], int(cfg["window"]), int(cfg["diffusion"]["T"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    series = np.load(Path(data_dir) / "train.npy")
    trn, val = split_normal(series, cfg["val_ratio"])
    seed_everything(seed)
    train_ds, val_ds = WindowDataset(trn, L, tc["stride"]), WindowDataset(val, L, tc["stride"])
    train_dl = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=tc["batch_size"], shuffle=False)

    # fixed batch for the loss-ratio KL weight: 128 training windows (rng 0) on the scoring-stride grid
    starts = np.arange(0, len(trn) - L + 1, cfg["score"]["stride"])
    pick = np.sort(np.random.default_rng(0).choice(len(starts), size=min(128, len(starts)), replace=False))
    beta_X = torch.from_numpy(np.stack([trn[s:s + L].T for s in starts[pick]]).astype(np.float32))

    model, sched = build(cfg, series.shape[1])
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), tc["lr"])
    E = int(tc["epochs"])
    decay = tc["lr_ratio"] ** (1 / max(1, E - 1))
    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: decay ** e)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    a_bar = sched.alphas_cumprod.to(device)
    K, beta = int(tc["kl_start_epoch"]), 0.0
    history = []
    for epoch in range(1, E + 1):
        model.train()
        if epoch == K + 1:   # switch to stage 2
            pm, plv = moment_matched_prior(model, trn, L, train_ds.starts)
            set_prior(model, pm, plv)
            set_prior(ema, pm, plv)
            beta, l_task, l_kl = loss_ratio_beta(model, sched, beta_X.to(device), cfg)
            log(f"[stage 2] prior set from {len(train_ds)} windows; beta = {beta:.3g} (L_task {l_task:.4g}, L_KL {l_kl:.4g})")
        tot, n = 0.0, 0
        for x0 in train_dl:
            x0 = x0.to(device)
            B = len(x0)
            t = torch.randint(low=0, high=T_, size=(B,), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            a = a_bar[t].view(B, 1, 1)
            out = model(a.sqrt() * x0 + (1 - a).sqrt() * noise, t, x0, sample_z=True)
            loss = tc["beta_eps"] * F.mse_loss(out["eps_pred"], noise) + tc["beta_rec"] * F.mse_loss(out["x_recon"], x0)
            if beta > 0:
                loss = loss + beta * kl_loss(out, model, tc["free_bits"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            update_ema(ema, model, tc["ema_decay"])
            tot, n = tot + float(loss) * B, n + B
        v = validate(model, val_dl, a_bar, T_, cfg, device)
        history.append({"epoch": epoch, "beta": beta, "train_loss": tot / max(n, 1), **v})
        log(json.dumps(history[-1]))
        torch.save({"model": ema.state_dict(), "config": cfg, "in_channels": series.shape[1], "seed": seed},
                   out_dir / "model.pt")
        lr_sched.step()
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return ema


@torch.no_grad()
def validate(model, dl, a_bar, T_, cfg, device):
    model.eval()
    s = {"val_eps": 0.0, "val_rec": 0.0}
    n = 0
    for x0 in dl:
        x0 = x0.to(device)
        B = len(x0)
        t = torch.full((B,), T_ // 2, device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        a = a_bar[t].view(B, 1, 1)
        out = model(a.sqrt() * x0 + (1 - a).sqrt() * noise, t, x0, sample_z=False)
        s["val_eps"] += float(F.mse_loss(out["eps_pred"], noise)) * B
        s["val_rec"] += float(F.mse_loss(out["x_recon"], x0)) * B
        n += B
    return {k: v / max(n, 1) for k, v in s.items()}


def load_model(run_dir, device="cpu"):
    ck = torch.load(Path(run_dir) / "model.pt", map_location=device, weights_only=False)
    model, sched = build(ck["config"], ck["in_channels"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, sched, ck["config"]

