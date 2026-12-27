"""LCDiff network: a 1-D U-Net denoiser whose decoder is conditioned on the latent code of the clean window.

Two paths share the same U-Net encoder weights:

* the clean path encodes the clean window x0 (diffusion step 0); its bottleneck features go through an
  attention-based variational bottleneck (BiLSTM + multi-head self-attention) that gives a latent code z;
* the noisy path encodes x_t and keeps the usual encoder-to-decoder skip connections.

z enters the decoder twice: through the bottleneck decoder at the deepest level, and through feature-wise
modulation (FiLM) after every up-block. The network predicts the noise (eps) and the clean window (x0).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(-math.log(10000) * torch.arange(0, self.dim, 2, device=t.device) / self.dim)
        args = t.float().view(-1).unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


def sinusoidal_pos_emb(L: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(L, device=device).float()
    freqs = torch.exp(-math.log(10000) * torch.arange(0, dim, 2, device=device).float() / dim)
    args = pos[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((L, 1), device=device)], dim=-1)
    return emb


class ConvBlock(nn.Module):
    """Two convolutions with time conditioning, then self-attention over positions and (optionally) cross-attention
    to a time + position context."""

    def __init__(self, in_ch: int, out_ch: int, heads: int = 4, time_dim: int = 128, use_cross_attention: bool = True):
        super().__init__()
        self.use_cross_attention = use_cross_attention
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        self.act = nn.SiLU()
        self.self_attn = nn.MultiheadAttention(embed_dim=out_ch, num_heads=heads, batch_first=True)
        self.self_norm = nn.LayerNorm(out_ch)
        if use_cross_attention:
            self.cross_attn = nn.MultiheadAttention(embed_dim=out_ch, num_heads=heads, batch_first=True)
            self.cross_norm = nn.LayerNorm(out_ch)
            self.time_proj = nn.Linear(time_dim, out_ch)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.residual_proj = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.conv1(x) + self.time_mlp(t_emb).unsqueeze(-1)
        h = self.act(self.norm1(h.transpose(1, 2))).transpose(1, 2)
        h = self.conv2(h)
        h = self.act(self.norm2(h.transpose(1, 2))).transpose(1, 2)
        seq = h.transpose(1, 2)
        att, _ = self.self_attn(seq, seq, seq)
        seq = self.self_norm(att + seq)
        if self.use_cross_attention:
            _, L, C = seq.shape
            ctx = self.time_proj(t_emb).unsqueeze(1) + sinusoidal_pos_emb(L, C, seq.device).unsqueeze(0)
            att, _ = self.cross_attn(seq, ctx, ctx)
            seq = self.cross_norm(seq + att)
        h = seq.transpose(1, 2)
        if self.residual_proj is not None:
            residual = self.residual_proj(residual)
        return h + residual


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, heads, time_dim, use_cross_attention=True):
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch, heads, time_dim, use_cross_attention)
        self.pool = nn.MaxPool1d(kernel_size=2)

    def forward(self, x, t_emb):
        skip = self.block(x, t_emb)
        return skip, self.pool(skip)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, heads, time_dim, use_cross_attention=True):
        super().__init__()
        self.upconv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=2, stride=2)
        self.block = ConvBlock(out_ch + skip_ch, out_ch, heads, time_dim, use_cross_attention)

    def forward(self, x, skip, t_emb):
        x = self.upconv(x)
        d = skip.size(-1) - x.size(-1)
        if d > 0:
            x = F.pad(x, (d // 2, d - d // 2))
        elif d < 0:
            skip = F.pad(skip, (-d // 2, -d - (-d // 2)))
        return self.block(torch.cat([x, skip], dim=1), t_emb)


class AttnVAEBottleneck1D(nn.Module):
    """Attention-based variational bottleneck: BiLSTM + self-attention encoder to a per-position Gaussian posterior,
    and the mirrored decoder from z. The prior is a fixed diagonal Gaussian shared over positions; its moments are
    set from the training latents when the KL term is switched on (see lcdiff.train)."""

    def __init__(self, in_channels: int, latent_dim: int, d_model: int = 128, lstm_hidden: int = 128,
                 vae_lstm_layers: int = 1, n_heads: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc_proj = nn.Linear(in_channels, d_model)
        self.enc_lstm = nn.LSTM(d_model, lstm_hidden, num_layers=vae_lstm_layers, batch_first=True, bidirectional=True)
        self.enc_post = nn.Linear(2 * lstm_hidden, d_model)
        self.enc_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.mu_head = nn.Linear(d_model, latent_dim)
        self.logvar_head = nn.Linear(d_model, latent_dim)
        self.dec_proj = nn.Linear(latent_dim, d_model)
        self.dec_lstm = nn.LSTM(d_model, lstm_hidden, num_layers=vae_lstm_layers, batch_first=True, bidirectional=True)
        self.dec_post = nn.Linear(2 * lstm_hidden, d_model)
        self.dec_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.out_proj = nn.Linear(d_model, in_channels)
        self.base_prior_mu = nn.Parameter(torch.zeros(latent_dim))
        self.base_prior_logvar = nn.Parameter(torch.zeros(latent_dim))

    def encode(self, h: torch.Tensor):
        s, _ = self.enc_lstm(self.enc_proj(h.transpose(1, 2)))
        s = self.enc_post(s)
        s, _ = self.enc_attn(s, s, s)
        return self.mu_head(s).transpose(1, 2), self.logvar_head(s).transpose(1, 2)   # [B, Z, Lb] each

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        s, _ = self.dec_lstm(self.dec_proj(z.transpose(1, 2)))
        s = self.dec_post(s)
        s, _ = self.dec_attn(s, s, s)
        return self.out_proj(s).transpose(1, 2)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def prior(self, like: torch.Tensor):
        """prior mean and log-variance expanded to the shape of `like` [B, Z, Lb]"""
        B, _, L = like.shape
        mu = self.base_prior_mu.view(1, -1, 1).expand(B, -1, L)
        logvar = torch.clamp(self.base_prior_logvar, -10, 10).view(1, -1, 1).expand(B, -1, L)
        return mu, logvar

    @staticmethod
    def kl(mu, logvar, ref_mu, ref_logvar):
        """KL(q || p) per latent unit and position, [B, Z, Lb]"""
        var = torch.exp(torch.clamp(logvar, -30, 20))
        ref_var = torch.exp(torch.clamp(ref_logvar, -30, 20))
        return 0.5 * ((ref_logvar - logvar) + var / ref_var + (mu - ref_mu).pow(2) / ref_var - 1.0)


class LCDiff(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 64, time_dim: int = 128, vae_latent_dim: int = 128,
                 vae_d_model: int = 128, vae_lstm_layers: int = 1, lstm_hidden: int = 128, depth: int = 3,
                 heads: int = 4, use_cross_attention: bool = True):
        super().__init__()
        # NOTE: modules are created in this order so that a given seed gives the same initial weights as the
        # experiments reported in the paper.
        self.time_mlp = nn.Sequential(SinusoidalTimeEmbedding(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU(),
                                      nn.Linear(time_dim, time_dim))
        self.time_proj = nn.Linear(time_dim, base_channels)
        self.in_conv = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)
        enc_channels = [base_channels * 2 ** i for i in range(depth)]
        self.enc_channels = enc_channels
        self.downs = nn.ModuleList()
        prev = base_channels
        for ch in enc_channels:
            self.downs.append(Down(prev, ch, heads, time_dim, use_cross_attention))
            prev = ch
        cb = enc_channels[-1]
        self.mid = ConvBlock(cb, cb, heads, time_dim)
        self.vae_bottleneck = AttnVAEBottleneck1D(cb, vae_latent_dim, vae_d_model, lstm_hidden, vae_lstm_layers, 4)
        self.bottleneck_skip_proj = nn.Conv1d(cb, cb, kernel_size=1)
        self.bottleneck_gate = nn.Parameter(torch.full((cb,), -4.0))
        self.ups = nn.ModuleList()
        cur = cb
        for i in reversed(range(depth)):
            out = enc_channels[i] // 2 if i > 0 else base_channels
            self.ups.append(Up(cur, enc_channels[i], out, heads, time_dim, use_cross_attention))
            cur = out
        self.eps_head = nn.Conv1d(base_channels, in_channels, kernel_size=3, padding=1)
        self.recon_head = nn.Conv1d(base_channels, in_channels, kernel_size=3, padding=1)
        self.lateral_convs = nn.ModuleList(nn.Conv1d(c, c, 1) for c in enc_channels)
        # FiLM from z into every up-block, zero-initialised (the network starts as a plain conditional U-Net)
        self.film = nn.ModuleList(nn.Conv1d(vae_latent_dim, 2 * up.upconv.out_channels, 1) for up in self.ups)
        for f in self.film:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def encode_clean(self, x0: torch.Tensor):
        """Clean path at diffusion step 0: per-level encoder features (shallow to deep) and the bottleneck features."""
        e0 = self.time_mlp(torch.zeros(len(x0), dtype=torch.long, device=x0.device))
        h = self.in_conv(x0) + self.time_proj(e0).unsqueeze(-1)
        feats = []
        for down in self.downs:
            f, h = down(h, e0)
            feats.append(f)
        return feats, self.mid(h, e0)

    def forward(self, xt: torch.Tensor, t: torch.Tensor, x0: torch.Tensor, sample_z: bool = True,
                z_override: torch.Tensor = None):
        """xt: noisy window [B, C, L]; t: diffusion steps [B]; x0: the clean window (encoded into z).
        z_override replaces z (e.g. for swap tests). Returns eps_pred, x_recon, mu, logvar, z."""
        _, hc = self.encode_clean(x0)
        t_emb = self.time_mlp(t)
        h = self.in_conv(xt) + self.time_proj(t_emb).unsqueeze(-1)
        skips = []
        for down in self.downs:
            s, h = down(h, t_emb)
            skips.append(s)
        h = self.mid(h, t_emb)
        bott = self.vae_bottleneck
        mu, logvar = bott.encode(hc)
        z = bott.reparameterize(mu, logvar) if sample_z else mu
        if z_override is not None:
            z = z_override
        h = bott.decode(z) + torch.sigmoid(self.bottleneck_gate).view(1, -1, 1) * self.bottleneck_skip_proj(h)
        for up, skip, lateral, film in zip(self.ups, reversed(skips), reversed(self.lateral_convs), self.film):
            h = up(h, lateral(skip) + skip, t_emb)
            g, b = film(F.interpolate(z, size=h.size(-1), mode="linear", align_corners=False)).chunk(2, dim=1)
            h = h * (1 + g) + b
        return {"eps_pred": self.eps_head(h), "x_recon": self.recon_head(h), "mu": mu, "logvar": logvar, "z": z}


def make_beta_schedule(schedule: str, T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, T)
    if schedule == "cosine":
        s = 0.008
        x = torch.linspace(0, T, T + 1)
        ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        return torch.clip(1 - ac[1:] / ac[:-1], 0.0001, 0.9999)
    raise ValueError(f"unknown beta schedule {schedule}")


class NoiseSchedule:
    """Forward diffusion q(x_t | x0) = N(sqrt(a_t) x0, (1 - a_t) I)."""

    def __init__(self, T: int, schedule: str = "cosine", beta_start: float = 1e-4, beta_end: float = 0.02):
        self.T = int(T)
        self.alphas_cumprod = torch.cumprod(1.0 - make_beta_schedule(schedule, self.T, float(beta_start), float(beta_end)), 0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.alphas_cumprod.to(x0.device)[t].view(-1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise


def build(cfg: dict, in_channels: int):
    m = cfg["model"]
    model = LCDiff(in_channels, base_channels=m["base_channels"], time_dim=m["time_dim"],
                   vae_latent_dim=m["latent_dim"], vae_d_model=m["vae_d_model"], vae_lstm_layers=m["vae_lstm_layers"],
                   lstm_hidden=m["lstm_hidden"], depth=m["depth"], heads=m["heads"],
                   use_cross_attention=m["use_cross_attention"])
    d = cfg["diffusion"]
    return model, NoiseSchedule(d["T"], d["schedule"], d["beta_start"], d["beta_end"])
