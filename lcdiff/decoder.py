"""Skip-free feature decoder (third score component).

After the denoiser is trained, its clean-path encoder is frozen. A small decoder without skip connections rebuilds
the encoder's per-level features from the deepest (bottleneck) features through a narrow 1x1 bottleneck. Its
error, the per-level cosine distance between rebuilt and true features, is the decoder score of a window.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureDecoder(nn.Module):
    def __init__(self, chans):   # encoder channels per level, shallow to deep
        super().__init__()
        cb = chans[-1]
        self.bott = nn.Sequential(nn.Conv1d(cb, cb // 4, 1), nn.SiLU(), nn.Conv1d(cb // 4, cb, 1))
        self.blocks, self.heads = nn.ModuleList(), nn.ModuleList()
        cin = cb
        for c in reversed(chans):
            self.blocks.append(nn.ModuleDict({
                "up": nn.ConvTranspose1d(cin, c, 2, stride=2),
                "conv": nn.Sequential(nn.Conv1d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.SiLU(),
                                      nn.Conv1d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.SiLU())}))
            self.heads.append(nn.Conv1d(c, c, 1))
            cin = c

    def forward(self, hc, lengths):   # lengths shallow to deep; returns predictions shallow to deep
        h, out = self.bott(hc), []
        for blk, head, n in zip(self.blocks, self.heads, reversed(lengths)):
            h = blk["up"](h)
            h = F.pad(h, (0, n - h.size(-1))) if h.size(-1) < n else h[..., :n]
            h = head(blk["conv"](h))
            out.append(h)
        return out[::-1]


def feature_distance(pred, feats):
    """[B, levels]: mean over positions of 1 - cosine similarity across channels"""
    return torch.stack([(1 - F.cosine_similarity(p, f, dim=1)).mean(-1) for p, f in zip(pred, feats)], -1)


def _batch(x, L, starts):
    return torch.from_numpy(np.stack([x[s:s + L].T for s in starts]).astype(np.float32))


def train_decoder(model, trn: np.ndarray, L: int, stride: int, seed: int, epochs: int = 20, lr: float = 1e-3,
                  batch: int = 256, out_dir=None, log=print):
    """trains on the denoiser's own training windows; the denoiser stays frozen"""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    starts = np.arange(0, len(trn) - L + 1, stride)
    with torch.no_grad():
        f0, _ = model.encode_clean(_batch(trn, L, starts[:2]))
    chans, lens = [f.size(1) for f in f0], [f.size(-1) for f in f0]
    torch.manual_seed(seed)
    dec = FeatureDecoder(chans)
    opt = torch.optim.Adam(dec.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        tot, n = 0.0, 0
        for idx in torch.randperm(len(starts), generator=g).split(batch):
            with torch.no_grad():
                feats, hc = model.encode_clean(_batch(trn, L, starts[idx.numpy()]))
            loss = feature_distance(dec(hc, lens), feats).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + float(loss) * len(idx), n + len(idx)
        hist.append({"epoch": ep + 1, "decoder_loss": tot / n})
        log(json.dumps(hist[-1]))
    if out_dir is not None:
        torch.save({"state": dec.state_dict(), "chans": chans, "lens": lens}, Path(out_dir) / "decoder.pt")
    return dec, lens


def load_decoder(run_dir):
    ck = torch.load(Path(run_dir) / "decoder.pt", map_location="cpu", weights_only=False)
    dec = FeatureDecoder(ck["chans"])
    dec.load_state_dict(ck["state"])
    dec.eval()
    return dec, ck["lens"]
