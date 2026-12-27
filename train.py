"""Train LCDiff (denoiser, then the skip-free feature decoder on its frozen encoder).

  python train.py --config configs/hai.yaml --seed 0            -> runs/hai_s0/{model.pt, decoder.pt, history.json}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lcdiff import load_config
from lcdiff.data import split_normal
from lcdiff.decoder import train_decoder
from lcdiff.train import load_model, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default=None, help="overrides data_dir of the config")
    ap.add_argument("--out", default=None, help="run folder (default runs/<dataset>_s<seed>)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    data_dir = Path(a.data_dir or cfg["data_dir"])
    out = Path(a.out or f"runs/{cfg['dataset']}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    print(f"== training the denoiser ({cfg['train']['epochs']} epochs, KL from epoch {cfg['train']['kl_start_epoch'] + 1})")
    train(cfg, data_dir, out, seed=a.seed, device=a.device)

    print("== training the skip-free feature decoder")
    model, _, _ = load_model(out)
    trn, _ = split_normal(np.load(data_dir / "train.npy"), cfg["val_ratio"])
    d = cfg["decoder"]
    train_decoder(model, trn, int(cfg["window"]), cfg["train"]["stride"], seed=a.seed, epochs=d["epochs"], lr=d["lr"],
                  batch=d["batch_size"], out_dir=out)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
