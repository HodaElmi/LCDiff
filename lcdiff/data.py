"""Datasets, preprocessing, windowing and window-to-step spreading.

Preprocessing (``python preprocess.py``):
  1. read the raw files; non-numeric cells -> NaN, forward/back filled;
  2. drop channels that are empty or constant on the training part (first 85 % of the normal series, in time order);
  3. z-score every channel with the mean and standard deviation of that training part;
  4. WaDI only: cap sensor glitches at [q_0.1 - w, q_99.9 + w], w = q_99.9 - q_0.1 (per channel, training part);
  5. min-max scale every channel to the range of the whole normal series (train + validation).
The model itself takes the last ``val_ratio`` (10 %) of the normal series as the held-out normal validation set.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

STD_FLOOR = 1e-6
SPLIT_FRAC = 0.15
CLIP_Q = (0.1, 99.9)


# ----------------------------------------------------------------------------------------------- raw readers
def read_swat(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    raw = df["Normal/Attack"]
    num = pd.to_numeric(raw, errors="coerce")
    if num.notna().all():
        labels = (num != 0).astype(np.uint8).to_numpy()
    else:
        labels = (raw.astype(str).str.replace(" ", "").str.lower() != "normal").astype(np.uint8).to_numpy()
    return df.drop(columns=["Normal/Attack", "Timestamp"], errors="ignore"), labels


def read_wadi(train_csv, test_csv):
    """WaDI.A2_19: 14 normal days + labelled attack file (one line before its header; label 1 normal, -1 attack)."""
    train = pd.read_csv(train_csv, low_memory=False)
    test = pd.read_csv(test_csv, skiprows=1, low_memory=False)
    for df in (train, test):
        df.columns = [c.strip() for c in df.columns]
    label = [c for c in test.columns if c.startswith("Attack LABLE")]
    if len(label) != 1:
        raise ValueError(f"WaDI test file: expected one label column, found {label}")
    test = test.dropna(subset=label)
    labels = (pd.to_numeric(test[label[0]]) == -1).astype(np.uint8).to_numpy()
    train, test = train.drop(columns=["Row", "Date", "Time"]), test.drop(columns=["Row", "Date", "Time"] + label)
    if list(train.columns) != list(test.columns):
        raise ValueError("WaDI train/test columns differ")
    return train, test, labels


def read_hai(raw_dir):
    """HAI 21.03: train1-3.csv and test1-5.csv, concatenated in file order."""
    def load(prefix):
        files = sorted(Path(raw_dir).glob(f"{prefix}[0-9].csv"))
        if not files:
            raise FileNotFoundError(f"no HAI {prefix}*.csv in {raw_dir}")
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    train, test = load("train"), load("test")
    labels = (test["attack"] != 0).astype(np.uint8).to_numpy()
    drop = [c for c in train.columns if c == "time" or c.startswith("attack")]
    train, test = train.drop(columns=drop), test.drop(columns=drop)
    if list(train.columns) != list(test.columns):
        raise ValueError("HAI train/test columns differ")
    return train, test, labels


def _clean(df):
    return df.apply(pd.to_numeric, errors="coerce").ffill().bfill().fillna(0.0)


def preprocess(train_df, test_df, labels, out_dir, clip=False):
    keep = [c for c in train_df.columns if train_df[c].notna().any()]
    train = _clean(train_df[keep]).to_numpy(np.float64)
    test = _clean(test_df[keep]).to_numpy(np.float64)
    n_fit = len(train) - int(round(SPLIT_FRAC * len(train)))
    fit = train[:n_fit]
    const = fit.std(0) < STD_FLOOR
    cols = [c for c, k in zip(keep, const) if not k]
    train, test, fit = train[:, ~const], test[:, ~const], fit[:, ~const]
    mean, std = fit.mean(0), np.maximum(fit.std(0), STD_FLOOR)
    z = lambda a: ((a - mean) / std).astype(np.float32)  # noqa: E731
    train, test = z(train), z(test)
    if clip:
        lo, hi = np.percentile(train[:n_fit], CLIP_Q, axis=0)
        w = hi - lo
        train = np.clip(train, lo - w, hi + w).astype(np.float32)
        test = np.clip(test, lo - w, hi + w).astype(np.float32)
    train, test = train.astype(np.float64), test.astype(np.float64)
    lo, hi = train.min(0), train.max(0)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.npy", ((train - lo) / (hi - lo + 1e-4)).astype(np.float32))
    np.save(out / "test.npy", ((test - lo) / (hi - lo + 1e-4)).astype(np.float32))
    np.save(out / "labels.npy", np.asarray(labels, dtype=np.uint8))
    meta = {"columns": cols, "channels": len(cols), "dropped_constant": [c for c, k in zip(keep, const) if k],
            "train_rows": len(train), "test_rows": len(test), "test_anomaly_ratio": float(np.mean(labels)), "clip": clip}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ----------------------------------------------------------------------------------------------- arrays
def load_arrays(data_dir):
    d = Path(data_dir)
    return np.load(d / "train.npy"), np.load(d / "test.npy"), np.load(d / "labels.npy").astype(int)


def split_normal(train: np.ndarray, val_ratio: float):
    """normal series -> (training part, held-out normal validation part), in time order"""
    n_val = int(val_ratio * len(train))
    return train[:len(train) - n_val], train[len(train) - n_val:]


def windows(x: np.ndarray, L: int, stride: int):
    """[T, C] -> windows [N, C, L] (float32) and their start indices"""
    starts = list(range(0, len(x) - L + 1, stride))
    return np.stack([x[s:s + L].T for s in starts]).astype(np.float32), np.array(starts)


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, L: int, stride: int):
        self.x, self.L = x, L
        self.starts = list(range(0, len(x) - L + 1, stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        return torch.from_numpy(self.x[s:s + self.L].astype(np.float32)).transpose(0, 1)


def spread(window_scores: np.ndarray, n: int, L: int, stride: int) -> np.ndarray:
    """window scores -> step scores: every step gets the mean over the windows that contain it"""
    ts, cnt = np.zeros(n), np.zeros(n)
    for i, s in enumerate(range(0, n - L + 1, stride)):
        ts[s:s + L] += window_scores[i]
        cnt[s:s + L] += 1
    cnt[cnt == 0] = 1
    return ts / cnt


def coverage(n: int, L: int, starts) -> np.ndarray:
    cover = np.zeros(n, bool)
    for s in starts:
        cover[s:s + L] = True
    return cover
