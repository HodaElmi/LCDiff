"""LCDiff: latent-conditioned diffusion for anomaly detection in multivariate industrial time series."""
from pathlib import Path

import yaml

__version__ = "1.0.0"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path, root=None):
    p = Path(path).expanduser()
    return p if p.is_absolute() or root is None else Path(root) / p
