"""Evaluation protocol.

* Split: the test series is cut in time at 40 % of its length, moved to the end of an attack if the point falls
  inside one. One side is the labelled tuning part, the other the evaluation part; every reported number comes
  from the evaluation part.
* Tuning (labels of the tuning part only; skipped when it holds fewer than 5 attacks, which then uses k = all
  channels and the P score alone):
    - k of the P score: the largest k on the grid whose tuning event-weighted AUPRC is within 0.005 of the best;
    - fusion weights (a, b, c) of (P, Q, BG) on a grid of quarters, chosen by 2-fold cross-validation over the
      tuning attacks (folds alternate attacks); ties go to fewer components, then the larger P weight.
* Threshold (no labels): the 99th percentile of the fused score on the normal validation windows.
* Primary metric: event-weighted AUPRC without point adjustment, in which every attack carries the same total weight.
"""
import itertools
import math

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

GRID = [(a / 4, b / 4, (4 - a - b) / 4) for a, b in itertools.product(range(5), range(5)) if a + b <= 4]
MIN_TUNE_ATTACKS = 5


def segments(y):
    d = np.diff(np.r_[0, y.astype(int), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def split(y, cover, frac=0.4, eval_part="after"):
    """boolean (tune, eval) masks over test steps covered by a window"""
    n = len(y)
    sa, ea = segments(y)
    p = int(frac * n)
    inside = [e for s, e in zip(sa, ea) if s <= p < e]
    cut = inside[0] if inside else p
    before = np.arange(n) < cut
    tune, ev = (before, ~before) if eval_part == "after" else (~before, before)
    return tune & cover, ev & cover, cut


def event_weights(y, mask):
    """attack j's steps inside mask get weight (n_pos / n_attacks) / len_j; normal steps weight 1"""
    sa, ea = segments(y)
    w = np.ones(len(y))
    lens = [(s, e, int(mask[s:e].sum())) for s, e in zip(sa, ea)]
    lens = [(s, e, l) for s, e, l in lens if l > 0]
    npos = sum(l for *_, l in lens)
    for s, e, l in lens:
        w[s:e] = npos / len(lens) / l
    return w, len(lens)


def ev_auprc(y, s, mask):
    w, _ = event_weights(y, mask)
    return float(average_precision_score(y[mask], s[mask], sample_weight=w[mask]))


def attack_blocks(y, mask):
    """indices of mask split after every attack: each block = the normal steps before an attack + the attack"""
    idx = np.flatnonzero(mask)
    _, ea = segments(y)
    cuts = [e for e in ea if mask[e - 1]]
    return [b for b in np.split(idx, np.searchsorted(idx, cuts)[:-1]) if len(b)]


def _sel_mask(n, sel):
    m = np.zeros(n, bool)
    m[sel] = True
    return m


def k_grid(C):
    return sorted({1, 2, 3, 5, math.ceil(0.1 * C), math.ceil(0.25 * C), math.ceil(0.5 * C), C})


def choose_k(y, tune, step_score_of_k, C, tol=0.005):
    aps = {k: ev_auprc(y, step_score_of_k(k), tune) for k in k_grid(C)}
    best = max(aps.values())
    return max(k for k, v in aps.items() if v >= best - tol), aps


def choose_weights(y, tune, steps, allowed=("P", "Q", "BG")):
    """steps: {name: step score}; 2-fold CV over the tuning attacks"""
    grid = [g for g in GRID if all(x == 0 or k in allowed for k, x in zip(("P", "Q", "BG"), g))]
    blocks = attack_blocks(y, tune)
    folds = [_sel_mask(len(y), np.concatenate(blocks[k::2])) for k in (0, 1)]

    def comb(g):
        return sum(x * steps[k] for k, x in zip(("P", "Q", "BG"), g) if x)
    cv = {g: float(np.mean([ev_auprc(y, comb(g), f) for f in folds])) for g in grid}
    best = max(grid, key=lambda g: (round(cv[g], 6), -sum(x > 0 for x in g), g[0]))
    return best, cv


def f1(y, a):
    tp = int((a & (y == 1)).sum())
    p, r = tp / max(int(a.sum()), 1), tp / max(int(y.sum()), 1)
    return 2 * p * r / (p + r) if p + r else 0.0


def metrics(y, s, ev, tau):
    """metrics on the evaluation part; tau = label-free threshold"""
    yy, ss = y[ev], s[ev]
    pr, rc, _ = precision_recall_curve(yy, ss)
    alarm = ss > tau
    sa, ea = segments(yy)
    pa = alarm.copy()
    for a, b in zip(sa, ea):
        if pa[a:b].any():
            pa[a:b] = True
    return {"ev_auprc": ev_auprc(y, s, ev), "auprc": float(average_precision_score(yy, ss)),
            "f1": f1(yy, alarm), "precision": float((alarm & (yy == 1)).sum() / max(alarm.sum(), 1)),
            "recall": float((alarm & (yy == 1)).sum() / max(yy.sum(), 1)),
            "normal_alarm_rate": float(alarm[yy == 0].mean()),
            "best_f1": float(np.nanmax(2 * pr * rc / np.maximum(pr + rc, 1e-12))), "pa_f1": f1(yy, pa),
            "n_eval_attacks": len(sa), "base_rate": float(yy.mean())}


def _ev_auprc_resampled(y, s, sel):
    """event-weighted AUPRC on a resampled index list (each resampled copy of an attack is its own event)"""
    ys = y[sel]
    sa, ea = segments(ys)
    w = np.ones(len(sel))
    for a, b in zip(sa, ea):
        w[a:b] = ys.sum() / len(sa) / (b - a)
    return float(average_precision_score(ys, s[sel], sample_weight=w))


def block_bootstrap_ci(y, ev, s_a, s_b, n_boot=1000, seed=0):
    """paired block bootstrap over evaluation attacks: mean and 95 % CI of ev-AUPRC(s_a) - ev-AUPRC(s_b)"""
    blocks = attack_blocks(y, ev)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        sel = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        if y[sel].min() == y[sel].max():
            continue
        d.append(_ev_auprc_resampled(y, s_a, sel) - _ev_auprc_resampled(y, s_b, sel))
    return float(np.mean(d)), [float(v) for v in np.percentile(d, [2.5, 97.5])]
