"""Score the test set with trained LCDiff runs and evaluate them under the labelled-split protocol.

  python evaluate.py --config configs/hai.yaml --runs runs/hai_s0 runs/hai_s1 runs/hai_s2

Per run: window features (cached in <run>/scores.npz), the k of the P score and the fusion weights chosen on the
tuning part, the label-free threshold, and the metrics on the evaluation part. Writes <run>/result.json and, for
several runs, prints the seed mean.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lcdiff import load_config
from lcdiff import protocol as Pr
from lcdiff.data import coverage, load_arrays, split_normal, spread
from lcdiff.decoder import load_decoder
from lcdiff.scores import components, fuse, latent_usage, score_P, window_features
from lcdiff.train import load_model


def features(run, cfg, tr, te):
    f = Path(run) / "scores.npz"
    L, sc = int(cfg["window"]), cfg["score"]
    st_te = np.arange(0, len(te) - L + 1, sc["stride"])
    if f.exists():
        z = np.load(f)
        return {k[3:]: z[k] for k in z.files if k.startswith("te_")}, {k[3:]: z[k] for k in z.files if k.startswith("va_")}, st_te
    model, sched, _ = load_model(run)
    dec, lens = load_decoder(run) if (Path(run) / "decoder.pt").exists() else (None, None)
    trn, val = split_normal(tr, cfg["val_ratio"])
    st_va = np.arange(0, len(val) - L + 1, sc["val_stride"])
    va = window_features(model, sched, val, L, st_va, dec, lens, sc["t_ratio"])
    tef = window_features(model, sched, te, L, st_te, dec, lens, sc["t_ratio"])
    np.savez(f, **{f"te_{k}": v for k, v in tef.items()}, **{f"va_{k}": v for k, v in va.items()})
    return tef, va, st_te


def evaluate_run(run, cfg, tr, te, y):
    L, pc, sc = int(cfg["window"]), cfg["protocol"], cfg["score"]
    tef, va, st = features(run, cfg, tr, te)
    n = len(te)
    cover = coverage(n, L, st)
    tune, ev, cut = Pr.split(y, cover, pc["split_frac"], pc["eval_part"])
    _, n_tune = Pr.event_weights(y, tune)
    steps = lambda w: spread(w, n, L, sc["stride"])  # noqa: E731
    C = tef["e2"].shape[1]
    res = {"run": str(run), "cut": int(cut), "eval_part": pc["eval_part"], "n_tuning_attacks": n_tune}
    if n_tune < pc["min_tune_attacks"]:
        k, w = C, (1.0, 0.0, 0.0)
        res["selection"] = f"defaults: {n_tune} < {pc['min_tune_attacks']} tuning attacks"
    else:
        k, res["k_tuning_ev_auprc"] = Pr.choose_k(y, tune, lambda kk: steps(score_P(tef, va, kk)[0]), C)
        c = components(tef, va, k)
        allowed = tuple(c)
        w, cv = Pr.choose_weights(y, tune, {name: steps(v[0]) for name, v in c.items()}, allowed)
        res["selection"] = "tuned on the tuning part"
        res["fusion_cv"] = {str(g): v for g, v in cv.items()}
    c = components(tef, va, k)
    s_te, s_va = fuse(c, w)
    tau = float(np.percentile(s_va, pc["threshold_percentile"]))
    s = steps(s_te)
    res.update(k=int(k), channels=int(C), weights_P_Q_BG=list(w), threshold=tau, metrics=Pr.metrics(y, s, ev, tau),
               components={name: Pr.ev_auprc(y, steps(v[0]), ev) for name, v in c.items()})
    model, sched, _ = load_model(run)
    res["latent_usage"] = latent_usage(model, sched, split_normal(tr, cfg["val_ratio"])[1], L, t_ratio=sc["t_ratio"])
    (Path(run) / "result.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    tr, te, y = load_arrays(a.data_dir or cfg["data_dir"])
    rows = []
    for run in a.runs:
        r = evaluate_run(run, cfg, tr, te, y)
        m = r["metrics"]
        print(f"{run}: k = {r['k']}, weights (P, Q, BG) = {r['weights_P_Q_BG']} ({r['selection']})")
        print(f"  ev-AUPRC {m['ev_auprc']:.3f} | AUPRC {m['auprc']:.3f} | F1 {m['f1']:.3f} "
              f"(normal alarm rate {m['normal_alarm_rate']:.3f}) | best F1 {m['best_f1']:.3f} | PA-F1 {m['pa_f1']:.3f}")
        rows.append(m)
    if len(rows) > 1:
        print("seed mean: " + " | ".join(f"{k} {np.mean([r[k] for r in rows]):.3f}"
                                         for k in ("ev_auprc", "auprc", "f1", "normal_alarm_rate", "best_f1", "pa_f1")))


if __name__ == "__main__":
    main()
