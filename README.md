# LCDiff: Latent-Conditioned Diffusion for Anomaly Detection in Industrial Time Series

Official PyTorch implementation of **LCDiff**, an unsupervised anomaly detector for multivariate industrial time
series. LCDiff is a 1-D U-Net denoising diffusion model whose decoder is conditioned on a latent code of the clean
input window, learned by an attention-based variational bottleneck. Every window is scored from one denoising pass
at a fixed diffusion step, without iterative sampling.

## Model Diagram

<p align="center">
  <img src="assets/lcdiff_architecture.png" width="100%" alt="LCDiff architecture">
</p>
<p align="center"><em>The LCDiff architecture.</em></p>


<!-- **Network.** The U-Net encoder is applied twice with shared weights:

- the **clean path** encodes the clean window `x0` (diffusion step 0). Its bottleneck features go through an
  attention-based variational bottleneck (BiLSTM and multi-head self-attention) that outputs a Gaussian posterior
  `q(z | x0)` at every bottleneck position;
- the **noisy path** encodes `x_t` and keeps the usual encoder-to-decoder skip connections.

The latent code `z` enters the decoder at the bottleneck and conditions **every decoder level through feature-wise
modulation (FiLM)**. The decoder predicts both the noise `ε` and the clean window `x0`.

**Training.** `t ~ U{0, …, T-1}`, loss `β_eps·‖ε̂ − ε‖² + β_rec·‖x̂0 − x0‖² + β·KL(q(z|x0) ‖ p(z))`.
The KL term is **delayed**: it is switched on after 60 % of the epochs, once the decoder has learned to use the code.
At that point the prior `p(z)` is fixed to the moments of the aggregate posterior of the training windows, the KL
weight `β` is set once from a loss ratio, and free bits keep weak latent units out of the KL gradient. After the
denoiser, a small **skip-free feature decoder** is trained on its frozen clean-path encoder.

**Scoring.** One pass at `t = T/2` gives three scores per window, each standardised on normal validation data:

| score | what it measures |
|---|---|
| `P`  | reconstruction error, standardised per channel, mean of the `k` largest channels |
| `BG` | Mahalanobis distance of the per-channel residuals across channels (covariance of normal operation) |
| `Q`  | feature error of the skip-free decoder (per-level cosine distance) |

The anomaly score is a weighted sum of `P`, `Q` and `BG`. Window scores are spread to time steps by averaging over
the windows that cover each step.

**Evaluation protocol.** Each test series is split in time into a labelled **tuning part** and a disjoint
**evaluation part**. Tuning labels are used for two choices only: `k` and the fusion weights. With fewer than five
tuning attacks nothing is tuned (`k` = all channels, score `P` only). The **threshold uses no labels**: it is the
99th percentile of the score on normal validation data. Every reported number comes from the evaluation part; the
primary metric is an **event-weighted AUPRC without point adjustment**, in which every attack carries the same weight. -->

## Results

Evaluation parts, mean over training seeds 0, 1, 2, no point adjustment.

| Dataset | event-weighted AUPRC | AUPRC | F1 (label-free threshold) | normal steps alarmed | best F1 |
|---|---|---|---|---|---|
| HAI 21.03 | **0.756** | 0.726 | 0.231 | 12.5 % | 0.753 |
| SWaT | **0.443** | 0.473 | 0.111 | 88.2 % | 0.559 |
| WaDI | **0.377** | 0.457 | 0.092 | 92.0 % | 0.536 |

The label-free threshold raises many false alarms when normal operation drifts (SWaT and WaDI), which is why F1 at
that threshold is low although the ranking (AUPRC) is good. See the paper for the comparison with classical and deep
baselines run under the same protocol.

## Installation

```bash
git clone https://github.com/HodaElmi/LCDiff.git
cd LCDiff
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.2.2, NumPy 1.26, pandas 2.3 and scikit-learn 1.7 on CPU.

## Data

| Dataset | Source | Channels used | Normal / test steps | Anomaly ratio |
|---|---|---|---|---|
| HAI 21.03 | [icsdataset/hai](https://github.com/icsdataset/hai) | 57 | 921,603 / 402,005 | 2.2 % |
| SWaT (Dec 2015) | [iTrust, SUTD](https://itrust.sutd.edu.sg/itrust-labs_datasets/) (on request) | 40 | 495,000 / 449,919 | 12.1 % |
| WaDI (A2_19) | [iTrust, SUTD](https://itrust.sutd.edu.sg/itrust-labs_datasets/) (on request) | 93 | 784,571 / 172,803 | 5.8 % |

Channels that are constant on the normal training data are removed. Then run:

```bash
python preprocess.py hai  --raw /path/to/hai-21.03                     # folder with train1-3.csv, test1-5.csv
python preprocess.py swat --raw /path/to/swat_normal.csv /path/to/swat_attack.csv
python preprocess.py wadi --raw /path/to/WADI_14days_new.csv /path/to/WADI_attackdataLABLE.csv
```

This writes `data/<dataset>/{train,test,labels}.npy` and `meta.json`. 
<!-- Each channel is z-scored with the statistics
of the first 85 % of the normal series and then min-max scaled to the range of the normal series; on WaDI, sensor
glitches are capped at the 0.1 / 99.9 % quantiles of the normal data widened by one quantile range. -->

## Usage

Train (denoiser, then the feature decoder):

```bash
python train.py --config configs/hai.yaml --seed 0            # -> runs/hai_s0/
```

Score the test set and evaluate under the protocol:

```bash
python evaluate.py --config configs/hai.yaml --runs runs/hai_s0 runs/hai_s1 runs/hai_s2
```

`evaluate.py` caches the window features in `runs/<run>/scores.npz` and writes `runs/<run>/result.json` with the
chosen `k` and fusion weights, the threshold, the metrics on the evaluation part, the score of each component, and
two checks of latent use (swap ratio: reconstruction error with another window's code divided by the error with
the window's own code; and the number of active latent units).

All three datasets and seeds:

```bash
bash scripts/reproduce.sh
```
<!-- 
Training runs on a CPU. On an Apple M2 Pro one run takes between 2 and 13 hours, depending on the dataset. PyTorch 2.2's
MPS backend gave wrong gradients for this model in our tests, so `--device cpu` is the default. -->

<!-- ## Configuration

`configs/<dataset>.yaml` holds all settings. The training schedule of the latent bottleneck (`kl_start_epoch` at
60 % of the epochs, `free_bits`, `eta`), the scoring step, the feature decoder and the protocol are the same on every
dataset. The window length, network size, learning rate, task-loss weights and strides are set per dataset. -->

## Repository structure

```
LCDiff/
├── configs/            # hai.yaml, swat.yaml, wadi.yaml
├── lcdiff/
│   ├── model.py        # U-Net with clean-path encoder, variational bottleneck and FiLM conditioning
│   ├── train.py        # staged-KL training, moment-matched prior, EMA
│   ├── decoder.py      # skip-free feature decoder
│   ├── scores.py       # window features and the P, BG and Q scores
│   ├── protocol.py     # split, event-weighted AUPRC, selection of k and fusion weights, metrics, bootstrap
│   └── data.py         # raw readers, preprocessing, windowing
├── scripts/reproduce.sh
├── preprocess.py
├── train.py
├── evaluate.py
└── requirements.txt
```

## Citation

```bibtex
@article{elmi2026lcdiff,
  title   = {Learning Latent Representations with Diffusion Models for Anomaly Detection in Industrial Time Series},
  author  = {Elmi, Hoda and Maleki, Sepehr},
  journal = {Applied Intelligence},
  note    = {Under review},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
