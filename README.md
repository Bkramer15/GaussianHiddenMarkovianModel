# Gaussian Hidden Markov Models for Wallet Behavior

Unsupervised sequence models that infer hidden behavioral states of cryptocurrency wallets and identify behaviors associated with elevated illicit-activity risk.

## Research Question

Can a Gaussian Hidden Markov Model (GHMM) infer the hidden *current state* of a wallet, and do those states align with patterns of illicit activity?

## Approach

The project is built in two stages:

| Stage | Sequence | Features | Purpose |
|---|---|---|---|
| **1. Money-flow model** | Paths of funds moving between wallets | Wallet-level lifetime features | Identify behavioral roles along money flows |
| **2. Time-step model** | Each wallet's activity across time periods | Per-period activity features | Infer how a wallet's behavior changes over time |

Labels are used **only for validation**, never as model inputs. The models discover states unsupervised.

## Validation

- Out-of-sample testing on later time periods
- Sampling-bias checks
- Ablation against a Gaussian Mixture Model (same emissions, no sequence) to measure what the sequence structure adds
- Illicit rates per state compared against baseline

## Key Findings

- **Stage 1:** a behavioral role showed roughly **2× the baseline illicit rate** on held-out data, but states were static (effectively clustering).
- **Stage 2:** with per-period features, **~67% of wallets changed state** over time (vs 0% in stage 1). An accumulation-type behavior carried elevated risk (~1.8× baseline).
- Behavior was **episodic rather than sequential**: no ordered accumulation → layering → cash-out pipeline appeared among persistent wallets.

## Project Structure

```
Backend/
├── GHMM.py                         # Stage 1: money-flow model
├── edgelist_test.py                # Builds the per-period wallet panel
├── ghmm_timestep.py                # Stage 2: time-step model
├── validation.py                   # Out-of-sample and ablation checks
├── DataVisualization.py            # Stage 1 charts
└── DataVisualization_TimeStep.py   # Stage 2 charts
```

## Data

Uses the public [Elliptic++ dataset](https://github.com/git-disl/EllipticPlusPlus). Data files are **not included** due to size. Download them and place them in `Backend/Data/`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy scikit-learn hmmlearn seaborn matplotlib openpyxl joblib
```

## Limitations

- Labels are wallet-level (illicit/licit/unknown), with no definitive truth for behavioral stages
- Time steps are scarce(around 2 weeks), and per-wallet amounts are estimated
- Stage 2 covers only wallets active across multiple periods
- Illicit samples per state are small; risk results are directional

## Next Steps

- Exact transaction timestamps for finer-grained sequences
- Validation on synthetic data with known laundering patterns
- Bootstrap confidence intervals and per-class transition analysis

---
