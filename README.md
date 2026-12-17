# FraudGraphX

Detecting money-laundering transactions and the account rings behind them with graph neural networks.

## Problem

Most fraud models score each transaction on its own. Laundering is usually spread across many accounts (fan-outs, cycles, scatter-gather chains), so individual transactions can look normal while the structure does not.

This project asks a specific question: **how much does graph structure add over a strong tabular model?** It compares gradient boosting, gradient boosting with hand-made graph features, and graph neural networks on the same chronological split.

## Data

[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), variant HI-Small. It is synthetic, with about 5.08 million transactions between 515,000 accounts, and 0.1% are laundering.

Findings from the [data analysis](notebooks/01_data_understanding.ipynb) that shape the evaluation:

- **The end of the simulation leaks the label.** After 10 September only 1,108 transactions remain, and 59% are laundering. A time-based split would put them all in the test set, so they are removed. Scores here are therefore not directly comparable with work that keeps them.
- **Accuracy is meaningless.** Flagging nothing scores 99.9%. The metrics are PR-AUC and F1 on the laundering class.
- **Payment format is a strong shortcut.** ACH carries 85% of laundering, so models are compared against a tabular baseline that sees it.

| Split | Period (Sept 2022) | Transactions | Laundering |
|---|---|---|---|
| Train | 1 to 6 | 3,046,186 | 2,296 (0.075%) |
| Validation | 6 to 8 | 1,015,300 | 1,083 (0.107%) |
| Test | 8 to 10 | 1,015,751 | 1,143 (0.113%) |

## Setup

Requires Python 3.10 or later. These commands are for Windows; on Linux or macOS, activate with `source .venv/bin/activate`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.download   # about 476 MB, no Kaggle account needed
python -m src.data       # clean, split and save as Parquet
pytest
```

## Status

- [x] Data pipeline, chronological split and data analysis
- [ ] Tabular baselines, with and without graph features
- [ ] GNN models (GraphSAGE, GINe with edge features)
- [ ] Recall per laundering pattern, ring detection and explanations
- [ ] Interactive dashboard
