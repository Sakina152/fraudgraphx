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

## Results so far

Test set, 8 to 10 September. Thresholds are chosen on validation; XGBoost results are the mean ± standard deviation over 3 seeds.

| Model | Runs | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression | 1 | 0.014 | 0.034 | 0.018 | 0.247 |
| XGBoost | 3 | 0.070 ± 0.000 | 0.139 ± 0.001 | 0.118 ± 0.005 | 0.169 ± 0.007 |
| XGBoost + graph features | 3 | 0.415 ± 0.004 | 0.423 ± 0.011 | 0.402 ± 0.030 | 0.448 ± 0.014 |

Recall by laundering pattern, at the same thresholds ("None" is laundering without a pattern label):

| Model | Bipartite | Cycle | Fan-In | Fan-Out | Gather-Scatter | Random | Scatter-Gather | Stack | None |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.50 | 0.34 | 0.38 | 0.45 | 0.29 | 0.42 | 0.33 | 0.32 | 0.08 |
| XGBoost | 0.28 | 0.31 | 0.28 | 0.37 | 0.25 | 0.24 | 0.25 | 0.29 | 0.01 |
| XGBoost + graph features | 0.56 | 0.67 | 0.82 | 0.82 | 0.81 | 0.62 | 0.82 | 0.64 | 0.01 |

- **Graph structure is the main signal.** Adding recent activity of both accounts raises XGBoost's PR-AUC from 0.070 to 0.415. Random guessing scores 0.001.
- **Recall improves most on fan-in, fan-out and scatter-gather patterns** (0.25 to 0.37 without graph features, 0.81 to 0.82 with them).
- **Unlabelled laundering is almost never caught** (recall 0.01). These transactions are not part of a pattern, so there is little structure to find.
- **Scores drop from validation to test** (XGBoost + graph features: 0.54 to 0.42 PR-AUC), which suggests behaviour drifts even over a few days.

### From alerts to cases: ring detection

Flagged transactions are grouped into rings: sets of 3 or more accounts connected by flagged transactions ([src/rings.py](src/rings.py)). An investigator reviews a ring as one case. The minimum size of 3 was checked on validation data; test results for XGBoost + graph features, over 3 seeds:

| | Result |
|---|---|
| Flagged transactions per seed | 1,158 to 1,433 |
| Rings found per seed | 92 to 107, largest 20 to 23 accounts |
| Share of laundering among flagged transactions inside rings | 90% to 94% |
| Share of laundering among flagged transactions outside rings | 12% to 15% |
| Rings where most transactions are laundering | 85% to 92% |
| Top 20 rings (by total score) that are mostly laundering | 100% |
| Laundering attempts with at least half their transactions in rings | 58% to 62% |

Being part of a ring is a strong signal on its own: it separates near-certain alerts from weak ones, so investigators can start with the rings.

The GNNs (GraphSAGE and GINe, trained on Colab) are next. They use a custom sampler that only sees transactions before the one being scored, the same rule the graph features follow.

## Setup

Requires Python 3.10 or later. These commands are for Windows; on Linux or macOS, activate with `source .venv/bin/activate`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.download   # about 476 MB, no Kaggle account needed
python -m src.data       # clean, split and save as Parquet
python -m src.features   # about 1 minute
python -m src.baselines  # about 30 minutes on CPU
python -m src.report     # results tables
python -m src.rings      # ring detection on the test days
pytest
```

The GNNs need a GPU. Open [notebooks/02_train_gnn_colab.ipynb](notebooks/02_train_gnn_colab.ipynb) in Google Colab and run it. To run them locally instead, install `requirements-gnn.txt` and run `python -m src.gnn`.

## Status

- [x] Data pipeline, chronological split and data analysis
- [x] Tabular baselines, with and without graph features
- [ ] GNN models (GraphSAGE, GINe with edge features): code and tests done, training on Colab
- [x] Recall per laundering pattern and ring detection
- [ ] Explanations
- [ ] Interactive dashboard
