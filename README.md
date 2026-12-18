# FraudGraphX

Detecting money-laundering transactions and the account rings behind them with graph neural networks.

**[Live dashboard](https://fraudgraphx.streamlit.app/)**: model comparison, ranked laundering rings as interactive networks, and why each transaction was flagged.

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

## Architecture

```mermaid
flowchart TD
    raw[("IBM AML HI-Small<br/>5.08M transactions")] --> data["<b>Prepare</b><br/><i>src/data.py</i><br/>clean, drop the last days,<br/>split by time 60 / 20 / 20"]

    data --> feats["<b>Graph features</b><br/><i>src/features.py</i><br/>each account's activity<br/>in the past 24 h and 72 h"]
    data --> sampler["<b>Neighbour sampler</b><br/><i>src/sampler.py</i><br/>2 hops of earlier<br/>transactions only"]

    feats --> tab["<b>Tabular models</b><br/><i>src/baselines.py</i><br/>logistic regression, XGBoost,<br/>XGBoost + graph features"]
    sampler --> gnn["<b>Graph neural networks</b><br/><i>src/gnn.py</i><br/>GraphSAGE, GINe, GINe + graph features<br/>(GPU, Google Colab)"]
    feats -. "GINe + graph features" .-> gnn

    tab --> blend["<b>Blend</b><br/><i>src/ensemble.py</i><br/>XGBoost + graph features<br/>with GINe"]
    gnn --> blend

    blend --> rings["<b>Rings</b><br/><i>src/rings.py</i><br/>flagged payments linking<br/>3 or more accounts"]
    rings --> explain["<b>Explanations</b><br/><i>src/explain.py</i><br/>SHAP for XGBoost,<br/>neighbour removal for GINe"]

    rings --> bundle["<b>Dashboard bundle</b><br/><i>app/export.py</i><br/>0.15 MB of results"]
    explain --> bundle
    bundle --> app(["<b>Streamlit dashboard</b><br/>app/streamlit_app.py"])
```

Design choices behind the flow:

- **Nothing looks ahead.** Graph features use only earlier transactions, and the sampler gives each GNN only transactions made before the one it scores. Without this, scores would be inflated by information a bank would not yet have.
- **Split by time, not at random.** Models train on the first days and are tested on the last, as they would be used.
- **Every model is scored on the same split** and evaluated by the same code (src/evaluate.py), over 3 seeds, so the comparison is fair.
- **Heavy steps run once.** Training writes scores and results to files; rings, explanations and the dashboard read those files instead of retraining. The dashboard needs only its small bundle, not the 5 million transactions.

## Results

Test set, 8 to 10 September. Every model sees only transactions before the one it scores. Thresholds are chosen on validation, and results are the mean ± standard deviation over 3 seeds.

| Model | Runs | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression | 1 | 0.014 | 0.034 | 0.018 | 0.247 |
| XGBoost | 3 | 0.070 ± 0.000 | 0.139 ± 0.001 | 0.118 ± 0.005 | 0.169 ± 0.007 |
| XGBoost + graph features | 3 | 0.415 ± 0.004 | 0.423 ± 0.011 | 0.402 ± 0.030 | 0.448 ± 0.014 |
| GraphSAGE | 3 | 0.160 ± 0.015 | 0.243 ± 0.007 | 0.216 ± 0.004 | 0.279 ± 0.021 |
| GINe | 3 | 0.376 ± 0.017 | 0.415 ± 0.013 | 0.468 ± 0.010 | 0.373 ± 0.014 |
| GINe + graph features | 3 | 0.341 ± 0.049 | 0.368 ± 0.051 | 0.357 ± 0.086 | 0.386 ± 0.010 |
| Blend: XGBoost + graph features and GINe | 3 | 0.479 ± 0.005 | 0.494 ± 0.023 | 0.523 ± 0.062 | 0.471 ± 0.009 |

Random guessing scores 0.001 PR-AUC, the share of laundering.

- **Graph structure is the main signal.** Adding the recent activity of both accounts raises XGBoost's PR-AUC from 0.070 to 0.415.
- **GINe learns most of it on its own.** From raw past transactions, with no hand-made features, it reaches 0.376 and the highest precision of the single models. GraphSAGE, which sees who is connected but not the transaction details, reaches only 0.160.
- **Adding hand-made features to GINe did not help** (0.341, and unstable across seeds). It stopped improving after about 20 epochs, earlier than plain GINe.
- **The two best models make different mistakes.** In their top 1,000 validation alerts, each catches 80 to 130 laundering transactions the other misses. A blend of their scores (weight chosen on validation: 80 to 90% XGBoost) is the best model, at **0.479 PR-AUC**.

Recall by laundering pattern ("None" is laundering without a pattern label):

| Model | Bipartite | Cycle | Fan-In | Fan-Out | Gather-Scatter | Random | Scatter-Gather | Stack | None |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.50 | 0.34 | 0.38 | 0.45 | 0.29 | 0.42 | 0.33 | 0.32 | 0.08 |
| XGBoost | 0.28 | 0.31 | 0.28 | 0.37 | 0.25 | 0.24 | 0.25 | 0.29 | 0.01 |
| XGBoost + graph features | 0.56 | 0.67 | 0.82 | 0.82 | 0.81 | 0.62 | 0.82 | 0.64 | 0.01 |
| GraphSAGE | 0.28 | 0.45 | 0.46 | 0.54 | 0.48 | 0.38 | 0.52 | 0.37 | 0.03 |
| GINe | 0.42 | 0.52 | 0.62 | 0.71 | 0.77 | 0.48 | 0.74 | 0.40 | 0.01 |
| GINe + graph features | 0.42 | 0.59 | 0.58 | 0.68 | 0.76 | 0.44 | 0.80 | 0.41 | 0.03 |
| Blend: XGBoost + graph features and GINe | 0.60 | 0.72 | 0.81 | 0.85 | 0.83 | 0.68 | 0.87 | 0.69 | 0.02 |

Unlabelled laundering is almost never caught (recall 0.02 or less): these transactions are not part of a pattern, so there is little structure to find. Scores also drop from validation to test (blend: about 0.56 to 0.48), which suggests behaviour drifts even over a few days.

### From alerts to cases: ring detection

Flagged transactions are grouped into rings: sets of 3 or more accounts connected by flagged transactions ([src/rings.py](src/rings.py)). An investigator reviews a ring as one case. The minimum size of 3 was chosen on validation data. Test results, range over 3 seeds:

| | XGBoost + graph features | GINe | Blend |
|---|---|---|---|
| Flagged transactions | 1,158 to 1,433 | 896 to 934 | 890 to 1,146 |
| Rings | 92 to 107 | 91 to 100 | 93 to 105 |
| Laundering share of flagged transactions inside rings | 90% to 94% | 79% to 85% | **92% to 96%** |
| Laundering share of flagged transactions outside rings | 12% to 15% | 20% to 23% | 18% to 27% |
| Rings where most transactions are laundering | 85% to 92% | 68% to 79% | **90% to 96%** |
| Top 20 rings that are mostly laundering | 100% | 100% | 100% |
| Laundering attempts with at least half their transactions in rings | 58% to 62% | 49% | 61% to 65% |

Being part of a ring is a strong signal on its own: it separates near-certain alerts from weak ones, so investigators can start with the rings.

### Why was a transaction flagged?

For each of the 451 transactions in the blend's rings (seed 0), [src/explain.py](src/explain.py) gives two explanations:

- **XGBoost:** SHAP contributions per feature. The explained model is retrained and checked to reproduce the saved scores exactly.
- **GINe:** which earlier transactions mattered most. Each first-hop neighbour is removed in turn, with everything sampled beneath it, and the drop in the score is measured.

What they show:

- **Payment format (ACH) is the top XGBoost feature for 448 of 451 ring transactions.** The model leans on the simulator's ACH shortcut. That is a real limitation: on real data, launderers would not all use one format.
- **The structural features come next:** `pair_count` (usually 0, a first payment between two accounts) is in the top 5 for 93% of ring transactions, and the time since the receiver was last paid for 62%.
- **GINe follows the money upstream.** The past transaction that matters most to GINe is itself laundering in 66% of cases, against 0.1% of all transactions.

## Dashboard

[app/streamlit_app.py](app/streamlit_app.py) shows the model comparison, the ranked rings with an interactive network for each, and the explanations for each ring transaction. Ground-truth labels appear only in clearly marked evaluation sections. It reads only a small bundle in `app/data/` (0.15 MB), built by `python -m app.export`. On every push, a GitHub Actions workflow installs only the dashboard's requirements and runs its tests, so a missing dependency fails there instead of on the live site.

```
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py
```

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
python -m src.ensemble   # blend, after the GNN results are in place
python -m src.rings --model ensemble   # ring detection on the test days
python -m src.explain    # explanations, about 6 minutes
python -m app.export     # dashboard bundle
pytest
```

The GNNs need a GPU. Open [notebooks/02_train_gnn_colab.ipynb](notebooks/02_train_gnn_colab.ipynb) in Google Colab and run it (about 1.5 hours on a T4 GPU), then extract `gnn_results.zip` into the project folder. To run them locally instead, install `requirements-gnn.txt` and run `python -m src.gnn`.
