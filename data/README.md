# Data

Raw and processed files are not committed. To fetch the raw files (about 476 MB, no Kaggle account needed):

```
python -m src.download
```

| File | Contents |
|---|---|
| `raw/HI-Small_Trans.csv` | 5,078,345 transactions, each labelled as laundering or not |
| `raw/HI-Small_Patterns.txt` | 370 labelled laundering attempts, grouped by pattern type (cycle, fan-in, fan-out, ...) |

**Source:** [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), variant HI-Small (higher illicit ratio, small size). The data is synthetic.

**License:** Community Data License Agreement - Sharing - Version 1.0.
