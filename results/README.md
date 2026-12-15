# PLELog replication results

Main result of the Kaggle notebook in [`kaggle-notebooks/`](../kaggle-notebooks/README.md).

The notebook runs the authors' code for PLELog (Yang et al., 2021), [YangLin-George/PLELog](https://github.com/YangLin-George/PLELog) at commit `c8bb56b`, on a Kaggle T4 GPU. Only the changes listed in [`scripts/README.md`](../scripts/README.md) are applied. The training run saves two models, the one with the best validation F1 and the one from the last epoch, and the authors' code tests both. The best-on-validation model is our main result, and the last-epoch model is given for completeness. P, R and F1 are precision, recall and F1 score for the anomalous class on the test set.

## HDFS, paper settings

PLELog is retrained from the raw HDFS log with the settings of the paper (Section IV-C), which are 1 GRU layer, 20 epochs and FastICA with 100 dimensions. Drain found 46 templates. The authors' chronological 6:1:3 split has 345,036 training blocks (11,244 anomalous), 57,506 validation blocks and 172,519 test blocks (3,723 anomalous). HDBSCAN found 378 clusters, and the estimated training labels reach F1 .837 against the true labels (paper .808). The run took about 5.6 hours, mostly label estimation (3 h 27 min).

| Model | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Paper, Table I | | | | .950 | .963 | .957 |
| **Best on validation** | 3,532 | 10 | 191 | .997 | .949 | .972 |
| Last epoch | 3,452 | 96 | 271 | .973 | .927 | .950 |

PLELog is replicated. Our best-on-validation model reaches F1 .972 against .957 in the paper, and the last-epoch model reaches .950.

## Why our scores differ from the paper

- PLELog trains on labels that HDBSCAN estimates. Our estimate (F1 .837) is better than the paper's (.808), which helps the final score.
- We use current Python, PyTorch, scikit-learn and hdbscan, not the paper's versions (Python 3.8, PyTorch 1.5.1, hdbscan 0.8.26). The clustering result changes slightly with the version.
- The paper does not say whether Table I uses the best-on-validation or the last-epoch model. The two differ by .022 F1 in our run (.972 against .950), and the paper's .957 lies between them.

## Files in this folder

| File | What it is |
|---|---|
| `results-vs-paper.csv` | the result table above (P, R, F1, TP, FP, FN, TN) |
| `test-predictions-2.csv` | one line per test block for the best-on-validation model: block id, true label, predicted label, anomaly probability (no header) |
| `test-predictions-1.csv` | the same for the last-epoch model |
| `models/` | the two trained GRU models (best on validation, last epoch) |
| `code-changes.diff` | every change we made to the authors' code |
| `run-paper-settings.log` | full log of the Kaggle run (parsing, clustering, each epoch, test) |

Not included because they are large and the notebook rebuilds them from the public data: the trained Drain parser and template vectors (149 MB), the train/validation/test block ids (43 MB) and the estimated training labels (12 MB).

## Reference

Yang, L., Chen, J., Wang, Z., Wang, W., Jiang, J., Dong, X. and Zhang, W. (2021) 'Semi-supervised log-based anomaly detection via probabilistic label estimation', in *Proceedings of the 43rd IEEE/ACM International Conference on Software Engineering (ICSE)*, pp. 1448-1460.
