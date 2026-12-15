# PLELog replication results

Main results of the five Kaggle notebooks in [`kaggle-notebooks/`](../kaggle-notebooks/README.md).

All five notebooks run the authors' code for PLELog (Yang et al., 2021), [YangLin-George/PLELog](https://github.com/YangLin-George/PLELog) at commit `c8bb56b`, on a Kaggle T4 GPU. Only the changes listed in [`scripts/README.md`](../scripts/README.md) are applied. Each training run saves two models, the one with the best validation F1 and the one from the last epoch, and the authors' code tests both. The best-on-validation model is our main result, and the last-epoch model is given for completeness. P, R and F1 are precision, recall and F1 score for the anomalous class on the test set.

## Summary

| Notebook | Data and split | Settings | Paper P / R / F1 | Ours, best model P / R / F1 | Ours, last epoch F1 |
|---|---|---|---|---|---|
| 01 hdfs-paper-settings | HDFS, authors' 6:1:3 split | paper (1 layer, 20 epochs, FastICA 100) | .950 / .963 / .957 | **.997 / .949 / .972** | .950 |
| 02 hdfs-released-model | HDFS, authors' 6:1:3 split | authors' released model (2 layers, 5 epochs, FastICA 50) | .950 / .963 / .957 | **.964 / .964 / .964** | .929 |
| 03 hdfs-common-split | HDFS, LogLLM's random 80/20 split (seed 42) | paper | not in paper | **.925 / .967 / .946** | .911 |
| 04 bgl-paper-settings | BGL, authors' 6:1:3 split | paper | .965 / .999 / .982 | **.950 / .999 / .973** | .912 |
| 05 bgl-logllm-split | BGL, LogLLM's chronological 80/20 split | paper, true training labels | not in paper | **.640 / .443 / .523** | .479 |

On the paper's own splits (01, 02, 04) PLELog is replicated. HDFS F1 is .972 against .957 in the paper, BGL F1 is .973 against .982, and the authors' released HDFS model gives exactly the score in the authors' own 2022 log. On LogLLM's splits (03, 05) the paper gives no score to compare with.

## 01 HDFS, paper settings

PLELog is retrained from the raw HDFS log with the settings of the paper (Section IV-C). Drain found 46 templates. The split has 345,036 training blocks (11,244 anomalous), 57,506 validation blocks and 172,519 test blocks (3,723 anomalous). HDBSCAN found 378 clusters, and the estimated training labels reach F1 .837 against the true labels (paper .808). The run took about 5.6 hours, mostly label estimation (3 h 27 min).

| Model | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Paper, Table I | | | | .950 | .963 | .957 |
| **Best on validation** | 3,532 | 10 | 191 | .997 | .949 | .972 |
| Last epoch | 3,452 | 96 | 271 | .973 | .927 | .950 |

## 02 HDFS, released model

The authors' trained model from their Zenodo package is tested on the same 172,519 test blocks, without retraining. Its best model matches the authors' 2022 log exactly, which confirms that our setup reproduces theirs. The released model was trained with the code defaults (2 layers, 5 epochs, FastICA 50), not with the paper settings.

| Model | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Paper, Table I | | | | .950 | .963 | .957 |
| Authors' 2022 log, best model | 3,588 | 133 | 135 | .964 | .964 | .964 |
| **Released model, best on validation** | 3,588 | 133 | 135 | .964 | .964 | .964 |
| Released model, last epoch | 3,337 | 122 | 386 | .965 | .896 | .929 |

## 03 HDFS, LogLLM's split

The paper settings are kept, but the data is split the way LogLLM (Guan et al., 2024) split HDFS, so both models are tested on the same 115,013 blocks (3,453 anomalous). The training pool of 460,048 blocks gives 414,043 training and 46,005 validation blocks (10%, seed 42). HDBSCAN found 376 clusters, and the estimated labels reach F1 .854. The run took about 7.2 hours.

| Model | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| **Best on validation** | 3,339 | 269 | 114 | .925 | .967 | .946 |
| Last epoch | 3,104 | 260 | 349 | .923 | .899 | .911 |

## 04 BGL, paper settings

PLELog is retrained on the LogHub BGL log with the paper settings. Drain found 432 templates, and the per-node windows give 85,577 sequences, the same number as the paper. The split has 51,346 training, 8,557 validation and 25,674 test sequences (4,558 anomalous). HDBSCAN found 87 clusters, and the estimated labels reach F1 .947. The run took about 52 minutes.

| Model | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| Paper, Table I | | | | .965 | .999 | .982 |
| **Best on validation** | 4,552 | 242 | 6 | .950 | .999 | .973 |
| Last epoch | 4,555 | 880 | 3 | .838 | .999 | .912 |

## 05 BGL, LogLLM's split

BGL is cut the way LogLLM cut it. The first 80% of log lines are training data, and windows are 100 lines long with no overlap, which gives 37,708 training windows and 9,427 test windows (817 anomalous). Our rebuilt windows match LogLLM's test file line for line. The model is trained on the true labels of all training windows, because the label estimate does not work on this split (see below).

| Model | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|
| **Best on validation** | 362 | 204 | 455 | .640 | .443 | .523 |
| Last epoch | 393 | 431 | 424 | .477 | .481 | .479 |

Validation F1 reached .983, but test F1 is much lower. With a chronological split, 99 of the 247 templates in the test windows (40%) never occur in training, close to the 41.1% LogLLM reports. PLELog represents each template by its words and has never been trained on these new templates, so many normal test windows look unusual to it. An earlier run with PLELog's own estimated labels scored P .140, R .698, F1 .234, and 3,444 of its 3,488 false alarms were windows with unseen templates. On the per-node split in 04, only 26 test sequences contain unseen templates. LogLLM's README reports PLELog at F1 .710 on this split, without saying which settings were used.

## Why our scores differ from the paper

- PLELog trains on labels that HDBSCAN estimates. Our estimate for HDFS (F1 .837) is better than the paper's (.808), which helps the final score.
- We use current Python, PyTorch, scikit-learn and hdbscan, not the paper's versions (Python 3.8, PyTorch 1.5.1, hdbscan 0.8.26). The clustering result changes slightly with the version.
- The paper does not say whether Table I uses the best-on-validation or the last-epoch model. The two differ by up to .06 F1 in our runs (BGL .973 against .912).

## References

Guan, W., Cao, J., Qian, S., Gao, J. and Ouyang, C. (2024) 'LogLLM: Log-based anomaly detection using large language models', *arXiv preprint* arXiv:2411.08561.

Yang, L., Chen, J., Wang, Z., Wang, W., Jiang, J., Dong, X. and Zhang, W. (2021) 'Semi-supervised log-based anomaly detection via probabilistic label estimation', in *Proceedings of the 43rd IEEE/ACM International Conference on Software Engineering (ICSE)*, pp. 1448-1460.
