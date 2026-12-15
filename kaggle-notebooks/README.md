# PLELog notebook

Kaggle notebook for the PLELog replication (Yang et al., 2021) on HDFS.

| Notebook | What it runs |
|---|---|
| `plelog-01-hdfs-paper-settings.ipynb` | PLELog retrained from the raw HDFS log with the settings of the paper (Section IV-C), tested on the authors' split |

## What the notebook does

1. Downloads the authors' Zenodo package (HDFS log, labels, GloVe vectors) and the authors' code ([YangLin-George/PLELog](https://github.com/YangLin-George/PLELog), commit `c8bb56b`).
2. Copies our changed files from [`scripts/`](../scripts/README.md) into the authors' code. The notebook clones branch `era3-plelog-implementation` to get them.
3. Runs the authors' script once with the paper settings.
4. Shows the results next to the paper's Table I and saves the models, predictions and log.

## Command

```
python -u approaches/PLELog.py --dataset HDFS --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20
```

| Setting | Value |
|---|---|
| GRU layers | 1 |
| Hidden size | 100 |
| Epochs | 20 |
| FastICA dimensions | 100 |
| HDBSCAN min cluster size / min samples | 100 / 100 |
| Split | authors' chronological 6:1:3 |

## Result

| Model | P | R | F1 |
|---|---|---|---|
| Paper, Table I | .950 | .963 | .957 |
| Ours, best on validation | .997 | .949 | .972 |
| Ours, last epoch | .973 | .927 | .950 |

The run took about 5.6 hours on a Kaggle T4 GPU.
