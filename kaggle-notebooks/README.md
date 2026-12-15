# PLELog notebooks

Kaggle notebooks for the PLELog replication (Yang et al., 2021). Each one clones this branch, uses the files in [`scripts/`](../scripts/README.md) and runs the authors' script `approaches/PLELog.py` once.

| Notebook | What it runs |
|---|---|
| `plelog-01-hdfs-paper-settings.ipynb` | HDFS, retrained from raw logs with the paper settings (Section IV-C) |
| `plelog-02-hdfs-released-model.ipynb` | HDFS, authors' released model tested on their split |
| `plelog-03-hdfs-common-split.ipynb` | HDFS, retrained with the paper settings on LogLLM's split |
| `plelog-04-bgl-paper-settings.ipynb` | BGL, retrained from raw logs with the paper settings |
| `plelog-05-bgl-logllm-split.ipynb` | BGL, retrained with the paper settings on LogLLM's split, true training labels |

## Commands per notebook

| Notebook | Command |
|---|---|
| plelog-01-hdfs-paper-settings | `python -u approaches/PLELog.py --dataset HDFS --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20` |
| plelog-02-hdfs-released-model | `python -u approaches/PLELog.py --dataset HDFS --mode test --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 50 --threshold 0.5` (authors' defaults) |
| plelog-03-hdfs-common-split | `python -u approaches/PLELog.py --dataset HDFS --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20 --split common` |
| plelog-04-bgl-paper-settings | `python -u approaches/PLELog.py --dataset BGL --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20` |
| plelog-05-bgl-logllm-split | `python -u approaches/PLELog.py --dataset BGL --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20 --split common --train_labels true` |
