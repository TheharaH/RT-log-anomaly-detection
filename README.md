# PLELog replication on HDFS

Replication of PLELog (Yang et al., 2021), a semi-supervised log anomaly detection method, on the HDFS dataset. We run the authors' code with the settings given in the paper and compare our result with the paper's Table I.

- **Paper** [Yang et al. (2021) Semi-supervised log-based anomaly detection via probabilistic label estimation, ICSE 2021, pp. 1448-1460](https://doi.org/10.1109/ICSE43902.2021.00130)
- **Authors' code** [YangLin-George/PLELog, commit `c8bb56b`](https://github.com/YangLin-George/PLELog/tree/c8bb56b)
- **Data** [authors' Zenodo package PLELog.7z](https://doi.org/10.5281/zenodo.5910349) (HDFS log, block labels, GloVe vectors)

## Result

| Model | P | R | F1 |
|---|---|---|---|
| Paper, Table I | .950 | .963 | .957 |
| Ours, best on validation | .997 | .949 | .972 |
| Ours, last epoch | .973 | .927 | .950 |

PLELog is replicated. Details and the reasons for the small differences are in [`results/README.md`](results/README.md).

## Folders

| Folder | Contents |
|---|---|
| [`kaggle-notebooks/`](kaggle-notebooks/README.md) | the Kaggle notebook `plelog-01-hdfs-paper-settings.ipynb`, saved with its outputs |
| [`scripts/`](scripts/README.md) | our changed files of the authors' code and the helper functions the notebook imports |
| [`results/`](results/README.md) | main results and comparison with the paper |

## How to run

The notebook is made for Kaggle. It downloads the data and the authors' code itself, so nothing needs to be uploaded.

1. On [kaggle.com](https://www.kaggle.com), go to **Create > New Notebook**, then **File > Import Notebook**, and upload `kaggle-notebooks/plelog-01-hdfs-paper-settings.ipynb`.
2. In the notebook's right panel (**Settings**), set **Accelerator** to **GPU T4 x2** (or **GPU T4**) and turn **Internet** on. Kaggle asks for a verified phone number before it allows either.
3. Click **Save Version**, choose **Save & Run All (Commit)** and save. The run continues after you close the browser.
4. The run takes about 5.6 hours (parsing ~40 min, label estimation ~3.5 h, training ~1.5 h). Progress is shown live in the version's log.
5. When it finishes, open the version. The results tables are in the notebook, and the outputs (models, predictions, run log, `code-changes.diff`) are under **Output**, in the folder `plelog-01-hdfs-paper-settings`.

What the notebook does, step by step:

1. Clones the `scripts/` folder of this repository (branch `era3-plelog-implementation`).
2. Installs Drain3, hdbscan and py7zr, and prints the environment.
3. Downloads and checks the Zenodo package (519 MB).
4. Clones the authors' code at commit `c8bb56b` and copies our changed files over it.
5. Runs the authors' script with the paper settings:
   ```
   python -u approaches/PLELog.py --dataset HDFS --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20
   ```
6. Saves the outputs and shows the results next to the paper's Table I.

The authors' training code needs a CUDA GPU, so running it on a CPU-only machine is not supported.

## Reference

Yang, L., Chen, J., Wang, Z., Wang, W., Jiang, J., Dong, X. and Zhang, W. (2021) 'Semi-supervised log-based anomaly detection via probabilistic label estimation', in *Proceedings of the 43rd IEEE/ACM International Conference on Software Engineering (ICSE)*, pp. 1448-1460.
