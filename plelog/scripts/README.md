# Scripts used by the PLELog notebooks

Three kinds of files: changed files of the authors' code, our HDFS helper functions, and our BGL helper functions. Each notebook clones this branch, copies the changed files into the authors' code and imports the helpers.

## Changed files of the authors' code

The only files of [YangLin-George/PLELog](https://github.com/YangLin-George/PLELog) (commit `c8bb56b`) that we change, plus one new file. Everything else runs from the authors' code unchanged. Every change is marked with `# CHANGED:` or `# ADDED:`; changed lines keep the original as `# original:`. The notebooks copy each file to its place in the authors' code (column "Goes to").

| File | Goes to | Change |
|---|---|---|
| `PLELog.py` | `approaches/` | saves per-sequence test predictions; options `--num_layer`, `--epochs`, `--split`, `--train_labels` (defaults = authors' behaviour) |
| `CommonSplit.py` | `preprocessing/datacutter/` | new: reads LogLLM's train/test split, used only with `--split common` |
| `clustering.py` | `models/` | `np.float` -> `float` (removed in NumPy 1.24) |
| `AutoLabeling.py` | `preprocessing/` | `np.float` -> `float` |
| `BasicLoader.py` | `preprocessing/` | `np.float` -> `float` |
| `statistics.py` | `representations/templates/` | `np.float` -> `float` |

Options added to `PLELog.py`:

| Option | Default | Meaning |
|---|---|---|
| `--num_layer` | 2 (authors' code) | GRU layers (paper Section IV-C: 1) |
| `--epochs` | 5 (authors' code) | training epochs (paper Section IV-C: 20) |
| `--split` | `613` (authors' code) | `613` = authors' 6:1:3 split; `common` = LogLLM's split via `CommonSplit.py` |
| `--train_labels` | `estimated` (PLELog) | `estimated` = PLELog's HDBSCAN label estimate; `true` = train on the true labels of all training sequences (fully supervised variant, used only in plelog-05) |

## HDFS helper functions (`plelog_helpers.py`)

Our own code, used by all five notebooks (directly in plelog-01 to plelog-03, through `plelog_bgl_helpers.py` in plelog-04 and plelog-05). It is imported by the notebooks and is not copied into the authors' code.

| Part | Functions |
|---|---|
| Logging and display | `stamp` (live timestamped progress line), `tidy` (replaces progress lines with clean tables at the end of a cell), `show_table`, `file_table` |
| Setup | `setup`: output and working folders; shows which commit of this branch was used |
| Environment | `install_packages` (Drain3, hdbscan, py7zr, plus the Drain3 import fix for Python 3.10+), `show_environment` |
| Data | `get_zenodo_data`: downloads and checks the authors' Zenodo package; `load_common_split`: reads and checks LogLLM's HDFS split (plelog-03) |
| Authors' code | `clone_authors_code`, `copy_package_code` (plelog-02), `copy_changed_files` (copies the files above, saves `code-changes.diff`), `link_data` |
| Run | `run_plelog`: runs the authors' script with its output streamed live, then `run_summary` |
| Outputs | `save_outputs`, `results_vs_paper` (plelog-01, plelog-02), `results` (plelog-03, no comparison) |

## BGL helper functions (`plelog_bgl_helpers.py`)

Our own code, used by plelog-04 and plelog-05 (`from plelog_bgl_helpers import *`). It imports everything from `plelog_helpers.py` unchanged and adds or replaces only the parts that are HDFS-specific there.

| Part | Functions |
|---|---|
| Data (new) | `get_bgl_data`: downloads and checks LogHub BGL (4,747,963 lines, 348,460 anomalous); `load_bgl_logllm_split`: rebuilds LogLLM's BGL windows (100 lines, step 100, first 80% train), checks them against LogLLM's `test.csv` and writes them in the authors' input format (plelog-05) |
| Authors' code (BGL version) | `link_data`: links `BGL.log` and GloVe into the authors' code |
| Run (BGL version) | `run_plelog`, `run_summary` |
| Outputs (BGL version) | `save_outputs`, `results_vs_paper` (plelog-04), `results` (plelog-05, no comparison) |

The command each notebook runs is listed in [`kaggle-notebooks/README.md`](../kaggle-notebooks/README.md).
