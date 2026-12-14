# Scripts used by the PLELog notebooks

Two kinds of files: changed files of the authors' code, and our helper functions. Each notebook clones this branch, copies the changed files into the authors' code and imports the helpers.

## Changed files of the authors' code

The only files of [YangLin-George/PLELog](https://github.com/YangLin-George/PLELog) (commit `c8bb56b`) that we change, plus one new file. Everything else runs from the authors' code unchanged. Every change is marked with `# CHANGED:` or `# ADDED:`; changed lines keep the original as `# original:`. The notebooks copy each file to its place in the authors' code (column "Goes to").

| File | Goes to | Change |
|---|---|---|
| `PLELog.py` | `approaches/` | saves per-block test predictions; options `--num_layer`, `--epochs`, `--split` (defaults = authors' values) |
| `CommonSplit.py` | `preprocessing/datacutter/` | new: LogLLM's seed-42 split, used only with `--split common` |
| `clustering.py` | `models/` | `np.float` -> `float` (removed in NumPy 1.24) |
| `AutoLabeling.py` | `preprocessing/` | `np.float` -> `float` |
| `BasicLoader.py` | `preprocessing/` | `np.float` -> `float` |
| `statistics.py` | `representations/templates/` | `np.float` -> `float` |

## Helper functions (`plelog_helpers.py`)

Our own code, shared by the three notebooks. It is imported by the notebooks and is not copied into the authors' code.

| Part | Functions |
|---|---|
| Logging and display | `stamp` (live timestamped progress line), `tidy` (replaces progress lines with clean tables at the end of a cell), `show_table`, `file_table` |
| Setup | `setup`: output and working folders; shows which commit of this branch was used |
| Environment | `install_packages` (Drain3, hdbscan, py7zr, plus the Drain3 import fix for Python 3.10+), `show_environment` |
| Data | `get_zenodo_data`: downloads and checks the authors' Zenodo package; `load_common_split`: reads and checks LogLLM's split (plelog-03) |
| Authors' code | `clone_authors_code`, `copy_package_code` (plelog-02), `copy_changed_files` (copies the files above, saves `code-changes.diff`), `link_data` |
| Run | `run_plelog`: runs the authors' script with its output streamed live, then `run_summary` |
| Outputs | `save_outputs`, `results_vs_paper` (plelog-01, plelog-02), `results` (plelog-03, no comparison) |

## Commands per notebook

| Notebook | Command |
|---|---|
| plelog-01-hdfs-paper-settings | `python -u approaches/PLELog.py --dataset HDFS --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20` |
| plelog-02-hdfs-released-model | `python -u approaches/PLELog.py --dataset HDFS --mode test --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 50 --threshold 0.5` (authors' defaults) |
| plelog-03-hdfs-common-split | `python -u approaches/PLELog.py --dataset HDFS --mode train --parser IBM --min_cluster_size 100 --min_samples 100 --reduce_dimension 100 --threshold 0.5 --num_layer 1 --epochs 20 --split common` |
