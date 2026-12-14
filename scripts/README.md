# Changed files of the authors' code

The only files of [YangLin-George/PLELog](https://github.com/YangLin-George/PLELog) (commit `c8bb56b`) that we change, plus one new file. Everything else runs from the authors' code unchanged. Every change is marked with `# CHANGED:` or `# ADDED:`; changed lines keep the original as `# original:`. The notebooks copy each file to its place in the authors' code (column "Goes to").

| File | Goes to | Change |
|---|---|---|
| `PLELog.py` | `approaches/` | saves per-block test predictions; options `--num_layer`, `--epochs`, `--split` (defaults = authors' values) |
| `CommonSplit.py` | `preprocessing/datacutter/` | new: LogLLM's seed-42 split, used only with `--split common` |
| `clustering.py` | `models/` | `np.float` -> `float` (removed in NumPy 1.24) |
| `AutoLabeling.py` | `preprocessing/` | `np.float` -> `float` |
| `BasicLoader.py` | `preprocessing/` | `np.float` -> `float` |
| `statistics.py` | `representations/templates/` | `np.float` -> `float` |

| Notebook | Command |
|---|---|
| plelog-01-hdfs-paper-settings | `python -u approaches/PLELog.py --num_layer 1 --epochs 20 --reduce_dimension 100` |
| plelog-02-hdfs-released-model | `python -u approaches/PLELog.py --mode test` (authors' defaults) |
| plelog-03-hdfs-common-split | `python -u approaches/PLELog.py --num_layer 1 --epochs 20 --reduce_dimension 100 --split common` |
