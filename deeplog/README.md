# Era 3: DeepLog on HDFS (deep-loglizer)

Faithful re-implementation of DeepLog's log-key model (Du et al., CCS '17), built on logpai/deep-loglizer (commit `1069a1e`) and run on the HDFS key sequences (4,855 training sessions, 570,204 test sessions).

## Folders

| Folder | Contents |
|---|---|
| `scripts/` | Code. `apply_fixes.py` patches deep-loglizer, `run_deeplog.py` trains and tests |
| `results/` | Logs and metrics for every run (E1 to E4, O1, epoch sweep) |
| `report/` | One-page comparison with the paper |
| `kaggle/` | Notebook cells used on Kaggle (T4 GPU) |

## Main files

- `DeepLog_Implementation_Plan.md`: full plan, results and run log
- `report/DeepLog_Results_vs_Paper.pdf`: one-page summary table

## How to run (Kaggle, GPU T4, internet on)

Follow `kaggle/Kaggle_O1_Cells.md`. A single run looks like this:

```
python scripts/run_deeplog.py --out results/E1_seed42 --one_hot --seed 42 --gpu 0
```

Not included in the repository: the data, trained models and per-session prediction files.
