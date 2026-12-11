# LogBERT vs LogLLM: common HDFS evaluation

This branch (`era4-bert-based/logbert-vs-logllm`) runs LogBERT on LogLLM's test set, so the two
models are scored on the same 115,013 HDFS blocks. The paper replication stays on
`era4-bert-based/dev_v1`.

## What changed from dev_v1

| File | Change |
|---|---|
| `HDFS/data_process.py` | Train / valid / test come from the shared split in `common_split/`. Train = 4,855 normal blocks from the training pool (validation slice excluded, seed 20). Writes `valid_*`, `test_*` and matching `*_ids` files. `input_dir` can be set with `HDFS_INPUT_DIR`. `--skip-parse` reuses an existing `hdfs_sequence.csv`. |
| `bert_pytorch/predict_log.py` | The threshold is chosen on the validation slice, then applied once to the test set (no test labels used). Saves `logbert_common_predictions.csv` (BlockId, label, prediction, scored) and `logbert_common_metrics.json`. |
| `HDFS/logbert.py` | `layers = 4`, `hypersphere_loss = True`, as in the paper and the original code. |
| `bert_pytorch/dataset/sample.py`, `predict_log.py` | Work with current numpy and torch (Kaggle / Colab) as well as the pinned versions. |
| `HDFS/make_common_split.py` | Step 0: builds `common_split/` from LogLLM's `train.csv` / `test.csv`. |
| `HDFS/compare_with_logllm.py` | Compares the two prediction files block by block. |

## Run order

```
cd HDFS

# 0. shared split (once; skip if common_split/ is already on main)
python make_common_split.py --train <LogLLM>/train.csv --test <LogLLM>/test.csv --out ../common_split

# 1. parse + write split files (add --skip-parse if hdfs_sequence.csv already exists)
python data_process.py

# 2-4. LogBERT
python logbert.py vocab
python logbert.py train
python logbert.py predict

# 5. compare
python compare_with_logllm.py --logbert ../output/hdfs/bert/logbert_common_predictions.csv \
                              --logllm  <path>/logllm_common_predictions.csv
```

## Note on short blocks

LogBERT skips sessions with fewer than `min_len = 10` events (original code). These blocks
stay in the test set and count as predicted normal, so all 115,013 blocks are scored.
`predict` prints how many there are, and the `scored` column marks them. State the count next
to the results.
