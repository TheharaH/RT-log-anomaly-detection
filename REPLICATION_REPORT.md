# LogLLM Replication Report: HDFS Dataset

**Paper:** *LogLLM: Log-based Anomaly Detection Using Large Language Models* (arXiv:2411.08561v6)
**Official code:** https://github.com/guanwei49/LogLLM
**Date of run:** 4 December 2026
**Scope:** Evaluation of the authors' released fine-tuned HDFS checkpoint (`ft_model_HDFS`) on a freshly prepared HDFS_v1 test split. The model was **not** retrained.

---

## 1. Final results

| Method | Precision | Recall | F1 |
|---|---|---|---|
| LogLLM, paper (Table, HDFS) | 0.994 | 1.000 | 0.997 |
| **LogLLM, this replication** | **0.9922** | **1.0000** | **0.9961** |
| Difference | −0.0018 | 0.0000 | −0.0009 |

Accuracy in this replication was 0.9998, and 0 of 115,013 model outputs failed to parse.

### Confusion matrix (this replication)

|  | Predicted anomalous | Predicted normal |
|---|---|---|
| **Actually anomalous** (3,453) | TP = 3,453 | FN = 0 |
| **Actually normal** (111,560) | FP = 27 | TN = 111,533 |

For comparison, the paper's reported numbers on its own test split (3,341 anomalies) imply about TP = 3,341, FN = 0 and FP ≈ 20. The paper does not publish its confusion matrix, so this FP figure is derived from its precision.

### Per-shard results (the test set was split across 4 GPUs)

| Shard | Sessions | Anomalies | Flagged | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0 | 28,753 | 846 | 851 | 0.9941 | 1.0000 | 0.9971 |
| 1 | 28,753 | 884 | 893 | 0.9899 | 1.0000 | 0.9949 |
| 2 | 28,753 | 865 | 871 | 0.9931 | 1.0000 | 0.9965 |
| 3 | 28,754 | 858 | 865 | 0.9919 | 1.0000 | 0.9959 |
| **All** | **115,013** | **3,453** | **3,480** | **0.9922** | **1.0000** | **0.9961** |

---

## 2. Dataset comparison

| | Paper | This replication |
|---|---|---|
| Source | Loghub HDFS_v1 | Loghub HDFS_v1 (Zenodo record 8196385) |
| Log messages | 11,175,629 | 11,175,629 |
| Sessions (block IDs) | 575,061 | 575,061 |
| Train sessions | 460,048 | 460,048 |
| Train anomalies | 13,497 (2.93%) | 13,385 (2.91%) |
| Test sessions | 115,013 | 115,013 |
| Test anomalies | 3,341 (2.90%) | 3,453 (3.00%) |
| Split method | Random 80/20 shuffle, unseeded | Random 80/20 shuffle, `random_state=42` |

The sizes match exactly. The anomaly counts differ slightly because the shuffle is random and the authors did not publish their seed or split.

---

## 3. Setup comparison

| Aspect | Paper / official repo | This replication |
|---|---|---|
| LLM | Meta-Llama-3-8B (official `meta-llama` repo) | Meta-Llama-3-8B from the `NousResearch/Meta-Llama-3-8B` copy (same weights, not checked against Meta's checksums) |
| Encoder | bert-base-uncased | bert-base-uncased (`google-bert`) |
| Quantisation | 4-bit NF4, bf16 compute | Same (unchanged code) |
| Fine-tuned weights | `ft_model_HDFS` (LoRA + projector) | The same `ft_model_HDFS` from the repo |
| Prompt and answer parsing | As in `model.py` / `eval.py` | Unchanged |
| max_seq_len / max_content_len / batch size | 128 / 100 / 32 | 128 / 100 / 32 |
| Python | 3.8.20 | 3.10.12 |
| Libraries | torch 2.4.0+cu121, transformers 4.46.3, peft 0.13.2, bitsandbytes 0.45.3, accelerate 1.0.1 | Same pinned versions |
| GPU | Not stated (bf16 settings suggest Ampere or newer) | 4 × NVIDIA Tesla T4, 16 GB (bf16 runs in software emulation) |
| Evaluation runtime | Not stated | About 4.4 h wall-clock (4 GPUs in parallel, about 15–17 s per batch of 32) |

---

## 4. Changes made to the official code

**Modified (1 file):**
- `prepareData/session_window.py`
  - `data_dir` changed to the local data path.
  - `data_df.sample(frac=1)` changed to `data_df.sample(frac=1, random_state=42)` so the split can be reproduced.

**Added (they do not change the method):**
- `eval_sharded.py`: the same logic as `eval.py` (model, collator, prompt, regex parsing and metrics), with these differences:
  - It splits the test set into contiguous shards, one per GPU.
  - It saves predictions to `results/HDFS/`.
  - It merges the shards to compute the final metrics.
- `run_eval_hdfs.sh`: launches the 4 shards and runs the merge.

**Unchanged:** `model.py`, `customDataset.py`, `train.py`, `eval.py`, all `ft_model_*` checkpoints.

**Environment note:** `anomaly_label.csv` was copied from `HDFS_v1/preprocessed/` into `HDFS_v1/`, because `session_window.py` expects it there.

---

## 5. Threats to validity

1. **Possible train/test overlap (most important).** The released checkpoint was trained on the authors' own 80% split. Our 20% test split was drawn independently, so about 80% of our test sessions were probably in the checkpoint's training data. This may make our scores look better than a clean evaluation would. A fully independent replication would need retraining with `train.py` on our seed-42 training split.
2. **Different test split.** We test on a different random 20% (3,453 versus 3,341 anomalies), so the numbers can't match to the last digit.
3. **Hardware and numerics.** The T4 has no native bf16, and emulated bf16 can cause tiny differences in model output.
4. **Third-party copy of the weights.** NousResearch's copy is widely used and meant to be identical, but it was not checked against the official checksums.
5. **Scope.** Only HDFS was evaluated. BGL, Liberty, Thunderbird and the baseline methods (DeepLog, LogRobust and others) were not run.

---

## 6. Conclusion

Using the authors' released code and fine-tuned checkpoint, the reported HDFS performance reproduces closely:
- **F1:** 0.9961 versus 0.997 in the paper.
- **Recall:** a perfect 1.000 in both.
- **Precision:** 0.9922 versus 0.994.

The small gap fits the differences in data split and hardware described above. Because of the possible train/test overlap, this confirms the released checkpoint and evaluation pipeline work. It is not a fully independent replication of the training.

---

## 7. How to reproduce or view

```bash
cd /home/irushi/LogLLM

# Show final results (instant; reads saved predictions)
.venv/bin/python eval_sharded.py merge --num_shards 4
cat logs/eval_final.log

# Re-run the full evaluation from scratch (~4.5 h on 4×T4)
setsid nohup ./run_eval_hdfs.sh > logs/run_eval.log 2>&1 < /dev/null &
```

File locations:
- **Code:** `/home/irushi/LogLLM`
- **Data:** `/home/irushi/LogLLM_data/HDFS_v1/` (`train.csv`, `test.csv`)
- **Models:** `/home/irushi/LLM_models/` (`Meta-Llama-3-8B`, `bert-base-uncased`)
- **Predictions:** `/home/irushi/LogLLM/results/HDFS/shard{0..3}of4.npz`
- **Logs:** `/home/irushi/LogLLM/logs/`
