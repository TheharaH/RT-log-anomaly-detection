# LogLLM Replication Report: BGL Dataset

**Paper:** *LogLLM: Log-based Anomaly Detection Using Large Language Models* (arXiv:2411.08561v6)
**Official code:** https://github.com/guanwei49/LogLLM
**Date of run:** 13 December 2026
**Scope:** Evaluation of the authors' released fine-tuned BGL checkpoint (`ft_model_BGL`) on the authors' own published BGL test file. The model was **not** retrained.
**HDFS:** the HDFS replication is on the separate branch `era5-logllm_hdfs`.

---

## 1. Final results

| Method | Precision | Recall | F1 |
|---|---|---|---|
| LogLLM, paper (Table, BGL) | 0.861 | 0.979 | 0.916 |
| **LogLLM, this replication** | **0.9287** | **0.9718** | **0.9498** |
| Difference | +0.0677 | −0.0072 | +0.0338 |

Accuracy was 0.9911, and 0 of 9,427 model outputs failed to parse.

### Confusion matrix

|  | Predicted anomalous | Predicted normal |
|---|---|---|
| **Actually anomalous** (817) | TP = 794 | FN = 23 |
| **Actually normal** (8,610) | FP = 61 | TN = 8,549 |

The paper's precision of 0.861 implies about 129 false positives. This run produced 61.

### Per-shard results (the test set was split across 4 GPUs)

| Shard | Sequences | Anomalies | Flagged | TP | FP | FN |
|---|---|---|---|---|---|---|
| 0 | 2,356 | 4 | 2 | 2 | 0 | 2 |
| 1 | 2,357 | 308 | 317 | 298 | 19 | 10 |
| 2 | 2,357 | 186 | 191 | 186 | 5 | 0 |
| 3 | 2,357 | 319 | 345 | 308 | 37 | 11 |
| **All** | **9,427** | **817** | **855** | **794** | **61** | **23** |

Shard 0 contains only 4 anomalies, so its own F1 is not meaningful. Only the merged numbers should be quoted.

---

## 2. Dataset

| | Paper | This replication |
|---|---|---|
| Source | Loghub BGL | The authors' published `test.csv` (Google Drive link in the official README) |
| Log messages | 4,747,963 | not needed (test file used directly) |
| Sequences | 47,135 (fixed windows of 100 lines, step 100) | same, as built by the authors |
| Test sequences | 9,427 | 9,427 |
| Test anomalies | 817 (8.67%) | 817 (8.67%) |
| Test file MD5 | — | `5724eeedcef527475de0994818703a8f` |

The test file is the authors' own, so this is exactly the paper's test set. Unlike our HDFS run, there is no concern that the checkpoint was trained on part of the test data because of a different random split.

---

## 3. Setup

| Aspect | Paper / official repo | This replication |
|---|---|---|
| LLM | Meta-Llama-3-8B (`meta-llama`) | Meta-Llama-3-8B, `NousResearch/Meta-Llama-3-8B` copy (same weights, not checked against Meta's checksums) |
| Encoder | bert-base-uncased | bert-base-uncased |
| Quantisation | 4-bit NF4, bf16 compute | Same (unchanged code) |
| Fine-tuned weights | `ft_model_BGL` | The same `ft_model_BGL` from the repo |
| Prompt and answer parsing | As in `model.py` / `eval.py` | Unchanged |
| max_seq_len / max_content_len / batch size | 128 / 100 / 32 | 128 / 100 / 32 |
| Libraries | torch 2.4.0+cu121, transformers 4.46.3, peft 0.13.2, bitsandbytes 0.45.3, accelerate 1.0.1 | Same pinned versions (Python 3.10.12) |
| GPU | Not stated | 4 × NVIDIA Tesla T4 16 GB (bf16 emulated) |
| Runtime | Not stated | About 53 min wall-clock (4 GPUs, about 30–42 s per batch of 32) |

---

## 4. Changes made to the official code

**Modified:** none of the original files.

**Added (they do not change the method):**
- `eval_sharded.py`: the same logic as `eval.py` (model, collator, prompt, regex parsing and metrics), with these differences:
  - It splits the test set across GPUs.
  - It saves predictions to `results/BGL/`.
  - It merges them to compute the final metrics.
  - The dataset is chosen with `LOGLLM_DATASET` (default `BGL`) and the test CSV with `LOGLLM_TEST_CSV`.
- `run_eval_bgl.sh`: launches one shard per GPU, then the merge.
- `.gitignore`: ignores `.venv/` and `__pycache__/`.

**Unchanged:** `model.py`, `customDataset.py`, `train.py`, `eval.py`, `prepareData/`, all `ft_model_*` checkpoints.

---

## 5. Why the result is higher than the paper

- **Recall** matches closely: 0.972 versus 0.979, about 6 more missed anomalies.
- **Precision** is clearly higher: 0.929 versus 0.861.

The test data is identical to the paper's, so the difference must come from the model or the numerics:
1. **The checkpoint.** The released `ft_model_BGL` may not be the exact run behind the paper's table.
2. **Numerics.** T4 GPUs have no native bf16, and 4-bit quantisation adds small differences.
3. **Weights mirror.** The Llama weights came from the NousResearch copy.

These cannot be told apart without retraining. The safe claim is that the released checkpoint performs **as well as or better than reported**.

---

## 6. How to reproduce or view

```bash
cd LogLLM
# 1. Download the authors' BGL test file (README link) to e.g. /path/BGL/test.csv
# 2. Put bert-base-uncased and Meta-Llama-3-8B locally; set LOGLLM_BERT / LOGLLM_LLAMA if not in ../LLM_models

# Show final results (instant; reads saved predictions)
LOGLLM_TEST_CSV=/path/BGL/test.csv .venv/bin/python eval_sharded.py merge --num_shards 4

# Re-run the full evaluation (~1 h on 4×T4)
LOGLLM_TEST_CSV=/path/BGL/test.csv setsid nohup ./run_eval_bgl.sh > logs/eval_BGL_launcher.log 2>&1 < /dev/null &
```

- **Predictions:** `results/BGL/shard{0..3}of4.npz`
- **Logs:** `logs/eval_BGL_*.log`
- **Test data** is not committed (89 MB, the authors' file). Use the README link and check the MD5 above.

---

## 7. Train split (for other implementations)

The authors released only the BGL **test** file. This replication used their fine-tuned checkpoint, so no train file was needed. To let teammates train other methods on the same split, the train file was rebuilt on 14 December 2026:

- **Source:** Loghub `BGL.log` (4,747,963 lines).
- **Script:** the authors' own `prepareData/sliding_window.py`, unchanged apart from `data_dir`.
- **Split:** time-ordered, first 80% of lines for train and the last 20% for test, no shuffling. Windows are 100 lines with a step of 100.

| | Windows | Anomalous | Normal | MD5 |
|---|---|---|---|---|
| train.csv | 37,708 | 4,009 | 33,699 | `5ab8c79783d4bf6f12b9f190b544fb12` |
| test.csv | 9,427 | 817 | 8,610 | `f51e422d85bb32a42a97de322f13e827` |

- The rebuilt `test.csv` matches the authors' released test file **row for row** (`Content`, `Label`, `item_Label` and `session_length` are all identical). It differs only in bytes, so its MD5 is not the one in Section 2.
- The train counts match the paper's dataset table exactly.

So this `train.csv` is the data the released `ft_model_BGL` was trained on. The CSVs are not committed because they exceed GitHub's 100 MB file limit. They are shared separately as `BGL_LogLLM_split.zip`.
