# DeepLog on HDFS through deep-loglizer: Implementation Plan and Log

**Owner:** Person 4 (Era 3: deep sequence models)
**Module:** CM4604 Research Trends, Task 5 (implementations), report section 5.4
**Status:** IMPLEMENTATION DONE (E1 to E4 run on Kaggle). O1 (left padding) tested on Kaggle: no help (section 10.8). Training-length sweep (10.9): fixed 50 epochs gives F1 0.943, close to the paper (sensitivity only). Still open: hand-over of the predictions file, report section 5.4, viva pack. See section 16.
**Platform:** Kaggle notebook, GPU T4 x2
**Last updated:** Fri 11 Dec 2026, 23:20 (O1 added)

> **How to use this file.** This is the one file to keep for the DeepLog implementation.
> - Tick a box when a step is done.
> - Change the Status column in the tables as you go.
> - Paste real numbers into section 10 (Results) only after a run.
> - Add a dated line to section 14 (Progress log) every time something changes.
> - Never put a number in the report that is not in this file with the run it came from.

---

## 0. Status at a glance

| Phase | What | Target date | Status |
|---|---|---|---|
| P0 | Environment and folders set up | Fri 4 Dec | ☑ (GPU check passed on both T4s) |
| P1 | Data downloaded and checked (counts match section 3.3) | Fri 4 Dec | ☑ all three counts matched |
| P2 | Code changes C1 to C9 made and unit-checked | Sat 5 Dec | ☑ built, and the unit checks T3 to T6 pass on Kaggle |
| P3 | Main run E1 (faithful DeepLog) done, 3 seeds | Sat 5 Dec | ☑ Kaggle GPU, 3 seeds (section 10) |
| P4 | Extra runs E2 (g sweep) and E3 (as-shipped vs faithful) | Sat 5 Dec | ☑ E2 and E3 done (E3 has a single seed); E4 (one change at a time) added and done |
| P5 | Predictions file handed to Person 1's evaluation script | Sat 5 Dec | ◐ file exists in the downloaded zip; hand-over not confirmed |
| P6 | Report section 5.4 and Era 3 notes written from this file | Sun 6 Dec | ☐ (overdue; use sections 10 and 11) |
| P7 | Viva pack: commands, logs, screenshots, 1-page summary | Wed 9 Dec | ☐ (overdue; viva is Mon 14 Dec) |
| Opt | O1 to O4 optional runs (section 7) | only if time | O3 covered by E4; **O1 done (11 Dec, no help, section 10.8)**; O2, O4 not done |

---

## 1. Goal and scope

**Goal:** reproduce the original DeepLog method (Du et al., 2017) on the HDFS dataset, using the deep-loglizer toolkit as the code base and changing it so that it follows the paper and not the toolkit's own defaults.

**In scope:** DeepLog's **log key anomaly detection model**. This is the model that produced DeepLog's HDFS results. The paper's evaluation section says it "focuses on evaluating the log key anomaly detection model".

**Out of scope:** DeepLog has three parts, and only the first is built here. deep-loglizer does not contain the other two, so say this plainly in the report.

| DeepLog part (paper) | In this implementation? | Why |
|---|---|---|
| Log key anomaly detection (LSTM, top-g) | **Yes** | The part evaluated on HDFS and the core of DeepLog |
| Parameter value anomaly detection (one LSTM per key, regression on values) | No | Not in deep-loglizer; HDFS results do not use it |
| Workflow model for diagnosis | No | Not in deep-loglizer; not part of detection scores |
| Online update from user feedback | No | Not in deep-loglizer; HDFS comparison is offline |

**Success criteria:**
1. Runs end to end from data files to precision, recall and F1 with one command.
2. Uses the paper's settings: g = 9, h = 10, 2 layers, 64 units, one-hot input.
3. No test label is used to train, tune or pick anything.
4. Results are within a reasonable range of the paper (section 10.2), or the gap is explained.

---

## 2. Sources (all checked on 4 Dec 2026)

| Item | Where | Version and licence | Use |
|---|---|---|---|
| DeepLog paper | Du, M., Li, F., Zheng, G. and Srikumar, V. (2017) CCS '17, pp. 1285–1298, doi:10.1145/3133956.3134015. Free PDF: https://users.cs.utah.edu/~lifeifei/papers/deeplog.pdf | n/a | The method and settings to follow |
| deep-loglizer | https://github.com/logpai/deep-loglizer | Commit 1069a1e, last commit 29 Oct 2021, Apache 2.0 | The code base we change |
| deep-loglizer paper | Chen, Z., Liu, J., Gu, W., Su, Y. and Lyu, M.R. (2021) Experience Report: Deep Learning-based System Log Analysis for Anomaly Detection. arXiv:2107.05908 | n/a | Cite when describing the toolkit |
| HDFS key sequences (main data) | https://github.com/wuyifan18/DeepLog, folder `data/` | Commit f3ba44d (6 Aug 2023), MIT | The DeepLog authors' preprocessed HDFS sessions (see 3.2) |
| HDFS raw logs (background only) | Loghub HDFS_v1: https://github.com/logpai/loghub (raw files on Zenodo) | n/a | Not needed for the main run; cite as the dataset origin |

The authors never released DeepLog code. Both GitHub repos above are third-party.

---

## 3. Data: HDFS

### 3.1 What HDFS is

- **Source system:** Hadoop Distributed File System logs from a cluster of over 200 Amazon EC2 nodes (203 in Xu et al.'s table), first collected by Xu et al. (2009).
- **Session:** each **block ID** (`blk_...`) is one session. A session is the list of log events that one data block went through: allocate, write, replicate, delete and so on.
- **Labels:** labels are per block, normal or anomaly. Xu et al. labelled them "by carefully studying HDFS code and by consulting with local Hadoop experts". Loghub's `anomaly_label.csv` has 575,061 blocks: 558,223 normal and 16,838 anomaly. I counted this myself.
- **Log keys:** each line is parsed to a template ID called a log key, for example `Receiving block <*> src: <*> dest: <*>`. DeepLog says HDFS has n = 29 keys.

### 3.2 Which files we use and why

DeepLog trained on "less than 1% of normal sessions (4,855 sessions parsed from the first 100,000 log entries)". The authors released their parsed key sequences. Their original page is no longer reachable from here, but copies are kept in `wuyifan18/DeepLog/data`. deep-loglizer already has a loader written for exactly these file names (`load_HDFS_id` in `deeploglizer/common/dataloader.py`).

| File | One line is | Label |
|---|---|---|
| `hdfs_train` | one normal session, as space-separated key IDs | normal (training) |
| `hdfs_test_normal` | one normal session | normal (test) |
| `hdfs_test_abnormal` | one abnormal session | anomaly (test) |

Example line from `hdfs_train`: `5 5 5 22 11 9 11 9 11 9 26 26 26 23 23 23 21 21 21`

**Why these files and not my own parse:** they give the paper's exact training set. If we parsed the raw logs ourselves, the key IDs and the training sessions would not match the paper. I checked this: the first 100,000 lines of deep-loglizer's HDFS sample give 7,627 normal blocks, not 4,855.

### 3.3 Verified counts (I ran this on 4 Dec)

| File | Sessions | Paper (Table 3) | Distinct keys | Session length (min / median / max) | Sessions with 10 keys or fewer |
|---|---|---|---|---|---|
| hdfs_train | **4,855** | 4,855 normal | 14 (IDs 2–26) | 13 / 19 / 42 | 0 |
| hdfs_test_normal | **553,366** | 553,366 normal | 17 (3 not in train: 20, 27, 28) | 13 / 19 / 298 | 0 |
| hdfs_test_abnormal | **16,838** | 15,200 abnormal | 28 (14 not in train) | 2 / 20 / 284 | **6,193** |

Points to note for the report:
- **Train and test normal match the paper exactly.**
- **Test abnormal is 16,838, not 15,200.** The paper's Table 3 puts 1,638 abnormal sessions in the training part (used only by its TF-IDF baseline), and 15,200 + 1,638 = 16,838. The released file holds all 16,838, and we can't tell which 1,638 the paper left out. We test on all 16,838 and say so.
- **Small differences from Loghub:** the paper says 11,197,954 log entries, while Loghub lists 11,175,629 lines. Total normal sessions here are 558,221, against 558,223 in Loghub's label file. Both gaps are tiny; mention them in one line.
- **Unseen keys:** 3 keys in normal test sessions never appear in training. DeepLog flags an unseen key as an anomaly, so these will cause some false alarms. That is the method's real behaviour, not a bug.
- **Short abnormal sessions:** 6,193 abnormal sessions have 10 keys or fewer, which is not more than the window size h = 10. See section 5.3 for how the code handles them.

### 3.4 Download steps

```bash
mkdir -p data_src && cd data_src
git clone --depth 1 https://github.com/wuyifan18/DeepLog wuyifan18_DeepLog
# keep only the three data files we need
mkdir -p ../data/hdfs_deeplog
cp wuyifan18_DeepLog/data/hdfs_train wuyifan18_DeepLog/data/hdfs_test_normal \
   wuyifan18_DeepLog/data/hdfs_test_abnormal ../data/hdfs_deeplog/
```

- [ ] Files copied.
- [ ] `check_data.py` (section 8.1) prints 4,855 / 553,366 / 16,838.

---

## 4. DeepLog as the paper describes it (what we must match)

### 4.1 How it works

```
  normal session:   k5 k5 k5 k22 k11 k9 k11 k9 k11 k9 | k26 ...
                    \_________ window of h = 10 ________/   ^ next key
                                   |
                  one-hot vectors (n keys -> n-dim 0/1 vector)
                                   |
                  LSTM layer 1 (64 memory units)
                                   |
                  LSTM layer 2 (64 memory units)
                                   |
                  last hidden state -> dense layer -> softmax over n keys
                                   |
                  probability of every key being next
                                   |
     TRAIN: categorical cross-entropy against the real next key (normal data only)
     DETECT: real next key in the top g = 9 most likely?  yes -> normal
                                                           no  -> anomalous key
     SESSION: abnormal if ANY of its keys is flagged
```

### 4.2 Settings from the paper

| Setting | Paper value | Where in the paper |
|---|---|---|
| Window (history) length h | 10 | Section 5.1, "default parameter values" |
| Top-g cut-off g | 9 | Same place |
| LSTM layers L | 2 | Same place |
| Memory units α | 64 | Same place |
| Input encoding | One-hot vector per key | Section 3.1 |
| Loss | Categorical cross-entropy | Section 3.1 |
| Training data | Normal sessions only | Sections 3.1 and 5.1 |
| Detection unit | Session (block); abnormal if any key is flagged | Section 5.1 |
| Framework | Keras with TensorFlow | Section 5 |
| Optimizer, learning rate, epochs, batch size | **Not stated** | We choose, and say so (section 6.2) |

### 4.3 Paper results to compare against (HDFS)

| Source | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Paper Table 4 (counts) | 833 | 619 | 0.946* | 0.959* | 0.953* |
| Paper text | | | | | "96%" |
| Chen et al. 2021 (deep-loglizer LSTM, their own split and tuning) | | | | | about 0.944 |

\*I computed these from Table 4's counts and the 15,200 test anomalies: TP = 15,200 − 619 = 14,581. The paper's text and figure say about 96%, so quote both and note the small mismatch.

### 4.4 DeepLog also tested BGL (for the optional O4 run)

| | HDFS (main run) | BGL (paper section 5.3) |
|---|---|---|
| Unit | Session (block) | Single log entry |
| Training data | 4,855 normal sessions | First 1% of normal entries, or first 10% of entries |
| Settings | L = 2, α = 64, g = 9, h = 10 | **L = 1, α = 256, g = 6, h = 3** |
| Result without online training | F1 about 0.95–0.96 | Recall 100%, but false positive rate 40.1% (1% training) and 38.2% (10% training) |
| Result with online training | Not used | False positive rate falls to 1.7% and 1.1%; this needs user feedback on false alarms, which our version does not have |

So a BGL run here can only be compared with the paper's "without online training" results.

---

## 5. deep-loglizer as shipped

### 5.1 Code map (files we touch)

| File | What it does | Touched by |
|---|---|---|
| `demo/lstm_demo.py` | Command-line entry: reads data, builds features, trains, evaluates | Replaced by our `run_deeplog.py` (C1–C9) |
| `deeploglizer/common/dataloader.py` | Loads sessions; `load_HDFS_id` reads the DeepLog files | C1 (we write our own loader) |
| `deeploglizer/common/preprocess.py` | `FeatureExtractor`: maps keys to IDs, builds sliding windows | Read only (O1 optional) |
| `deeploglizer/models/base_model.py` | `Embedder`, training loop `fit()`, evaluation `evaluate()` | C5–C9 |
| `deeploglizer/models/lstm.py` | The LSTM model | Settings only (C2, C3) |

### 5.2 Pipeline as shipped

```
session_train.pkl / session_test.pkl  (random 80/20 split of HDFS blocks)
        -> FeatureExtractor: key -> ID, sliding windows of 10, next key as label
        -> Embedder (learned 32-dim vectors)
        -> bidirectional LSTM, 2 layers, 128 units, last output
        -> linear -> softmax over keys
        -> fit(): every epoch evaluates on TEST data, keeps the best-F1 epoch, early stop
        -> evaluate(): tries k = 1..10 on TEST data, returns the best F1
```

### 5.3 What I checked by running it (4 Dec)

| Check | Result |
|---|---|
| Runs on current software? | Yes: Python 3.13, PyTorch 2.15 (CPU), numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1. The repo pins torch 1.4, but no code change was needed. |
| As-shipped demo on its HDFS 100k sample | Runs at about 8 s per epoch on 2 CPU cores. Within one epoch the reported F1 moved from 0.23 to 0.66 depending on k, and the code reports the best. |
| `fit()` with no test set | **Crashes** (`FileNotFoundError: model.ckpt`), because it only saves the model when test F1 improves. |
| `evaluate()` with topk = 9 | Returned the result for **k = 4**, the best F1 on test labels, not g = 9. |
| "top-k acc" printed | Same value for every k (0.971), so the metric is wrong. |
| Windows for a 12-key session | 3 windows: 2 normal ones, plus an extra right-padded window that predicts the last key a second time. |
| Windows for a 3-key session | 1 window: the first 2 keys plus 8 padding slots, predicting the 3rd key. Only the last key is checked. |
| Padding and unseen keys | Both become ID 1. With the shipped learned embedding the padding row is zero. With our one-hot matrix, ID 1 is simply its own one-hot dimension (the model never trains on it as a target, so an unseen next key is always flagged). |
| One-hot input via a frozen identity matrix | Works: each key's row is a 0/1 vector and the layer is frozen. |
| Speed with paper settings on the authors' data | 51,430 training windows, about 7 s per epoch (CPU). Testing 22,000 sessions took 3.5 s, so the full 570,204 sessions take about 2 minutes. |
| Memory | 100,000 test sessions use about 0.8 GB, so all 570,204 need about 4.3 GB before evaluation even starts. Run the test in chunks (C9). |

---

## 6. Changes to make deep-loglizer follow DeepLog

### 6.1 Change list

Required changes make the run faithful to the paper. Each has a check you run after making it.

| ID | Change | Where | Paper reason | How to check it worked | Status |
|---|---|---|---|---|---|
| **C1** | New loader for the three DeepLog files, using **all** sessions. Do not use `load_HDFS_id` as is: it stops after 50,001 normal test sessions (`dataloader.py` lines 266 and 272). | New `deeplog_data.py` | Same data as the paper (section 3) | Prints 4,855 / 553,366 / 16,838 | ☑ |
| **C2** | Unidirectional LSTM, 2 layers, 64 units: `num_directions=1, num_layers=2, hidden_size=64` (shipped: bidirectional, 128 units) | Settings in `run_deeplog.py` | L = 2, α = 64; standard forward LSTM | Print the model; `bidirectional=False`, hidden 64 | ☑ |
| **C3** | One-hot input: pass `meta_data["pretrain_matrix"] = torch.eye(vocab_size)`, `embedding_dim = vocab_size`, `freeze=True` (shipped: learned 32-dim embedding) | `run_deeplog.py` | "encodes the n possible log keys as one-hot vectors" | Embedding weight is the identity, `requires_grad=False` | ☑ |
| **C4** | Window h = 10, stride 1, top-g = 9 fixed (shipped topk = 10 and a sweep) | Settings | h = 10, g = 9 | Log shows `window_size=10, topk=9` | ☑ |
| **C5** | **No test data during training.** `fit()` gets no test loader, saves the final model and stops on **validation loss** from 10% of the *training* sessions (patience 10) and **restores the epoch with the lowest validation loss** (shipped: picks the epoch with best test F1, lines 310–322) | `base_model.py` `fit()` | DeepLog trains on normal data only; using test labels would inflate results | Test labels are never loaded before training ends (assert in code) | ☑ |
| **C6** | **Report only g = 9.** Evaluation returns the result for the given g; the k = 1..10 sweep is a separate labelled experiment (E2) (shipped: lines 241–254 return the best k) | `base_model.py` `__evaluate_next_log` | g is fixed in the paper | Result dict says `g: 9` | ☑ |
| **C7** | Remove or fix the wrong "top-k acc" (line 244: it is just the share of normal windows) | `base_model.py` | Correctness | Value changes with k, or it is gone | ☑ |
| **C8** | Create the Adam optimizer **once**, before the epoch loop (shipped: re-created each epoch at line 290, which resets its state) | `base_model.py` `fit()` | Correct training | Optimizer created once in the code | ☑ |
| **C9** | Evaluate the test set in chunks of 50,000 sessions, save every session's prediction to `predictions_g9.csv` (`session_id,label,pred,max_rank,n_flagged_windows`; `max_rank` is the worst rank of any true next key in the session, so any g from 1 to 10 can be scored from the same file), then compute metrics from the merged file. Drop the unused `store_dict["x"]` (line 194). | `run_deeplog.py`, `base_model.py` | Memory (5.3); gives Person 1 a file to score | Counts in the CSV = 570,204 rows | ☑ |

**Not changed, and why:**

| Item | Why it stays |
|---|---|
| `FeatureExtractor` sliding windows | Same idea as DeepLog (h keys predict the next one); its quirks are listed below |
| Unseen keys mapped to ID 1 | The model can't predict an unseen key, so the session is flagged. That matches DeepLog. |
| Session-level scoring (any flagged window means the session is abnormal) | Same as the paper |
| PyTorch rather than Keras | The method is the same; note the framework difference in the report |

**Known quirks to mention in the report (keep them for the main run):**
- An extra padded window at the end of each session predicts the last key a second time. This can only add flags for the last key.
- Sessions with h keys or fewer get only one check, on their last key. 6,193 abnormal sessions are this short. The paper doesn't say how it handled them.
- Padding is added on the right, and the model reads the LSTM's last output, which falls on padding for short sessions. Option O1 tested whether this matters: **left padding does not help** (F1 lower in 3 of 3 seeds, section 10.8). Recall on these sessions swings from 0.47 to 1.00 with the seed.

### 6.2 Settings the paper does not give (our choices)

| Setting | Our value | Reason |
|---|---|---|
| Optimizer | Adam | Used by deep-loglizer and most re-implementations |
| Learning rate | 0.001 | Keras's default Adam rate, the paper's framework. The shipped demo uses 0.01. |
| Batch size | 1,024 | deep-loglizer default |
| Epochs | Up to 300, stop when validation loss hasn't improved for 10 epochs | No test data involved. About 7 s per epoch on CPU, so 35 minutes at most. Measured on the Kaggle T4: 75 to 126 epochs in 26 to 44 s. |
| Validation set | 10% of the 4,855 training sessions, chosen at random with the seed | Training data only |
| Random seeds | 42, 43, 44 | Report the mean and spread of 3 runs |

---

## 7. Experiments

| ID | Name | What changes | Why | Required? | Status |
|---|---|---|---|---|---|
| **E1** | Faithful DeepLog | All of C1–C9, g = 9, 3 seeds | The main result for the report and the group table | **Yes** | ☑ |
| **E2** | g sensitivity | Same trained models, g = 1..10, plotted | Reproduces the paper's Figure 8c (and 6b): larger g gives fewer false alarms and lower recall | **Yes** | ☑ |
| **E3** | As shipped vs faithful | Run deep-loglizer's defaults (bidirectional, 128 units, test-set picking) on the same data | Shows how much test-set tuning inflates scores. Good critical point for the report. | **Yes** | ☑ (1 seed) |
| O1 | Left padding | Pad short windows on the left so the last LSTM step is a real key | Tests the short-session quirk | Optional | ☑ Kaggle, 3 seeds (11 Dec): no help, F1 lower in 3 of 3 (section 10.8) |
| O2 | Window size | h = 6 to 10 | Paper's Figure 8d | Optional | ☐ |
| O3 | Learning rate 0.01 | Shipped value | Shows sensitivity to our own choice | Optional | ☑ done inside E4 |
| **E4** | One change at a time | Each of lr 0.01, learned embedding, bidirectional, 128 units, at most 11 epochs, and all shipped settings together, 3 seeds each | Finds which setting explains the gap to the paper and to the shipped model | Extra | ☑ (section 10.5) |
| O4 | BGL | Paper's BGL settings (section 4.4), line-level, first 1% normal entries for training | Group comparison on the shared dataset; compare with the paper's "without online training" figures. Needs the BGL log parsed into keys first (Loghub), so it is more work than HDFS. | Optional, agree with the group first | ☐ |

---

## 8. Build steps

### 8.1 Folder layout

```
era3_deeplog/
├── deep-loglizer/            # cloned, edited only where section 6 says
├── data/hdfs_deeplog/        # the three data files
├── scripts/
│   ├── check_data.py         # P1: counts and key stats (section 3.3)
│   ├── deeplog_data.py       # C1: loader, train/validation split
│   ├── run_deeplog.py        # C2–C9: train, evaluate g = 9, save predictions
│   ├── sweep_g.py            # E2
│   └── make_tables.py        # results tables and the g plot
├── results/
│   ├── E1_seed42/  E1_seed43/  E1_seed44/   # model, log, params.json, predictions_g9.csv
│   ├── E2_sweep.csv  E2_g_plot.png
│   └── E3_shipped/
└── DeepLog_Implementation_Plan.md            # this file
```

### 8.2 Environment: Kaggle notebook, GPU T4 x2

**Notebook settings (right-hand panel):**
- [x] Accelerator: **GPU T4 x2**.
- [x] Internet: **On**. Without it, `git clone` fails. Kaggle needs a phone-verified account to turn Internet on.
- [x] Persistence: files you want to keep go in `/kaggle/working`. Anything else is lost when the session ends.

**First cell: record the machine (paste the output into the table below):**

```python
!nvidia-smi
!free -g
!nproc
!python --version
import torch, numpy, pandas, sklearn
print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), numpy.__version__, pandas.__version__, sklearn.__version__)
```

| Item | Value (fill in) |
|---|---|
| GPU | 2 x Tesla T4, 15,360 MiB each (driver 580.178.04, CUDA 13.0) |
| CPU cores | 4 |
| RAM | 31 GB total (about 29 GB available at start) |
| Python / PyTorch / CUDA | 3.13.16 / 2.11.0+cu130 / 13.0 |
| numpy / pandas / scikit-learn | 2.1.3 / 2.3.3 / 1.6.1 |

Recorded from the notebook on 4 Dec 2026. With 31 GB of RAM the full test set (about 4.3 GB) fits comfortably, so C9's chunking is for safety and for saving predictions, not because memory is tight.

**Second cell: get the code and data:**

```python
%cd /kaggle/working
!git clone https://github.com/logpai/deep-loglizer
!cd deep-loglizer && git checkout 1069a1e
!git clone --depth 1 https://github.com/wuyifan18/DeepLog data_src/wuyifan18_DeepLog
!mkdir -p data/hdfs_deeplog && cp data_src/wuyifan18_DeepLog/data/hdfs_* data/hdfs_deeplog/
!wc -l data/hdfs_deeplog/*      # last line has no newline, so expect 4854 / 553365 / 16837
import sys; sys.path.insert(0, "/kaggle/working/deep-loglizer")
```

**Do not run `pip install -r deep-loglizer/requirements.txt`.** It pins `torch==1.4.0` and `numpy==1.19.5`, which would try to replace Kaggle's working PyTorch with a five-year-old one. Kaggle already has PyTorch, numpy, pandas, scikit-learn, tqdm and matplotlib. I checked that deep-loglizer runs unchanged on new versions (section 5.3).

**Things that are different on a GPU:**

| Point | What to do |
|---|---|
| Only one of the two T4s gets used | deep-loglizer's `set_device(gpu)` picks a single `cuda:N` and has no multi-GPU code. That is fine: the model has about 60,000 parameters. Pass `--gpu 0`. |
| Using the second T4 | Optional: run two seeds at once, one per GPU, as two background processes (`--gpu 0 --seed 42` and `--gpu 1 --seed 43`). |
| Speed | Expect only a small gain over CPU. The slow part is building windows in Python, not the LSTM. On CPU I measured about 7 s per epoch and about 2 minutes for the full test. |
| Repeatable results | Add `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` after `seed_everything`. GPU LSTM runs can still differ very slightly between runs, so for check T9 accept differences in the third decimal place. |
| RAM | Kaggle's RAM varies; check with `!free -g`. The full test windows need about 4.3 GB at once (measured), so keep C9's chunking. |
| GPU quota | Kaggle gives a limited number of GPU hours a week, shown in your account. E1 to E4 together took about 1 hour 15 minutes (measured: one E1 run is about 2 minutes, E4 about 35 to 40 minutes). Stop the session when idle, because an open session uses quota. |
| Keeping results | Before closing, zip `results/` and download it: `!zip -r results.zip results`. Or use "Save Version", which runs the whole notebook as a batch job and keeps `/kaggle/working`. |

- [x] Environment works: `import deeploglizer` succeeds and `torch.cuda.is_available()` is True. (Cell 1 printed `True` and 2 devices; the imports in cell 4 ran without error. Still to confirm: a small LSTM actually runs on both T4s, see the GPU check below.)
- [x] Machine table above filled in.

**GPU check (run once in its own cell):** this confirms that PyTorch's CUDA 13.0 build can run kernels on a T4 (compute capability 7.5).

```python
import sys, torch
sys.path.insert(0, "/kaggle/working/deep-loglizer")
from deeploglizer.models import LSTM
from deeploglizer.common.preprocess import FeatureExtractor
print("deep-loglizer imports OK")
print("arch list:", torch.cuda.get_arch_list())
for i in range(torch.cuda.device_count()):
    d = torch.device(f"cuda:{i}")
    net = torch.nn.LSTM(16, 64, num_layers=2, batch_first=True).to(d)
    out, _ = net(torch.randn(32, 10, 16, device=d)); out.sum().backward(); torch.cuda.synchronize(d)
    print(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i), "LSTM forward/backward OK")
```

- [x] GPU check printed "OK" for cuda:0 and cuda:1.

### 8.3 Order of work

1. [x] P0 environment, P1 data check.
2. [x] Write `deeplog_data.py` (C1). Counts asserted on load.
3. [x] Edit `base_model.py` (C5–C8) with `scripts/apply_fixes.py`; every edited place is marked `# DEEPLOG-FIX Cn` (5 marked places; the script refuses to run twice).
4. [x] Write `run_deeplog.py` (C2–C4, C9).
5. [x] Unit checks T3–T6 pass (`scripts/unit_checks.py`) in my sandbox. Rerun them on Kaggle.
6. [x] E1 seed 42 in my sandbox: F1 0.824 at g = 9, below the paper (see 10.2).
7. [x] Seeds 43 and 44 in my sandbox. [ ] Repeat all three on Kaggle, then E3.
8. [ ] Fill in section 10 and the progress log; send `predictions_g9.csv` (seed 42) to Person 1.

### 8.4 Command to run (after the changes)

```python
# in a Kaggle cell, from /kaggle/working
!python scripts/run_deeplog.py \
  --data_dir data/hdfs_deeplog --out results/E1_seed42 \
  --window_size 10 --topk 9 --num_layers 2 --hidden_size 64 --num_directions 1 \
  --one_hot --learning_rate 0.001 --batch_size 1024 \
  --max_epochs 300 --patience 10 --val_ratio 0.1 --test_chunk 50000 \
  --seed 42 --gpu 0
```

Two seeds at once, one per T4 (optional):

```python
!nohup python scripts/run_deeplog.py ... --seed 43 --gpu 0 --out results/E1_seed43 > s43.log 2>&1 &
!nohup python scripts/run_deeplog.py ... --seed 44 --gpu 1 --out results/E1_seed44 > s44.log 2>&1 &
```

---

## 9. Testing

### 9.1 Checks before trusting any result

| # | Check | Pass when | Status |
|---|---|---|---|
| T1 | Data counts | 4,855 / 553,366 / 16,838 | ☑ asserted when the loader reads the files; Kaggle cell 3 printed the counts |
| T2 | No test data in training | Code asserts the test files are not opened before training finishes | ☑ `run_deeplog.py` asserts no test file has been opened before training |
| T3 | Model shape | 2 layers, 64 units, one direction, one-hot input of size = number of training keys + 2 | ☑ `unit_checks.py` on Kaggle |
| T4 | Windows | A 12-key toy session gives the windows listed in 5.3 | ☑ `unit_checks.py` on Kaggle |
| T5 | Top-g logic | A toy window whose true next key is ranked 10th is flagged at g = 9 and not at g = 10 | ☑ `unit_checks.py` on Kaggle |
| T6 | Metrics | On a hand-made 4-session file, precision, recall and F1 match a hand calculation | ☑ `unit_checks.py` on Kaggle |
| T7 | Training is learning | Validation loss falls; the top-9 hit rate on validation windows is near 100% | ◐ validation loss fell and the top-9 hit rate reached about 100% in my CPU run; the Kaggle `history.csv` files are in the zip but I have not read them |
| T8 | Predictions file | 570,204 rows, no duplicate session IDs, labels match the source files | ◐ the run script asserts 570,204 unique session IDs; I have not opened the downloaded file |
| T9 | Repeatable | Re-running seed 42 gives the same numbers, to the third decimal place on GPU | ☑ **passes with a fixed hash seed** (it failed first without one): the same seed gave F1 0.8217 then 0.8092 on the T4, and 0.8242 then 0.8444 on CPU. deep-loglizer builds its key-to-id mapping from a Python set of strings (`preprocess.py` line 278), and the order of that set changes with every process unless `PYTHONHASHSEED` is fixed before Python starts (`seed_everything` sets it too late). With `PYTHONHASHSEED=0`, two CPU runs gave identical counts. Kaggle T4 confirmation: two runs with `PYTHONHASHSEED=42` and seed 42 gave identical counts (TP 13,501, FP 590, FN 3,337, TN 552,776; F1 0.873). This 0.873 is one more sample of the spread, not a replacement for the E1 table. |

### 9.2 Sanity ranges

- **Expected:** F1 in roughly the 0.90–0.97 range, near the paper's 0.953 (Table 4) to 0.96 (text).
- **Too low** (for example below 0.8): check C3, C4, and whether test keys map to the same IDs as in training.
- **Too high** (above 0.99): check that no test labels leaked into training or choice of g.
- **Recall well below precision:** the 6,193 short abnormal sessions are part of it, but how many of them are caught swings with the seed (recall 0.47 to 1.00, section 10.8). Left padding (O1) does not fix it.
- **What I actually got:** on Kaggle F1 at g = 9 was 0.822, 0.926 and 0.819 (mean 0.855); on CPU in my sandbox 0.824, 0.813, 0.664. Recall is the weak side. Section 10.2 explains what I checked. This is a finding to report, not something to tune away on the test set.

---

## 10. Results (fill in after running; leave blank until then)

### 10.1 E1: faithful DeepLog, g = 9

Kaggle, T4 GPU, torch 2.11, numpy 2.1.3, pandas 2.3.3. All 553,366 normal and 16,838 abnormal test sessions. Settings as in section 8.4.

| Seed | Epochs run | Train time | Test time | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 75 | 26 s | 67 s | 12250 | 730 | 4588 | 552636 | 0.9438 | 0.7275 | 0.8217 |
| 43 | 106 | 38 s | 65 s | 14928 | 488 | 1910 | 552878 | 0.9683 | 0.8866 | 0.9257 |
| 44 | 126 | 44 s | 68 s | 12037 | 523 | 4801 | 552843 | 0.9584 | 0.7149 | 0.8189 |
| **Mean ± SD** | | | | | | | | 0.957 ± 0.012 | 0.776 ± 0.096 | 0.855 ± 0.061 |

Cross-check: the same scripts on CPU in my sandbox (same package versions) gave F1 0.824 / 0.813 / 0.664 (mean 0.767) for seeds 42 / 43 / 44. The same seed gives a different model on CPU and GPU, so the individual seeds do not match, and the run-to-run spread is large in both. **Report the mean and the spread, never the best seed.**

**Reproducibility caveat (found 11 Dec).** All E1 to E4 runs were started without a fixed `PYTHONHASHSEED`, so each run also got a random order of its log keys (which key gets which one-hot position and output class). The "seed" therefore fixed the weight initialisation and data order, but not the key order, and repeating a seed does not give the same numbers (T9). This is an extra source of run-to-run spread, comes from deep-loglizer's code and is not a bias in either direction; the three runs per setting are therefore samples of a spread that is wider than the seed alone, and the mean ± SD is the honest summary. To make a run repeatable, start it with `PYTHONHASHSEED=<seed>` (for example `!PYTHONHASHSEED=42 python scripts/run_deeplog.py ...`). **From 11 Dec 23:00 the script sets this itself** (it restarts once with `PYTHONHASHSEED` equal to `--seed` and logs it in `params.json`), so any new run is repeatable without extra steps. A 5-epoch test showed how large the effect of key order alone can be: three different key orders gave TP 13,416, 12,167 and 16,699 on the same seed.

### 10.2 Comparison with the paper

| | FP | FN | Precision | Recall | F1 | Test abnormal sessions |
|---|---|---|---|---|---|---|
| Paper (Table 4) | 833 | 619 | 0.946 | 0.959 | 0.953 | 15,200 |
| Ours (E1 mean, g = 9, Kaggle) | 580 | 3766 | 0.957 | 0.776 | 0.855 | 16,838 |
| Ours at g = 5 (E2 mean, Kaggle) | not computed | not computed | 0.912 | 0.985 | 0.947 | 16,838 |

**Gap.** At the paper's g = 9 our F1 is 0.855 ± 0.061, below the paper's 0.953. Precision matches the paper (0.957 against 0.946); recall does not (0.776 against 0.959) and varies a lot between seeds (0.715 to 0.887).

**What I checked.** (1) The four unit checks pass on Kaggle, so the windows, the top-g rule, the metrics and the model shape behave as intended. (2) The g sweep behaves as it should: recall falls and precision rises as g grows. (3) The missed anomalies at g = 9 (seed 42 on CPU) are sessions whose next key is ranked 5th to 9th, i.e. inside the allowed set. (4) The training file holds only 14 distinct log keys, so g = 9 accepts 9 of the 14 keys the model knows, a lenient rule; at g = 5 all three Kaggle seeds reach F1 0.942 to 0.953, close to the paper. (5) On CPU seed 42, g = 9 caught 53% of the 6,193 abnormal sessions with 10 keys or fewer and 83% of the longer ones.

**What I cannot say yet:** why the paper's g = 9 works for it. Possible reasons, none of them tested: different input encoding (the authors' own code feeds the key id as one number, not one-hot), different training length or learning rate (not in the paper), the 1,638 extra abnormal sessions in the file (the paper used 15,200), or how the paper's key mapping counts keys.

**Rule for the report:** give the g = 9 result as the faithful result, the sweep as a sensitivity table, and do not pick g from the test labels and call it the result; that is the shipped deep-loglizer flaw this work removes.

### 10.3 E2: g sensitivity

Mean of seeds 42, 43, 44, Kaggle GPU. Computed from `max_rank` in each seed's predictions file, so it needs no retraining. A sensitivity table, not a way to choose g.

| g | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Precision | 0.088 | 0.131 | 0.240 | 0.842 | 0.912 | 0.915 | 0.923 | 0.931 | 0.957 | 0.964 |
| Recall | 1.000 | 1.000 | 0.999 | 0.998 | 0.985 | 0.902 | 0.860 | 0.807 | 0.776 | 0.760 |
| F1 | 0.161 | 0.231 | 0.387 | 0.914 | 0.947 | 0.906 | 0.889 | 0.864 | 0.855 | 0.848 |

F1 by seed at g = 5: 42: 0.946, 43: 0.942, 44: 0.953. At g = 9: 42: 0.822, 43: 0.926, 44: 0.819. Seed 42 drops to 0.828 already at g = 6, while seeds 43 and 44 stay at 0.945, which shows how much the cut-off behaviour depends on the individual model.

### 10.4 E3: as shipped vs faithful

Kaggle T4, seed 42, one run. Shipped settings from its own `demo/lstm_demo.py`: BiLSTM, 2 layers, 128 units, learned 32-d embedding, lr 0.01, topk 10, patience 3. Same data as E1. The shipped-style test set is 50,000 random normal + all 16,838 abnormal sessions (25% abnormal; the full test set is 3% abnormal). The chosen model was then scored once on the full test set (570,204 sessions).

| Version | Model | How epoch and k were picked | Test set used | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Shipped, as reported by its own code | BiLSTM 2 x 128, learned embedding | Best test F1: epoch 8 of 11, k = 5 | 50,000 normal + 16,838 abnormal | 0.991 | 0.996 | **0.994** |
| Same shipped model, full test, k = 5 (the k it picked) | same | same | all 570,204 sessions | 0.912 | 0.996 | 0.952 |
| Same shipped model, full test, fixed g = 9 | same | none (epoch still chosen on test) | all 570,204 sessions | 0.950 | 0.945 | **0.9475** |
| Faithful E1 (our run), g = 9 | LSTM 2 x 64, one-hot, forward | Fixed g, validation loss | all 570,204 sessions | 0.944 | 0.728 | 0.822 (seed 42); mean of 3 seeds 0.855 ± 0.061 |

**What this shows.**
1. The number the shipped code reports (0.994) is inflated, mainly because its test set has 25% abnormal sessions. On the full test set the same model at the same k scores 0.952, and precision drops from 0.991 to 0.912. The choice of epoch and k with test labels adds some further optimism; here it is small because g = 9 gives 0.9475, close to 0.952. I did not separate the two effects further.
2. The shipped model's full-test F1 at g = 9 is 0.9475 (paper 0.953), higher than our paper-style E1 mean (0.855). **This is not a clean comparison**: it is one seed, and the shipped code chose its epoch (8 of 11) using test labels. Section 10.5 (E4) shows that training length is the setting that moves this number, so the test-based epoch choice is the likely reason it looks good at g = 9.
3. Other differences between the two models (bidirectional, 128 units, learned embedding, lr 0.01, all 4,855 training sessions instead of 90%) were tested one at a time in E4 (10.5), except the last one.

### 10.5 E4: one change at a time (why E1 and the shipped model differ)

Kaggle T4, g = 9, seeds 42 / 43 / 44, each variant changes one setting of E1. Selection of the stopping epoch is by validation loss in all runs (no test labels).

| Variant | Precision | Recall (mean ± SD) | F1 (mean ± SD) | F1 by seed |
|---|---|---|---|---|
| Baseline E1 (one-hot, forward, 64 units, lr 0.001, stop on validation loss) | 0.957 | 0.776 ± 0.096 | 0.855 ± 0.061 | 0.822 0.926 0.819 |
| lr 0.01 | 0.951 | 0.816 ± 0.101 | 0.876 ± 0.057 | 0.817 0.931 0.880 |
| learned 32-d embedding | 0.941 | 0.677 ± 0.114 | 0.784 ± 0.084 | 0.695 0.796 0.861 |
| bidirectional | 0.960 | 0.761 ± 0.047 | 0.849 ± 0.031 | 0.883 0.838 0.824 |
| 128 units | 0.945 | 0.758 ± 0.060 | 0.841 ± 0.037 | 0.802 0.877 0.843 |
| **at most 11 epochs** | **0.870** | **0.992 ± 0.000** | **0.927 ± 0.000** | 0.927 0.926 0.927 |
| shipped-like (lr 0.01, bidirectional, 128 units, learned embedding, at most 11 epochs) | 0.949 | 0.846 ± 0.117 | 0.891 ± 0.068 | 0.932 0.813 0.929 |
| Paper (Table 4) | 0.946 | 0.959 | 0.953 | |

**What it shows.**
1. **Training length is the only setting with a clear, consistent effect.** With at most 11 epochs, recall is 0.992 in all three seeds and precision falls to 0.870; F1 is 0.927 with almost no spread. With training to the best validation epoch (75 to 126 epochs), recall drops to about 0.7 to 0.9 and differs strongly between seeds, while precision rises to about 0.95. So training longer moves the model along the precision/recall trade-off, and it is not simply better or worse. The paper does not state its number of epochs.
2. **The single changes to learning rate, embedding, direction and size are within the spread** (SD 0.03 to 0.08 with 3 seeds), so I can't say any of them matters. The learned embedding has the lowest mean (0.784), but its seeds overlap the others.
3. **The shipped-like combination reaches 0.891 ± 0.068, not 0.9475.** One of its three seeds is 0.813. So the shipped E3 result (seed 42, 0.9475) is partly a favourable seed and partly the test-based epoch choice (epoch 8 of 11).
4. Nothing in our runs reaches the paper's balance (precision 0.946 and recall 0.959 together). The closest are the early-stopped models (high recall, precision 0.87) and the g = 5 setting in E2 (precision 0.912, recall 0.985).

**Not tested (state it as such in the report):** why longer training lowers recall. A likely explanation is that a longer-trained model ranks the keys more sharply, so rare-but-allowed keys fall inside the top 9 less often as noise; I have not checked it. Also not tested: the paper's own epochs and learning rate, and training on all 4,855 sessions.

### 10.6 Detailed comparison with the original DeepLog paper

All our numbers: Kaggle T4, 3 seeds (E1), g = 9, full test set of 570,204 sessions. Paper numbers: Table 4 counts; precision, recall and F1 are my calculation from them (15,200 test anomalies), and the paper's text says "about 96%".

| Measure | Paper | Ours (mean of 3 seeds) | Ours (range over seeds) | Verdict |
|---|---|---|---|---|
| False positives | 833 | 580 | 488 to 730 | Better than the paper |
| False-positive rate (FP / 553,366 normal) | 0.15% | 0.10% | 0.09% to 0.13% | Better |
| False negatives | 619 | 3,766 | 1,910 to 4,801 | **Much worse** |
| Missed anomalies (FN / abnormal test sessions) | 4.1% (of 15,200) | 22.4% (of 16,838) | 11.3% to 28.5% | **Much worse** |
| Precision | 0.946 | 0.957 | 0.944 to 0.968 | Matches |
| Recall | 0.959 | 0.776 | 0.715 to 0.887 | **Does not match** |
| F1 | 0.953 | 0.855 ± 0.061 | 0.819 to 0.926 | Below; no single seed reaches the paper |
| Effect of g (E2) | Larger g: fewer false alarms, lower recall | Same direction | | Matches |

**What is the same as the paper.** Training set (4,855 normal sessions) and normal test set (553,366) match its Table 3 exactly. Window h = 10, g = 9, two layers of 64 units, one-hot input, training on normal data only, session flagged if any key is flagged. Precision, and the direction of the g trade-off.

**What is different.**
1. **Recall, by a wide margin.** We miss about 3,766 anomalies on average against the paper's 619. The result also changes a lot with the seed (recall 0.715 to 0.887), which the paper's single set of counts does not show.
2. **Test anomalies.** We test on 16,838 abnormal sessions; the paper used 15,200 (the other 1,638 are in the released file, and we cannot tell which ones they are). This cannot explain the gap alone: even if all 1,638 were missed, 3,766 - 1,638 = 2,128 misses would remain, still above 619.
3. **Settings the paper does not state:** number of epochs, learning rate, batch size, optimizer. We chose Adam, lr 0.001, batch 1,024, stop on validation loss (section 6.2).
4. **Framework:** PyTorch through deep-loglizer, not Keras. The method is the same.

**What I checked, and what it showed.**
- **Not a coding bug, as far as the checks go:** the unit checks on windows, top-g, metrics and model shape pass, and the g sweep behaves correctly (E2).
- **Training length is one strong factor (E4).** Stopping at most 11 epochs gives recall 0.992 and precision 0.870 in all three seeds (F1 0.927). Training to the best validation epoch gives precision about 0.95 and recall 0.7 to 0.9. So the paper's recall of 0.959 together with its precision of 0.946 is not reached by either extreme; it lies between them.
- **Short sessions are the other part (section 10.8).** 6,193 of the 16,838 abnormal sessions have at most 10 keys (nearly all 2 or 3). How many of them are caught depends heavily on the seed (recall 0.47 to 1.00 over five runs), which is a large part of the run-to-run recall spread. Left padding (O1) does not help (F1 lower in 3 of 3 seeds).
- **Single changes to learning rate, embedding, direction and size** are within the seed spread (E4).
- **g (E2):** at g = 5 the same models give F1 0.947 (precision 0.912, recall 0.985). This is a sensitivity result, not a reproduction: choosing g from test labels is what we criticised in the shipped code.

**What I could not determine.** Why the paper's g = 9 gives both high precision and high recall. Candidate causes, untested: the paper's epochs or learning rate; the effect of the 1,638 extra abnormal sessions; differences in how the paper's key mapping and unseen keys are handled.

**Wording for the report.** "Our faithful PyTorch re-implementation matches the paper's precision (0.957 against 0.946) but not its recall (0.776 against 0.959), giving an F1 of 0.855 ± 0.061 against 0.953. The gap has at least two parts: the paper does not report its training length, which moves recall strongly (stopping early gives recall 0.99 at precision 0.87), and sessions of only 2 or 3 keys, where the model has almost no context and how many are caught changes with the seed (recall 0.47 to 1.00). We did not tune any setting on test labels."

**Other reference points (for context only, not like-for-like).**

| Source | Data and setting | Precision | Recall | F1 |
|---|---|---|---|---|
| deep-loglizer paper (Chen et al. 2021, Table 2, LSTM, no semantics) | HDFS, first 80% of sessions in time order for training, k = 10 | 0.960 | 0.928 | 0.944 |
| deep-loglizer code as shipped, its own test set (E3) | DeepLog split; test set 25% abnormal; epoch and k chosen on test labels | 0.991 | 0.996 | 0.994 |
| Same shipped model, full test set, its chosen k = 5 (E3) | DeepLog split, 570,204 sessions | 0.912 | 0.996 | 0.952 |

### 10.7 Files produced

| File | Where | Checked |
|---|---|---|
| Trained models | `results/E*/model.ckpt` (on Kaggle only; left out of the zip) | n/a |
| Run logs, parameters, metrics, history, g sweep | all 21 `E1` and `E4` run folders in the zip | ☑ 21 `metrics.json` in the zip |
| Predictions for Person 1 | `results/E1_seed42/predictions_g9.csv` (570,204 rows) in the zip | ☐ file not opened yet |
| E3 summary and predictions | `results/E3_shipped/` in the zip | ☑ |
| g plot | `results/E2_g_plot.png` | ☐ not made (the E2 table exists in 10.3) |
| O1 scripts | `scripts/apply_o1.py`, `o1_checks.py`, `short_split.py`; `run_deeplog.py` now has `--pad` and sets `PYTHONHASHSEED` itself; cells in `Kaggle_O1_Cells.md` | ☑ run on Kaggle (11 Dec) |

### 10.8 Short sessions and extra option O1 (left padding), 11 Dec

**Question.** Recall is the weak side. Sessions with 10 keys or fewer get one window, padded on the right, so the LSTM's last step falls on padding. Does padding on the left (O1) fix recall?

**Method.** One switch (`--pad left`, patch `apply_o1.py`); everything else identical. Same seed, `PYTHONHASHSEED` = seed (so the key order is the same in a pair), full test set (570,204 sessions), g = 9, Kaggle T4. Seeds 42, 43, 44, right and left. `short_split.py` splits the abnormal sessions into short (at most 10 keys) and longer. Checks: `o1_checks.py` passed; the right-padding seed 42 run reproduced the T9 counts exactly.

| Seed | Padding | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 42 | right | 13,501 | 590 | 3,337 | 0.958 | 0.802 | 0.873 |
| 42 | left (O1) | 11,882 | 430 | 4,956 | 0.965 | 0.706 | 0.815 |
| 43 | right | 13,770 | 867 | 3,068 | 0.941 | 0.818 | 0.875 |
| 43 | left (O1) | 13,808 | 1,076 | 3,030 | 0.928 | 0.820 | 0.871 |
| 44 | right | 14,707 | 628 | 2,131 | 0.959 | 0.873 | 0.914 |
| 44 | left (O1) | 12,099 | 594 | 4,739 | 0.953 | 0.719 | 0.819 |
| **Mean** | right | | | | 0.953 | 0.831 | **0.887** |
| **Mean** | left (O1) | | | | 0.949 | 0.748 | **0.835** |

**Short and longer abnormal sessions** (6,193 short, nearly all with 2 or 3 keys; 10,645 longer; seed 42 left not split):

| Run | Recall on short | Recall on longer | Misses that are short |
|---|---|---|---|
| right, seed 42 | 0.789 | 0.809 | 39% |
| right, seed 43 | 0.532 | 0.984 | 94% |
| right, seed 44 | 1.000 | 0.800 | 0% |
| left, seed 43 | 0.532 | 0.988 | 96% |
| left, seed 44 | 0.470 | 0.863 | 69% |

**Result.**
1. **O1 does not help.** F1 is lower with left padding in all three seeds (change -0.058, -0.004, -0.095; mean -0.052). With three seeds and this much spread I cannot say left padding truly hurts, but it clearly does not improve recall.
2. **How many short anomalies are caught depends on the seed.** Recall on the 2- and 3-key sessions ranges from 0.47 to 1.00 across runs, and with seed 43 they make up 94% of the misses, with seed 44 none. This is a large part of the run-to-run recall spread (0.72 to 0.87). Recall on longer sessions ranges from 0.80 to 0.99.
3. **So neither group is always the weak one.** In every run something is missed, but where changes with the seed. The earlier CPU observation (short sessions about 58% of misses, longer-session recall about 0.80) held for those CPU runs only and should not be generalised.
4. **Why (not proven):** a 2- or 3-key session has only 1 or 2 real keys before padding, so whether its last key falls in the top 9 is decided by how that particular training run handles the start of a session. The model sees few such starts in training.
5. **Fixed hash seed raises the mean.** The three right-padding runs (mean F1 0.887, SD about 0.023) are higher than the three E1 runs with random key orders (mean 0.855). Both are below the paper's 0.953, and recall (0.83) is the gap.

**Limits.** Three seeds, one learning rate. Left padding also changes the single padded tail window that every training session contributes, so each run trains a different model; the comparison tests the padding side in the whole pipeline, not in the test windows alone. The paper does not say how it handled short sessions.

**Files.** `results/O1_right_s4x`, `results/O1_left_s4x` in `o1_results.zip` (9.4 MB, with the scripts); cells in `Kaggle_O1_Cells.md`.

### 10.9 Training-length sweep with fixed epochs (sensitivity, 12 Dec)

**Question.** The paper does not state its number of epochs, and E4 showed that it moves recall strongly (11 epochs: recall 0.99, precision 0.87; best validation epoch, about 100: precision 0.95, recall 0.83). Where between the two does the paper's result lie?

**Method.** Same code and settings as E1 (right padding, one-hot, 2 x 64, h = 10, g = 9, Adam, lr 0.001, batch 1,024, `PYTHONHASHSEED` = seed), but a **fixed number of epochs with no early stopping**: 8, 15, 30 and 50, seeds 42, 43, 44, so 12 runs, Kaggle T4, full test set. The four epoch counts were fixed before running and all four are reported. They were chosen knowing E4, so they are not blind.

| Epochs | Precision | Recall | F1 | FP | FN | F1 per seed (42, 43, 44) |
|---|---|---|---|---|---|---|
| 8 | 0.865 | 0.927 | 0.893 | 2,419 | 1,235 | 0.929, 0.928, 0.822 |
| 15 | 0.879 | 0.952 | 0.913 | 2,209 | 814 | 0.951, 0.862, 0.926 |
| 30 | 0.920 | 0.901 | 0.907 | 1,324 | 1,674 | 0.823, 0.943, 0.955 |
| **50** | **0.943** | **0.944** | **0.943** | **981** | **940** | 0.942, 0.956, 0.930 |
| Paper | 0.946 | 0.959 | 0.953 | 833 | 619 | |
| E1 / O1 baseline (about 100 epochs, best validation) | 0.953 | 0.831 | 0.887 | 695 | 3,000 | 0.873, 0.875, 0.914 |

Raw counts (TP / FP / FN), seeds 42, 43, 44. 8 epochs: 16,699 / 2,420 / 139; 16,694 / 2,434 / 144; 13,416 / 2,402 / 3,422. 15: 16,646 / 1,510 / 192; 14,728 / 2,586 / 2,110; 16,697 / 2,531 / 141. 30: 12,609 / 1,212 / 4,229; 16,711 / 1,890 / 127; 16,172 / 869 / 666. 50: 15,650 / 728 / 1,188; 16,676 / 1,383 / 162; 15,369 / 833 / 1,469.

**Result.**
1. **Training length is the main lever.** With a fixed 50 epochs the mean is precision 0.943, recall 0.944, F1 0.943 (SD 0.013), within 0.003, 0.015 and 0.010 of the paper. The three 50-epoch runs span F1 0.930 to 0.956; the paper's 0.953 lies inside that range.
2. **The curve is noisy.** Mean F1 is not monotonic (0.893, 0.913, 0.907, 0.943) and single runs swing a lot (at 30 epochs seed 42 has recall 0.749, seed 43 has 0.992). Only the 50-epoch row has a small spread, and only three seeds were run.
3. **Why recall was low in E1.** Training to the best validation loss (about 100 epochs) makes the model confident about normal patterns, so precision rises (0.953) but recall falls (0.83). The paper's numbers are consistent with a shorter fixed training.

**What this does and does not show.** 50 epochs is the best of four counts judged on test results, so it is a **sensitivity result, not a reproduction**: it shows what the paper's unreported training length may have been. The E1 result (validation-based stopping, nothing tuned on test labels) stays the main faithful result, with F1 0.855 (random key order) or 0.887 (fixed key order). Wording for the report: "Fixing training at 50 epochs, a value found after seeing test results, gives precision 0.943, recall 0.944 and F1 0.943 (mean of three runs), close to the paper; stopping on validation loss instead gives recall 0.83."

**Files.** Run folders `results/S_ep{8,15,30,50}_s{42,43,44}` on Kaggle (not yet downloaded; the table above is the record).

---

## 11. Notes for the report

**Section 5.4 (DeepLog implementation), about 300 words.** Cover:
1. **What and why:** DeepLog is the Era 3 representative, the first LSTM model for log anomaly detection.
2. **Software:** deep-loglizer (Chen et al., 2021). The authors released no code.
3. **Data:** the authors' HDFS key sequences (4,855 training, 553,366 + 16,838 test sessions).
4. **Changes:** the list C1–C9 in one short table or sentence, with the test-set tuning fix first.
5. **Results:** E1 against the paper, with the g plot.
6. **Deviations:** 16,838 vs 15,200 abnormal; PyTorch vs Keras; learning rate and epochs not stated in the paper; log key model only.

**Findings to state in the report (all in section 10):**
- Faithful DeepLog at g = 9: precision 0.957, recall 0.776, F1 0.855 ± 0.061 (3 seeds); paper 0.946 / 0.959 / 0.953.
- Training length changes the precision/recall balance; the paper does not state its epochs (E4).
- The shipped code's reported F1 (0.994) drops to 0.952 on the full test set (E3).

**Era 3 literature points this run supports:**
- **First of its kind:** Chen et al. (2021) call DeepLog "the first work to employ LSTM for log anomaly detection".
- **Unsupervised:** DeepLog learns only from normal data, and needs less than 1% of it.
- **Main weakness:** a key the model never saw is always an alarm, which is why normal sessions with keys 20, 27 and 28 cause false alarms. The paper's own BGL test shows the same problem: a 38–40% false positive rate without online training. This links forward to LogRobust and Era 4, which handle unstable and unseen logs better.
- **Evaluation weakness in the field:** E3 shows how much a toolkit's evaluation setup can change the reported score. Le and Zhang (2022) examine evaluation-setup problems across deep learning log methods; check their exact points before citing them.

---

## 12. Risks

| Risk | Effect | What to do |
|---|---|---|
| Not enough RAM | Crash in feature building | C9 chunks; check `!free -g` first |
| Kaggle session ends or times out | Results lost | Save to `/kaggle/working`, zip and download after each experiment |
| Internet off in Kaggle | Clone fails | Turn Internet on (needs phone verification), or upload the three data files as a Kaggle dataset |
| Someone runs `pip install -r requirements.txt` | Breaks PyTorch | Don't; Kaggle's own packages work |
| A fixed seed does not repeat the same numbers | Questions in the viva about reproducibility | Known cause (key order from a string set, T9); run with `PYTHONHASHSEED` fixed to repeat a run; report mean ± SD over 3 runs |
| Results far from the paper | Weak comparison | Run the checks in section 9; report the gap honestly with likely reasons |
| Learning rate or epoch choice changes results | Questions in the viva | O3 shows the effect; the choice is written down in 6.2 |
| Group wants BGL for the shared table | Extra run | O4 after E1–E3; agree first |
| wuyifan18 repo disappears | No data | Keep a copy of the three files in the group folder now |

---

## 13. Decisions

| Date | Decision | Why |
|---|---|---|
| 4 Dec | Base code: deep-loglizer, changed to follow DeepLog | Group choice; the paper is the reference |
| 4 Dec | Data: the authors' released HDFS key sequences | Matches the paper's training and test counts |
| 4 Dec | Test on all 16,838 abnormal sessions | The 1,638 the paper excluded can't be identified |
| 4 Dec | Platform: Kaggle notebook, GPU T4 x2, one GPU per run | Person 4's available hardware; the model is too small to need two GPUs |
| 5 Dec | The faithful result is reported at g = 9 as the mean of 3 seeds; the g sweep is a sensitivity table only | Choosing g from test labels is the flaw we remove |
| 5 Dec | No further optional runs (O1, O2, O4) | Time; a new run could change numbers already used in the report |
| 12 Dec | Fixed-epoch sweep (8, 15, 30, 50 epochs x 3 seeds) reported as a sensitivity result, not as the faithful result | Test results were seen before 50 was singled out; E1 stays the main result |
| 11 Dec | O1 built and run as a diagnostic, kept separate from E1 | The short-session finding made it worth one test; the E1 numbers are not changed. Result: no help |
| 5 Dec | E3 kept at one seed | Time; stated in the report as a limitation |
| | (add more here) | |

---

## 14. Progress log

| Date | What happened | Who |
|---|---|---|
| 4 Dec | Plan written and checked; repo, data and code behaviour verified by running (section 15) | Person 4 with Claude |
| 4 Dec | Correction: the DeepLog paper does evaluate BGL (section 5.3, Figure 10). Earlier advice said it didn't. O4 updated. | Person 4 with Claude |
| 4 Dec | Platform set to Kaggle T4 x2; section 8.2 rewritten for Kaggle | Person 4 with Claude |
| 4 Dec | Notebook created. Cells 1–3 ran: machine recorded, repos cloned (deep-loglizer at 1069a1e), data counts 4,855 / 553,366 / 16,838 all OK. Cell 4 gave a NameError only because `torch` wasn't imported in it (my mistake); fixed in the GPU check cell. | Person 4 with Claude |
| 4 Dec | Wrote and tested the scripts (`deeplog_data.py`, `apply_fixes.py`, `run_deeplog.py`, `unit_checks.py`); unit checks T3–T6 pass. | Claude |
| 4 Dec | Full sandbox runs E1 seeds 42/43/44 on CPU: F1 at g = 9 = 0.824 / 0.813 / 0.664, below the paper's 0.953; g = 5 gives 0.935–0.954. Reported as a finding (section 10.2). One full run takes about 4–5 minutes on CPU (about 1.4 s per epoch, 95–131 epochs, test about 90 s), far less than the 1–1.5 h I estimated earlier, which was too pessimistic. | Claude |
| 4 Dec | Kaggle cells 5 to 9 run. Unit checks T3–T6 pass on Kaggle. E1 on a T4, 3 seeds: F1 at g = 9 = 0.822 / 0.926 / 0.819 (mean 0.855 ± 0.061; paper 0.953); at g = 5 F1 0.947. One run took about 2 minutes (26–44 s training, about 67 s testing). | Person 4 with Claude |
| 4 Dec | E3 run on Kaggle (seed 42). Shipped code reports F1 0.994 on its own 50k + 16,838 test set; the same model on the full test set gives 0.952 at its chosen k = 5 and 0.9475 at g = 9. Our paper-style E1 model (mean 0.855) is below the shipped model at g = 9. Cause not yet tested (section 10.4). | Person 4 with Claude |
| 5 Dec | E4 on Kaggle (6 variants x 3 seeds). Training length is the one clear factor: at most 11 epochs gives recall 0.992 and precision 0.870 (F1 0.927) in all seeds; training to the best validation epoch gives F1 0.82–0.93 with high seed spread. Single changes to lr, embedding, direction, size are within noise. Shipped-like in our pipeline: 0.891 ± 0.068. So the shipped E3 figure of 0.9475 is partly a favourable seed and partly its test-based choice of epoch. | Person 4 with Claude |
| 4 Dec | Re-ran my earlier checks (windows, fit without test set, one-hot input, memory) on Kaggle's package versions (torch 2.11, numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1): same behaviour as before, so the code changes in section 6 still apply. | Claude |
| 11 Dec | T9 failed (same seed, different numbers on both GPU and CPU). Cause: key-to-id mapping built from a string set whose order changes per process. Fixed hash seed made two CPU runs identical. Existing E1 to E4 numbers stay valid as samples; section 10.1 has the caveat. | Person 4 with Claude |
| 11 Dec | T9 closed: on the Kaggle T4, two runs with seed 42 and `PYTHONHASHSEED=42` gave identical counts (F1 0.873). | Person 4 with Claude |
| 11 Dec | O1 (left padding) run on Kaggle, 3 seeds, paired with right padding: F1 lower with left padding in 3 of 3 (mean 0.835 against 0.887). Recall on short sessions swings 0.47 to 1.00 with the seed. `run_deeplog.py` now fixes the hash seed itself. | Person 4 with Claude |
| 12 Dec | Epoch sweep run on Kaggle (12 runs): 8, 15, 30, 50 epochs give mean F1 0.893, 0.913, 0.907, 0.943; 50 epochs gives P 0.943, R 0.944, close to the paper. Section 10.9. | Person 4 with Claude |
| 11 Dec | Status review: implementation complete; open items listed in section 16. Comparison with the paper written up in section 10.6. | Person 4 with Claude |
| | | |

---

## 15. How this plan was verified (4 Dec 2026)

Each fact was checked twice, against two different things:

| Fact | First check | Second check |
|---|---|---|
| Paper settings g = 9, h = 10, L = 2, α = 64 | Paper text, section 5.1 | Figure 8 varies the same four parameters around these values |
| Paper's BGL settings and false positive rates | Paper section 5.3.2 | Figure 10 caption and text |
| HDFS origin and labelling | Xu et al. (2009) text | Xu et al.'s node table (203 nodes) |
| Paper training and test counts | Paper Table 3 | Counted lines in the released files: they match, and 15,200 + 1,638 = 16,838 |
| Paper FP and FN (833, 619) | Paper Table 4 | Recomputed precision, recall and F1 from them |
| Repo picks the best k on test data | Read `base_model.py` lines 241–254 | Ran it: it returned k = 4 for topk = 9 |
| Repo picks the best epoch on test data | Read `fit()` lines 308–322 | Ran it without a test set: it crashed |
| Repo LSTM is bidirectional, 128 units | Read `lstm_demo.py` defaults | Read `lstm.py` line 85 |
| Window and padding behaviour | Read `preprocess.py` lines 178–200 | Ran a 12-key and a 3-key toy session |
| One-hot input works | Read `Embedder` in `base_model.py` | Built the model and checked the frozen identity weights |
| Speed and memory | Timed 1 epoch and 22,000 test sessions | Measured RAM for 100,000 test sessions |
| `load_HDFS_id` caps the test set | Read `dataloader.py` lines 266 and 272 | Matched against the file sizes (553,366 normal) |

**Not verified (updated 11 Dec):** the downloaded predictions file itself; the cause of the recall gap to the paper. The DeepLog authors' original data page, which couldn't be opened from here. The file counts matching the paper exactly is the evidence that the files are theirs.

---

## 16. What is left to do (as of Fri 11 Dec 2026)

Submission is on 16 Dec (corrected by Person 4 on 12 Dec; I had 12 Dec in earlier versions); viva date to be confirmed (earlier versions said Mon 14 Dec). Order is by what hurts most if missed.

### 16.1 Implementation

| # | Item | Why | Time | Done |
|---|---|---|---|---|
| 1 | Hand `E1_seed42/predictions_g9.csv` to Person 1 | Their shared evaluation needs it (P5) | 5 min | ☐ |
| 2 | T9: confirm on the Kaggle GPU that two runs with `PYTHONHASHSEED=42` give identical numbers | Lets you state in the viva that a run is repeatable once the hash seed is fixed | 5 min | ☑ identical (11 Dec) |
| 3 | Open the downloaded predictions file once: 570,204 rows, no duplicate IDs (T8) | Confirms the file Person 1 receives is complete | 2 min | ☐ |
| 4 | Keep `deeplog_results.zip` and the plan file together somewhere safe | All logs and numbers behind the report tables | 1 min | ☐ |
| 5 | Draw the g plot (E2 table to a figure), if the report has room | Drawn for the comparison PDF (`report/g_sweep.png`); ask for the file if you want it on its own | 10 min | ☑ |
| 6 | O1 (left padding) | Tests the short-session quirk | 20 min Kaggle | ☑ Kaggle, 3 seeds: no help (10.8) |
| 6a | Epoch sweep (fixed epochs, 3 seeds) | Shows what training length does to recall | 20 min Kaggle | ☑ 12 Dec (10.9) |
| 6b | O2 (window size), E3 with 3 seeds, O4 (BGL) | Not needed for the brief; decided against (section 13) | | ☐ skipped |

### 16.2 Writing and viva (not implementation, listed so nothing is lost)

| # | Item | Source in this file | Done |
|---|---|---|---|
| 7 | **Small comparison report** (paper vs ours): table, g plot and analysis of section 10.6 | 10.1, 10.2, 10.3, 10.6 | ☑ `DeepLog_Results_vs_Paper.pdf` (one page, 11 Dec; wording updated for O1) |
| 8 | Report section 5.4 (about 300 words) and Era 3 notes | Sections 10 and 11 | ☐ overdue |
| 9 | Viva pack: the commands to run (section 8.4 plus `run_deeplog.py` flags), one page on what was built, the key numbers, the known limits | Sections 6, 10, 12 | ☐ overdue |
| 10 | Viva answers to prepare: why not tuned on test (C5, C6); why g = 9 is reported though g = 5 scores higher; why the E3 figure of 0.994 is misleading; what training length does (E4); what is not implemented (parameter-value model, workflow model, online update) | Sections 1, 10.4, 10.5, 10.6 | ☐ |

