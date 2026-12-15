# PCA (Xu et al., SOSP 2009): splits, counts and metrics

This page lists, for each dataset, the data split used, the counts in each part and the metrics obtained:

- **HDFS, paper replication:** PCA as in the 2009 paper.
- **HDFS, comparison with LogLLM:** PCA trained and tested on LogLLM's split.
- **BGL, comparison with LogLLM:** PCA trained and tested on LogLLM's BGL split.

All metrics are at block level (HDFS) or window level (BGL), with "anomaly" as the positive class:
precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R).
Every confusion matrix below was recounted from the saved per-block predictions and checked with scikit-learn.

PCA settings in every run: TF-IDF as defined in the paper (unless marked "Raw"), mean-centring, k = smallest number of principal components covering 95% of the variance, threshold Qα from the Q-statistic with α = 0.001. No labels are used in training.

---

## 1. HDFS

All HDFS runs use the same logs: the HDFS data of Xu et al. (2009), which LogHub distributes as HDFS_v1 and LogLLM also uses. LogHub's copy has the same 575,061 blocks with the same labels (checked block by block). The authors' release has 78 extra rows, caused by a parser glitch that attached exception text to 60 block IDs.

### 1.1 Paper replication (original protocol, no split)

As in the paper, PCA is fitted on all blocks and the same blocks are scored. There is no train/test split.

**Data**

| Input | Rows | Normal | Anomalous | Labels |
|---|---|---|---|---|
| Authors' released matrix (`200nodes/rawTFVector.txt`) | 575,139 | 558,223 | 16,916 | Authors' `mlabel.txt` (with categories) |
| Matrix rebuilt from the raw log (`offline_parse.bat`) | 575,061 | 558,223 | 16,838 | Same labels, one row per block |

| Split | Blocks used to fit PCA | Blocks scored |
|---|---|---|
| None (as in the paper) | All (575,139 or 575,061) | The same blocks |

**Metrics**

| Run | k | Qα | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 2009 paper, Table 7 TF-IDF (computed from its counts) | –* | – | 16,808 | 1,746 | 556,477 | 108 | 0.9059 | 0.9936 | 0.9477 |
| **Authors' matrix, TF-IDF** | 5 | 0.1271 | **16,810** | **1,748** | **556,475** | **106** | **0.9058** | **0.9937** | **0.9477** |
| Rebuilt matrix, TF-IDF | 5 | 0.1200 | 16,737 | 1,748 | 556,475 | 101 | 0.9054 | 0.9940 | 0.9477 |
| 2009 paper, Table 7 Raw (computed from its counts) | – | – | 10,217 | 1,797 | 556,426 | 6,699 | 0.8504 | 0.6040 | 0.7063 |
| Authors' matrix, Raw | 5 | 0.0049 | 10,509 | 1,710 | 556,513 | 6,407 | 0.8601 | 0.6212 | 0.7214 |

\* The paper does not state k for its TF-IDF run. Its Table 5 gives k = 4 for the plain message-count matrix, and the replication also gets 4 there. With TF-IDF, the replication needs 5 components to reach 95%.

The paper reports only counts (detected and false positives). Its precision, recall and F1 above are computed from those counts: TN = 575,139 − 16,916 − FP, FN = 16,916 − TP.

Source files: `logm-master/java/results/table7_norm3.txt`, `table7_norm1.txt`, `parsed/table7_norm3.txt`, per-block decisions in `detection_norm*.txt`.

**What was changed in the authors' code (`logm`) to reproduce the paper**

The authors' released code did not run the HDFS experiment offline, and its TF-IDF differed from the paper. Every change is marked in the code with `SOSP'09 replication` or `REPLICATION`.

| What | Problem in the released code | Change | Files |
|---|---|---|---|
| **TF-IDF** (main fix) | `TFIDF.java` sums the counts to get df (df_j = Σ y_ij) instead of counting the blocks that contain message type j, which makes the IDF negative for common messages. It also divides rows by an integer-truncated row sum instead of the vector length. The released version gives 12,586 detected and 4,600 false positives; the paper reports 16,808 and 1,746. | Added the paper's definition as normalization option 3: w_ij = y_ij · log(n / df_j), with df_j = number of blocks containing type j, then divided by the vector length. The original method (option 2) is kept unchanged. | `src/pca/TFIDF.java` (methods added), `src/pca/PCA.java` (constant `NORMALIZE_TFIDF_PAPER = 3`), `src/pca/PCATrain.java` and `src/pca/PCADetection.java` (`case 3`) |
| PCA run (paper step 4) | `PCATrain` and `PCADetection` are hard-coded to the online demo's files | New driver that calls them unchanged with the paper's settings (α = 0.001, 95% variance) | New `src/offline/RunPCA.java` |
| Released matrix format | The released `rawTFVector.txt` layout is not the one `PCATrain` reads; 78 rows have exception text after the block ID | New converter: adds the dummy timestamp `PCATrain` expects, strips the extra text, keeps all 575,139 rows as in the paper | New `src/offline/PrepareMatrix.java` |
| Table 7 scoring | The demo's scorer merges duplicate block IDs, so it counts up to 78 fewer anomalies than the paper | Per-row scoring in the Table 7 layout; category codes in `mlabel.txt` mapped to Table 7's rows by matching their counts | In `RunPCA.java` |
| Parsing and counting (paper steps 2–3) | Only available as a Hadoop map-reduce job | Local driver around the authors' parser (`LogParserImpl`, `SrcIndex`): parses the raw log, groups by block ID, counts the 29 message types, reports Table 6 | New `src/offline/ParseHDFSLog.java` |
| Decision tree (Figure 7) | Missing | Follows the paper's procedure: trained on PCA's own normal/abnormal decisions over the 29 message counts. The paper names only the tool (RapidMiner), not the algorithm; we used Weka J48 (C4.5), which is bundled with the authors' code. The minimum leaf size of 100 is our choice. The tree agrees with PCA on 99.99% of blocks (575,082 of 575,139, on the training data). It uses all five Figure 7 messages recorded in the replication (Received block, blockMap updated, Unexpected error trying to delete, Redundant addStoredBlock, Receiving empty packet) with the same thresholds, plus two others (Served block, Got exception while serving). The root split does not match: the paper's top two splits come in the other order. | New `src/offline/DecisionTreeVis.java` |
| Configuration | `config.xml` pointed to a file not in the release (`proj_hadoop_demo.xml`) | Software set-up only, not described in the paper: a new project file replaces the missing `proj_hadoop_demo.xml` so that the authors' parser can find the HDFS log format and the message-template index (`SrcIndex`). It does not change the method or the results. | `conf/config.xml`, new `conf/proj_hdfs_sosp09.xml` |
| Build | An unused import of a JDK 6 class no longer compiles | Import commented out; no change in behaviour | `src/index/LogLineMatcher.java` |
| "Raw" column setting | The paper doesn't say how "Raw" was prepared | Each count divided by the row total (normalization 1, `NORMALIZE_TF`), which best reproduces the paper's per-category pattern. Plain counts give about 3,300 detected and 13,700 false positives. This is a choice, not a documented setting. | – (setting only) |

Not re-run: paper step 1 (source-code analysis), which needs Eclipse JDT and the Hadoop 0.18 source. Its shipped output, `SrcIndex`, is used instead.

### 1.2 Comparison with LogLLM (LogLLM's split)

PCA is fitted on LogLLM's training blocks only and scored on LogLLM's test blocks, the same blocks LogLLM is scored on. PCA's input is built from LogLLM's `train.csv` and `test.csv`: every message is parsed with the authors' 2009 parser and counted per block. This input is identical to the replication's rebuilt matrix (verified row by row, and the no-split run on it gives exactly the rebuilt-matrix result above).

**Split** (LogLLM, `prepareData/session_window.py`)

| | Value |
|---|---|
| Grouping | By block ID (session window) |
| Split type | Random, 80% train / 20% test |
| Seed | `random_state=42` |
| Labels | LogHub `anomaly_label.csv` (normal / anomaly) |

**Counts**

| Part | Blocks | Normal | Anomalous | Anomaly rate | Log messages |
|---|---|---|---|---|---|
| Train | 460,048 | 446,663 | 13,385 | 2.91% | 8,942,894 |
| Test | 115,013 | 111,560 | 3,453 | 3.00% | 2,232,735 |
| Total | 575,061 | 558,223 | 16,838 | 2.93% | 11,175,629 |

No block is in both parts. LogLLM's paper (Table I) reports 13,497 anomalous training and 3,341 anomalous test blocks for its own split. The seed-42 split above has the same sizes but a different assignment of blocks, so its anomaly counts differ.

**Metrics** (115,013 test blocks)

| Model | Labels used in training | Training blocks | k | Qα | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **PCA (2009)** | None | 460,048 | 5 | 0.1194 | **3,434** | **345** | **111,215** | **19** | **0.9087** | **0.9945** | **0.9497** |
| LogLLM (2024)† | Yes | Authors' split | – | – | 3,453 | 27 | 111,533 | 0 | 0.9922 | 1.0000 | 0.9961 |

† LogLLM's row comes from the team's run of the released checkpoint (`hdfs-replication`, `eval_final.log`). That checkpoint was trained on the authors' own split, so it has probably seen many of these test blocks; its score is an upper bound.

PCA run time: training 3.5 s, detection 1.1 s (8-core Windows PC, Java 21), after parsing the CSVs (about 18 min).

Check run, PCA fitted and scored on all 575,061 blocks built from LogLLM's CSVs: k = 5, Qα = 0.1200, TP 16,737, FP 1,748, P 0.9054, R 0.9940, F1 0.9477. This is identical to the rebuilt-matrix replication.

Source files: `logm-master/java/results/common/common_report_norm3.txt`, per-block predictions in `common/pca_common_predictions_norm3.csv`, check run in `common/all_blocks/`.

**What was changed for the comparison with LogLLM**

The PCA method and the replication's code paths stay as they are. The comparison adds new files, plus two small additions to existing ones.

| What | Change | Files |
|---|---|---|
| Input from LogLLM's data | New driver that reads LogLLM's `train.csv` / `test.csv`, splits each block's `Content` back into messages, parses each with the authors' parser (with a fixed Hadoop-format header in front, because LogLLM kept only the message text) and counts the 29 message types per block. Gives one matrix for training and one for test. | New `src/offline/ParseLogLLMSessions.java` |
| Train / test separation | New driver: fits PCA (`PCATrain`, unchanged) on the training matrix only, then scores the test matrix (`PCADetection`, unchanged) with the saved model. Reports TP, FP, TN, FN, P, R, F1, k, Qα and run time, and saves a prediction per block. | New `src/offline/RunPCACommon.java` |
| Report values | Three read-only getters (k, Qα, normalization), so the report can print them. Nothing existing changed. | `src/pca/PCA.java` (added) |
| Eigen-decomposition | Fallback to the symmetric solver when the general one fails or returns eigenvalues out of order (needed for BGL, see section 2). The HDFS common run takes this path; its 115,013 decisions and all metrics are identical to the original solver's. The replication runs keep the original path, byte-for-byte identical. | `src/pca/PCATrain.java` |
| Run script | Parses both CSVs, runs the no-split check and the common run | New `offline_common.bat` |

Unchanged from the replication: parser and templates (`SrcIndex`), the 29 message types, TF-IDF (option 3), k at 95%, Q-statistic at α = 0.001.

---

## 2. BGL (comparison with LogLLM)

The 2009 paper did not use BGL. BGL has no block-like identifier and no available source code, so PCA's preprocessing is replaced:

- **Message types:** from Drain (drain3; depth 4, similarity 0.5, `core.<n>` masked, as in LogPAI's BGL benchmark), learned from training messages only.
- **Grouping:** LogLLM's windows of 100 messages.

The detection stage is unchanged: paper TF-IDF, k at 95%, Q-statistic at α = 0.001.

**Split** (LogLLM, `prepareData/sliding_window.py`, rebuilt with `bgl/make_logllm_bgl_split.py`)

| | Value |
|---|---|
| Source | LogHub BGL, 4,747,963 lines |
| Lines kept | 4,713,493 (34,470 lines don't match LogLLM's BGL format regex and are dropped, as in LogLLM) |
| Message label | Anomalous if the line's alert tag is not `-` |
| Grouping | Fixed windows of 100 consecutive messages, step 100 |
| Window label | Anomalous if any message in it is anomalous |
| Split type | Chronological: first 80% of messages for training, last 20% for test (no randomness) |

**Counts** (identical to LogLLM's paper, Table I)

| Part | Windows | Normal | Anomalous | Anomaly rate | Log messages | LogLLM paper |
|---|---|---|---|---|---|---|
| Train | 37,708 | 33,699 | 4,009 | 10.63% | 3,770,794 | 37,708 / 4,009 ✅ |
| Test | 9,427 | 8,610 | 817 | 8.67% | 942,699 | 9,427 / 817 ✅ |
| Total | 47,135 | 42,309 | 4,826 | 10.24% | 4,713,493 | 47,135 ✅ |

**Message types (Drain)**

| | Value |
|---|---|
| Templates learned from training messages | 981 (plus 1 column for unseen messages) |
| Test messages matching no training template | 425,749 of 942,699 (45.16%) |
| Test windows containing such a message | 4,048 of 8,610 normal, 642 of 817 anomalous |

Most unseen messages are two periodic statistics messages that appear only in the later part of the log (135,092 each). With the paper's TF-IDF, a type never seen in training gets weight 0, so these messages do not influence PCA's decision.

**Metrics** (9,427 test windows)

| Model | Labels used in training | k | Qα | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| **PCA (2009 detector), our run** | None | 48 | 0.0729 | **302** | **254** | **8,356** | **515** | **0.5432** | **0.3696** | **0.4399** |
| LogLLM (2024), from its paper‡ | Yes | – | – | – | – | – | – | 0.861 | 0.979 | 0.916 |

‡ LogLLM's BGL result is quoted from its paper (Table II), which uses this exact split. It has not yet been run by the team; the paper gives no confusion matrix.

PCA run time: training 421 s, detection 25 s (8-core Windows PC, Java 21), after Drain parsing (about 4.5 min).

Source files: `logm-master/java/results/bgl/common_report_norm3.txt`, per-window predictions in `bgl/pca_common_predictions_norm3.csv`, Drain statistics in `bgl/matrix.txt`, templates in `bgl/templates.tsv`.

**What was changed for BGL**

| 2009 step | HDFS | BGL | Changed? |
|---|---|---|---|
| 1. Message templates from source code | Hadoop source → `SrcIndex` | No BGL source code available | **Replaced** by Drain |
| 2. Parse messages | Authors' parser | Drain (drain3; depth 4, similarity 0.5, `core.<n>` masked), templates learned from training messages only; test messages assigned with the same similarity rule, or counted as unseen | **Replaced** |
| 3a. Group by identifier | Block ID | No identifier; LogLLM's windows of 100 messages | **Replaced** |
| 3b. Count message types per group | 29 types | 981 Drain types + 1 "unseen" column | Same idea |
| 4. TF-IDF, mean-centring, PCA (k at 95%), Q-statistic (α = 0.001), SPE rule | ✅ | ✅ | **Unchanged** |
| Labels in training | None | None | **Unchanged** |

| What | Change | Files |
|---|---|---|
| Split | Rebuilds LogLLM's BGL `train.csv` / `test.csv` from LogHub's `BGL.log`, following LogLLM's `sliding_window.py` and `helper.py` step by step | New `bgl/make_logllm_bgl_split.py` |
| Message types and matrices | Drain parsing and message count matrices in the format `PCATrain` reads | New `bgl/build_bgl_matrix.py` |
| Eigen-decomposition | With 982 columns, the authors' general eigen solver did not converge. The code now falls back to the symmetric solver (the right tool for a covariance matrix), sorted largest first. This is a numerical fix, not a change of method. | `src/pca/PCATrain.java` |
| PCA run | `RunPCACommon` reused unchanged (only its report title made generic) | `src/offline/RunPCACommon.java` |
| Run script | Runs the split, the Drain matrices and PCA | New `offline_bgl.bat` |

This is the 2009 **detector** applied to BGL with standard preprocessing, not the full 2009 system, whose steps 1–3 cannot be applied to BGL.

---

## 3. Summary

| Dataset | Protocol | Test units | PCA P | PCA R | PCA F1 | LogLLM F1 |
|---|---|---|---|---|---|---|
| HDFS | Paper replication (no split, authors' matrix) | 575,139 blocks | 0.9058 | 0.9937 | 0.9477 | – |
| HDFS | LogLLM split (seed 42) | 115,013 blocks | 0.9087 | 0.9945 | 0.9497 | 0.9961 |
| BGL | LogLLM split (chronological) | 9,427 windows | 0.5432 | 0.3696 | 0.4399 | 0.916 (paper) |

LogLLM's paper does not evaluate PCA or any traditional method, so there is no published PCA result on these splits to compare with.
