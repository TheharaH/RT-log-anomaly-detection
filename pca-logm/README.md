# Replicating "Detecting Large-Scale System Problems by Mining Console Logs" (SOSP 2009)

This repository reimplements the PCA-based log anomaly detection method of

> W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. *Detecting Large-Scale System Problems by Mining Console Logs*. Proc. 22nd ACM Symposium on Operating Systems Principles (SOSP), 2009.

It is built on the authors' own code release (`logm`). Where parts were missing or differed from the paper, they were added or fixed following the paper. The experiment replicated is the **HDFS experiment** (paper Section 6.3): log parsing, message count vectors, PCA detection and the decision tree visualization.

**Result in one line:** the paper's main result (PCA with TF-IDF) is reproduced. We detect **16,810** of 16,916 labelled anomalies with **1,748** false positives; the paper reports 16,808 and 1,746.

---

## Repository layout

```
.
├── 200nodes/                   HDFS dataset released by the authors
│   ├── rawTFVector.txt         message count matrix (575,139 blocks × 29 message types)
│   ├── mlabel.txt              manual labels (normal / anomaly category) per block
│   ├── col_header.txt          the 29 message templates
│   └── nameIndex.txt           block ids
├── demobuild/
│   ├── demo.jar                authors' compiled build (used for classes needing missing libraries)
│   └── data/online1/SrcIndex/  Lucene index of message templates from the Hadoop source (paper step 1 output)
└── logm-master/java/           the authors' Java code + our additions
    ├── src/offline/            NEW: drivers for the offline HDFS experiment
    ├── src/pca/                PCA code (TF-IDF fixed, see below)
    ├── conf/                   configuration (proj_hdfs_sosp09.xml is new)
    ├── lib/                    third-party jars (Lucene, MTJ, Weka, ...)
    ├── offline_build.bat       NEW: compile
    ├── offline_run.bat         NEW: Tables 5 and 7, Figure 7
    ├── offline_parse.bat       NEW: Table 6 and Table 7 on the matrix rebuilt from the raw log
    ├── results/                our output (tables, logs, decision tree)
    ├── REPLICATION_SUMMARY.md  full write-up with every result table
    └── README_SOSP09_REPLICATION.md  paper-step-to-code mapping and settings
```

The folders `logm-master/cpp` and `logm-master/java_bin` of the original release are not used and are not included.

---

## Requirements

- Windows (the run scripts are `.bat` files)
- A JDK, version 8 or newer, on the `PATH` (`java -version` and `javac -version` should work)
- About 8 GB of RAM (the scripts run Java with `-Xmx6g`)

## How to run

Open a Command Prompt in `logm-master\java` and run:

| Step | Command | Time | Produces |
|---|---|---|---|
| 1 | `offline_build.bat` | ~30 s | compiled classes in `bin_offline\` |
| 2 | `offline_run.bat` | ~2 min | Table 5, Table 7 and Figure 7 in `results\` |
| 3 | `offline_parse.bat` (optional) | ~20 min | Table 6 and Table 7 on the rebuilt matrix in `results\parsed\` |

**Step 3 needs the raw HDFS log**, `demobuild/data/online1/lg/sorted.log.gz` (163 MB). It is not in this repository because GitHub does not accept files over 100 MB. It is part of the original `logm` release; put it at that path before running step 3.

### Where to find each result

| File | Content |
|---|---|
| `results/table7_norm3.txt` | Table 7, TF-IDF column |
| `results/table7_norm1.txt` | Table 7, Raw column |
| `results/table7_norm2.txt` | TF-IDF with the original, unchanged `TFIDF.java` (for comparison) |
| `results/log_norm*.txt` | number of principal components k (Table 5) and the threshold Q_α |
| `results/decision_tree.txt`, `.dot` | Figure 7 |
| `results/parsed/table6_parsing.txt` | Table 6, parsing accuracy |
| `results/parsed/table7_norm*.txt` | Table 7 on the matrix rebuilt from the raw log |

The per-block score files (`detection_norm*.txt`, about 40 MB each) are not committed. The scripts regenerate them.

---

## What was missing from the code, and what we did

| Paper step | State of the released code | What we did |
|---|---|---|
| 1. Source code analysis → message templates | Needs Eclipse JDT and the Hadoop 0.18 source, not shipped | Not re-run; used its shipped output (`SrcIndex`) |
| 2. Log parsing | Parser exists, but only with a Hadoop-cluster driver | Added `ParseHDFSLog`: runs the authors' parser locally and reports Table 6 |
| 3. Message count vectors (group by `block_id`) | Only inside a Hadoop map-reduce job | Added to `ParseHDFSLog` |
| 4. PCA: k at 95% variance, Q-statistic, α = 0.001 | Works, but hard-coded to the online demo's files | Added `RunPCA`, which calls the authors' PCA classes unchanged |
| TF-IDF as defined in the paper | `TFIDF.java` differs: df is a sum of counts instead of a count of blocks, and rows are divided by an integer-truncated sum | Added the paper's definition as normalization option 3; the original is kept as option 2 |
| Table 7 evaluation | Built for the online demo; merges duplicate block ids | Added per-category scoring to `RunPCA` |
| Decision tree (Figure 7) | Missing | Added `DecisionTreeVis` (C4.5 / Weka J48) |

Changes to existing files are marked in the code with `SOSP'09 replication` or `REPLICATION`:
`src/pca/TFIDF.java`, `src/pca/PCA.java`, `src/pca/PCATrain.java`, `src/pca/PCADetection.java`, `src/index/LogLineMatcher.java` (removed an unused import that no longer compiles) and `conf/config.xml`.

---

## Results

### Overall status

| Item | Paper | Ours | Status |
|---|---|---|---|
| Table 5: k for HDFS message count | 4 | 4 | ✅ Replicated |
| Table 6: parsing failure rate | 0.121% | 0.003% | 🟡 Partly (only the block-related part of the log is available) |
| Table 7: TF-IDF, authors' matrix | 16,808 detected / 1,746 FP | 16,810 / 1,748 | ✅ Replicated |
| Table 7: TF-IDF, matrix rebuilt from raw log | 16,730 / 1,746 (comparable) | 16,737 / 1,748 | ✅ Replicated |
| Table 7: Raw, authors' matrix | 10,217 / 1,797 | 10,509 / 1,710 | 🟡 Close |
| Table 7: Raw, matrix rebuilt from raw log | 10,139 / 1,797 (comparable) | 10,410 / 16,034 | ❌ Not replicated (see below) |
| Figure 7: decision tree | key rules | same messages and thresholds | ✅ Replicated |
| Darkstar experiment, state ratio vectors | — | — | ⬜ No data / not attempted |

FP = false positives.

### Table 7, TF-IDF column (authors' matrix)

| Anomaly | Actual | Paper | Ours |
|---|---|---|---|
| Namenode not updated after deleting block | 4,297 | 4,297 | 4,297 |
| Write exception client give up | 3,225 | 3,225 | 3,225 |
| Write failed at beginning | 2,950 | 2,950 | 2,950 |
| Replica immediately deleted | 2,809 | 2,788 | 2,788 |
| Received block that does not belong to any file | 1,240 | 1,228 | 1,228 |
| Redundant addStoredBlock | 953 | 953 | 953 |
| Delete a block that no longer exists on data node | 724 | 650 | 652 |
| Empty packet for block | 476 | 476 | 476 |
| Receive block exception | 89 | 89 | 89 |
| Replication monitor timed out | 45 | 45 | 45 |
| Other anomalies | 108 | 107 | 107 |
| **Total detected** | **16,916** | **16,808** | **16,810** |
| **False positives** | | **1,746** | **1,748** |

10 of 11 categories match exactly.

### Table 7, Raw column (authors' matrix)

| Anomaly | Actual | Paper | Ours |
|---|---|---|---|
| Namenode not updated after deleting block | 4,297 | 475 | 605 |
| Write exception client give up | 3,225 | 3,225 | 3,225 |
| Write failed at beginning | 2,950 | 2,950 | 2,950 |
| Replica immediately deleted | 2,809 | 2,803 | 2,788 |
| Received block that does not belong to any file | 1,240 | 20 | 20 |
| Redundant addStoredBlock | 953 | 33 | 171 |
| Delete a block that no longer exists on data node | 724 | 18 | 40 |
| Empty packet for block | 476 | 476 | 476 |
| Receive block exception | 89 | 89 | 89 |
| Replication monitor timed out | 45 | 37 | 45 |
| Other anomalies | 108 | 91 | 100 |
| **Total detected** | **16,916** | **10,217** | **10,509** |
| **False positives** | | **1,797** | **1,710** |

### Original code vs. the paper's TF-IDF

| | Paper | Original `TFIDF.java` | Paper's formula (our fix) |
|---|---|---|---|
| Detected | 16,808 | 12,586 | **16,810** |
| False positives | 1,746 | 4,600 | **1,748** |

### Table 6, parsing (rebuilt from the raw log)

| | Paper | Ours |
|---|---|---|
| Log lines | 24,396,061 | 11,197,705 |
| Failed to parse | 29,636 (0.121%) | 300 (0.003%) |
| Messages with a block id | 11,197,954 | 11,175,607 |
| Distinct blocks | 575,139 | 575,061 |

The shipped log contains only the lines with a block id; the paper says most parse failures were start-up and shutdown messages, which are not in it. 575,061 is the paper's 575,139 minus 78 duplicate rows (see below). He et al. (2016), who also rebuilt this dataset, report 11,175,629 messages, 575,061 blocks and 16,838 anomalies, which agrees with our rebuild.

### Figure 7, decision tree

Trained on the count vectors with the TF-IDF PCA results as labels; agrees with PCA on 99.99% of blocks. It uses the same messages and thresholds as the paper: *Received block* ≤ 2, *blockMap updated* ≥ 4, *Unexpected error trying to delete* ≥ 1, *Redundant addStoredBlock* ≥ 1 and *Receiving empty packet* ≥ 1 all lead to "abnormal".

---

## Settings and notes

- **α = 0.001, k = smallest number of components capturing ≥ 95% of the variance**, as in the paper (Section 5). Data is mean-centred before PCA.
- **"Raw" = each count divided by its row total.** The paper does not say how "Raw" was prepared. The authors' later work (Xu's 2010 PhD thesis, §4.2.1) mentions only mean-centring. Plain counts give 3,316 detected and 13,751 false positives, far from the paper, so we used per-row term frequency, which best reproduces the paper's per-category pattern. This is our choice, not a documented setting.
- **"TF-IDF" = w_ij = y_ij · log(n / df_j), then divided by the vector length**, with df_j the number of blocks containing message type j (paper Section 5).
- **78 duplicate rows.** The authors' matrix has 575,139 rows but 575,061 distinct blocks: for 78 rows the authors' parser put exception text into the block id. All 78 are labelled "Receive block exception" and the paper's totals count them, so results on the authors' matrix are scored per row. On the rebuilt matrix (one row per block) the 78 are subtracted from the paper's figures for a fair comparison ("comparable").
- **Why Raw fails on the rebuilt matrix.** With the 95% rule, k = 5 on the authors' matrix (4 components capture 94.85%) but k = 4 on the rebuilt one (95.43%). The shipped raw log lacks a few lines the authors used, which shifts the variance just over 95%. With k = 4, normal behaviour is under-modelled and about 14,000 normal blocks are flagged. With k = 5, the rebuilt matrix gives 10,439 detected and 1,723 false positives, in line with the authors' matrix. TF-IDF is not affected.
- **29 vs. 28 message types.** The released matrix has 29 columns; the paper's Table 5 lists n = 28. The paper does not say which type was dropped.
- **Category names.** `mlabel.txt` holds category codes without names. Each code was mapped to a Table 7 row by matching the "Actual" counts; every row matches exactly.

## Limitations

- Paper step 1 (source code analysis) was not re-run; the authors' template index was used.
- Only the block-related part of the HDFS log is available, so Table 6 cannot be fully reproduced.
- No Darkstar data, so Section 6.2 and Figure 6 are out of scope; state ratio vectors were not implemented.
- The paper's numbers come from the authors' 2009 runs. Differences of a few blocks come from blocks very close to the detection threshold.

## Full details

See [`logm-master/java/REPLICATION_SUMMARY.md`](logm-master/java/REPLICATION_SUMMARY.md) for every result table and the explanation of each difference, and [`logm-master/java/README_SOSP09_REPLICATION.md`](logm-master/java/README_SOSP09_REPLICATION.md) for the mapping from paper steps to code.

## References

- W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. *Detecting Large-Scale System Problems by Mining Console Logs*. SOSP 2009.
- W. Xu. *System Problem Detection by Mining Console Logs*. PhD thesis, UC Berkeley, Tech. Report UCB/EECS-2010-112, 2010.
- W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. *Online System Problem Detection by Mining Patterns of Console Logs*. ICDM 2009.
- S. He, J. Zhu, P. He, M. R. Lyu. *Experience Report: System Log Analysis for Anomaly Detection*. ISSRE 2016.

## Credit

The `logm` code and the HDFS dataset are by the paper's authors (Wei Xu et al., UC Berkeley). Our contribution is the offline drivers in `src/offline/`, the TF-IDF fix, the run scripts and the evaluation.
