# Replication Summary: Xu et al., SOSP 2009

**Paper:** W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. *Detecting Large-Scale System Problems by Mining Console Logs*. SOSP 2009.
**Scope:** The HDFS experiment (Section 6.3): log parsing, message count vectors, PCA anomaly detection, and the decision tree visualization.
**Codebase:** The authors' `logm` code (`logm-master/logm-master/java`), extended where parts were missing.
**Data:** `200nodes/` (message count matrix, manual labels, message templates) and `demobuild/data/online1/` (raw HDFS log and template index), both shipped with the codebase.

---

## 1. What was missing and how it was handled

| Paper step | State of the released codebase | How it was handled, following the paper |
|---|---|---|
| **1. Source code analysis**: message templates from the Hadoop source (Sec. 3, App. A) | `src/ast/` needs Eclipse JDT libraries and the Hadoop 0.18 source; neither is shipped | Not re-run. Its output, the Lucene template index `SrcIndex`, is shipped and was used. The compiled `ast` classes were taken from the authors' own build (`demobuild/demo.jar`). |
| **2. Log parsing** with the reverse index (Sec. 3) | Parser `scale/LogParserImpl` exists, but only with a Hadoop-cluster driver | **Added** `offline/ParseHDFSLog`, which runs the authors' parser locally and reports parsing accuracy (Table 6). |
| **3. Message count vectors**: group by identifier, count message types (Sec. 4.2, Algorithm 1) | Only inside the Hadoop job `scale/MsgCount` | **Added** to `ParseHDFSLog`: groups messages by `block_id` (the identifier the paper selected for HDFS) and counts the 29 message types, one count per message. |
| **4. PCA detection**: k at 95% variance, Q-statistic threshold, α = 0.001 (Sec. 5) | `pca/PCATrain`, `pca/PCADetection` work, but the entry points are hard-coded to the online demo's files | **Added** `offline/RunPCA`, which calls the authors' classes unchanged with the paper's parameters. |
| **TF-IDF**: wᵢⱼ = yᵢⱼ · log(n/dfⱼ), normalized by vector length (Sec. 5, Table 7) | `pca/TFIDF.java` **differs from the paper**: df is a sum of counts, not a count of groups, and rows are divided by an integer-truncated sum | **Added** the paper's definition as a new option (normalization 3). The original (option 2) is kept for comparison. |
| **Evaluation**: Table 7 | `online/PCACountDetection` is built for the online demo and merges duplicate block ids | **Added** to `RunPCA`: per-category scoring in the Table 7 layout. |
| **Decision tree visualization** (Sec. 6.4, Fig. 7) | **Missing entirely** | **Added** `offline/DecisionTreeVis`: a C4.5 tree (Weka J48, already in `lib/`) trained on the count vectors, with the PCA results as labels, as in the paper. |
| Darkstar experiment, state ratio vectors (Sec. 4.1, 6.2) | Darkstar data not shipped | Out of scope. |

## 2. Changes to existing files

Every change is marked in the code with `SOSP'09 replication` or `REPLICATION`.

| File | Change |
|---|---|
| `src/pca/TFIDF.java` | Added the paper's TF-IDF (`paperTFIDF`, `normalizeVectorLength`, `applyTFIDFPaper`). The original methods are unchanged. |
| `src/pca/PCA.java` | New constant `NORMALIZE_TFIDF_PAPER = 3`. |
| `src/pca/PCATrain.java`, `PCADetection.java` | `case 3` added to the normalization switch. |
| `src/index/LogLineMatcher.java` | Commented out an unused import of a JDK 6 internal class that no longer exists. No change in behaviour. |
| `conf/config.xml` | Points to the new `conf/proj_hdfs_sosp09.xml` (HDFS log format and the location of `SrcIndex`). |

**New files:** `src/offline/{PrepareMatrix, ParseHDFSLog, RunPCA, DecisionTreeVis}.java`, `conf/proj_hdfs_sosp09.xml`, `offline_build.bat`, `offline_run.bat`, `offline_parse.bat`, `README_SOSP09_REPLICATION.md`.

**How to run** (from `logm-master/logm-master/java`): `offline_build.bat`, then `offline_run.bat` (about 2 min), then `offline_parse.bat` (about 20 min).

## 3. Settings, and why

| Setting | Value | Reason |
|---|---|---|
| α (false alarm rate) | 0.001 | Paper, Section 5 |
| k (principal components) | smallest k with ≥ 95% of variance | Paper, Section 5 and Table 5 |
| Paper "Raw" column | normalization 1: counts divided by the row total | Plain counts give 3,316 detected and 13,751 false positives, far from the paper. TF normalization reproduces the paper's per-category pattern. |
| Paper "TF-IDF" column | normalization 3: the paper's definition | See Section 1 |
| Scoring | per row (575,139 rows) | The paper's totals (16,916 actual anomalies) include 78 duplicate rows, a quirk of the authors' parser on message type 14 |
| Table 7 categories | mapped from the codes in `mlabel.txt` | The names are not in the released data. Each code was matched to the "Actual" column of Table 7, and every row matches exactly. |

---

## 4. Results A: the released message count matrix (`offline_run.bat`)

This uses the authors' own matrix, `200nodes/rawTFVector.txt` (575,139 rows × 29 message types).

### Table 5: number of principal components

| Feature | Paper n | Paper k | Ours n | Ours k | Replicated? |
|---|---|---|---|---|---|
| HDFS message count | 28 | 4 | 29 | **4** | ✅ Yes |
| HDFS state ratio | 202 | 2 | — | — | Not attempted |
| Darkstar (both features) | 18 / 6 | 3 / 1 | — | — | No data |

### Table 7: TF-IDF column (main result)

| Anomaly description | Actual | Paper | Ours |
|---|---|---|---|
| Namenode not updated after deleting block | 4,297 | 4,297 | 4,297 |
| Write exception client give up | 3,225 | 3,225 | 3,225 |
| Write failed at beginning | 2,950 | 2,950 | 2,950 |
| Replica immediately deleted | 2,809 | 2,788 | 2,788 |
| Received block that does not belong to any file | 1,240 | 1,228 | 1,228 |
| Redundant addStoredBlock | 953 | 953 | 953 |
| Delete a block that no longer exists on data node | 724 | 650 | **652** |
| Empty packet for block | 476 | 476 | 476 |
| Receive block exception | 89 | 89 | 89 |
| Replication Monitor timed out | 45 | 45 | 45 |
| Other anomalies | 108 | 107 | 107 |
| **Total detected** | **16,916** | **16,808** | **16,810** |

| False positive | Paper | Ours |
|---|---|---|
| Normal background migration | 1,397 | 1,394 |
| Multiple replica (task / job desc files) | 349 | 353 |
| Unknown reason | 0 | 1 |
| **Total** | **1,746** | **1,748** |

10 of 11 categories match exactly. Verdict: ✅ **replicated** (a difference of 2 blocks, 0.01%).

### Table 7: Raw column

| Anomaly description | Actual | Paper | Ours |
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
| Replication Monitor timed out | 45 | 37 | 45 |
| Other anomalies | 108 | 91 | 100 |
| **Total detected** | **16,916** | **10,217** | **10,509** |
| **False positives** | | **1,797** | **1,710** |

5 of 11 categories match exactly; the gap is mostly in two categories. Verdict: 🟡 **closely replicated** (+2.9% detected, −4.8% false positives). The paper does not define "Raw" precisely, and a search over 960 plausible configurations found no setting that matches exactly without contradicting the paper.

### The released `TFIDF.java`, unchanged (for comparison)

| | Paper TF-IDF | Original code (option 2) | Paper's formula (option 3) |
|---|---|---|---|
| Detected | 16,808 | 12,586 | **16,810** |
| False positives | 1,746 | 4,600 | **1,748** |

**Finding:** the released code does not reproduce the paper. The paper's own TF-IDF definition does.

### Figure 7: decision tree

The tree is trained on the count vectors, with the TF-IDF PCA results as labels (minimum 100 blocks per leaf). It agrees with PCA on 99.99% of blocks.

| Paper Figure 7 rule | Our tree |
|---|---|
| blockMap updated ≥ 4 → abnormal | blockMap updated > 3 → abnormal branch ✅ |
| Received block ≤ 2 → abnormal | Received block ≤ 2 → abnormal ✅ |
| Unexpected error trying to delete ≥ 1 → abnormal | > 0 → abnormal branch ✅ |
| Redundant addStoredBlock ≥ 1 → abnormal | > 0 → abnormal ✅ |
| Receiving empty packet ≥ 1 → abnormal | > 0 → abnormal ✅ |

Verdict: ✅ **replicated**. The same messages are used with the same thresholds; the top two splits come in the other order.

---

## 5. Results B: matrix rebuilt from the raw log (`offline_parse.bat`)

The full pipeline: raw log → authors' parser → message count matrix → PCA.

### Table 6: parsing accuracy

| | Paper (HDFS) | Ours |
|---|---|---|
| Log lines | 24,396,061 | 11,197,705 |
| Failed to parse | 29,636 | 300 |
| **Failed %** | **0.121%** | **0.003%** |
| Messages with a block id | 11,197,954 | 11,175,607 |
| Distinct blocks | 575,139 | 575,061 |

Verdict: 🟡 **partly replicated**. The shipped log holds only the lines that contain a block id, not the full 24.4M lines. The paper says most parse failures were long startup and shutdown messages, which are not in this log, so a lower failure rate is expected. 575,061 is the paper's 575,139 minus the 78 duplicate rows.

### Table 7 on the rebuilt matrix

**How to read these tables.** The authors' matrix has 78 duplicate rows (the same block twice, all labelled "Receive block exception"), and the paper's Table 7 counts them. The rebuilt matrix has one row per block, so the duplicates are gone. For a fair comparison, the 78 are taken out of the paper's figures as well:

- "Receive block exception": 89 − 78 = **11** (actual, paper and ours)
- Actual anomalies: 16,916 − 78 = **16,838**
- Paper TF-IDF detected: 16,808 − 78 = **16,730**
- Paper Raw detected: 10,217 − 78 = **10,139**

All other paper figures are unchanged.

**TF-IDF column**

| Anomaly description | Actual | Paper (comparable) | Ours |
|---|---|---|---|
| Namenode not updated after deleting block | 4,297 | 4,297 | 4,297 |
| Write exception client give up | 3,225 | 3,225 | 3,225 |
| Write failed at beginning | 2,950 | 2,950 | 2,950 |
| Replica immediately deleted | 2,809 | 2,788 | 2,788 |
| Received block that does not belong to any file | 1,240 | 1,228 | 1,228 |
| Redundant addStoredBlock | 953 | 953 | 953 |
| Delete a block that no longer exists on data node | 724 | 650 | **657** |
| Empty packet for block | 476 | 476 | 476 |
| Receive block exception | 11 | 11 | 11 |
| Replication Monitor timed out | 45 | 45 | 45 |
| Other anomalies | 108 | 107 | 107 |
| **Total detected** | **16,838** | **16,730** | **16,737** |

| False positive | Paper | Ours |
|---|---|---|
| Normal background migration | 1,397 | 1,394 |
| Multiple replica (task / job desc files) | 349 | 353 |
| Unknown reason | 0 | 1 |
| **Total** | **1,746** | **1,748** |

Verdict: ✅ **replicated** from the raw log (+7 detected, +2 false positives). 10 of 11 categories match exactly.

**Raw column**

| Anomaly description | Actual | Paper (comparable) | Ours |
|---|---|---|---|
| Namenode not updated after deleting block | 4,297 | 475 | 613 |
| Write exception client give up | 3,225 | 3,225 | 3,225 |
| Write failed at beginning | 2,950 | 2,950 | 2,950 |
| Replica immediately deleted | 2,809 | 2,803 | 2,683 |
| Received block that does not belong to any file | 1,240 | 20 | 100 |
| Redundant addStoredBlock | 953 | 33 | 57 |
| Delete a block that no longer exists on data node | 724 | 18 | 150 |
| Empty packet for block | 476 | 476 | 476 |
| Receive block exception | 11 | 11 | 11 |
| Replication Monitor timed out | 45 | 37 | 45 |
| Other anomalies | 108 | 91 | 100 |
| **Total detected** | **16,838** | **10,139** | **10,410** |

| False positive | Paper | Ours |
|---|---|---|
| Normal background migration | 1,399 | 1,386 |
| Multiple replica (task / job desc files) | 372 | 372 |
| Unknown reason | 26 | **14,276** |
| **Total** | **1,797** | **16,034** |

Verdict: ❌ **not replicated**. Detection is close, but there are about 9 times too many false positives.

**Why Raw fails here.** k is the number of principal components PCA uses to model normal behaviour. The paper's rule is the smallest k that captures at least 95% of the variance:

| Matrix | Variance captured by 4 components | k chosen by the 95% rule |
|---|---|---|
| Released (authors') | 94.85% (just under 95%) | 5 |
| Rebuilt (ours) | 95.43% (just over 95%) | 4 |

The rebuilt matrix differs slightly from the authors' because the shipped log (prepared for the online demo) lacks some lines the authors used. For example, one block has 3 "Receiving block" lines in the log but 6 in the released matrix. That small difference pushes 4 components just over 95%. With only 4 components, part of the normal pattern is missing from the model, so many normal blocks are flagged. As a check (outside the scripts), the rebuilt matrix with k = 5 gives 10,439 detected and 1,723 false positives, in line with the released matrix. TF-IDF is not affected by this.

---

## 6. Overall replication status

| Item | Paper | Ours | Status |
|---|---|---|---|
| Table 5: k, HDFS message count | 4 | 4 | ✅ Replicated |
| Table 6: parsing failure rate | 0.121% | 0.003% (block lines only) | 🟡 Partly (log subset) |
| Table 7: TF-IDF, released matrix | 16,808 / 1,746 FP | 16,810 / 1,748 FP | ✅ Replicated |
| Table 7: TF-IDF, rebuilt from raw log | 16,730 / 1,746 FP (comparable) | 16,737 / 1,748 FP | ✅ Replicated |
| Table 7: Raw, released matrix | 10,217 / 1,797 FP | 10,509 / 1,710 FP | 🟡 Closely replicated |
| Table 7: Raw, rebuilt from raw log | 10,139 / 1,797 FP (comparable) | 10,410 / 16,034 FP | ❌ Not replicated (k flips) |
| Figure 7: decision tree | key rules | same rules and thresholds | ✅ Replicated |
| Table 5: state ratio; Darkstar (Tables 3, 5, 6; Fig. 6) | — | — | ⬜ Not attempted / no data |

## 7. Main findings

1. **The paper's main result is reproducible.** PCA with TF-IDF detects 16,810 of 16,916 anomalies with 1,748 false positives, against the paper's 16,808 and 1,746.
2. **The released code does not match the paper's TF-IDF.** Fixing it to follow Section 5 raises detection from 12,586 to 16,810 and cuts false positives from 4,600 to 1,748.
3. **"Raw" is under-specified in the paper.** Plain counts do not work; TF-normalized counts come close (within 3–5%).
4. **Raw PCA is fragile.** A small change in the input data flips k from 5 to 4 and multiplies false positives by about 9. TF-IDF is robust to the same change, which supports the paper's claim that TF-IDF is "essential for improving detection accuracy".
5. **The data has quirks.** There are 29 message types against the paper's 28, 78 duplicate rows from a parser quirk, and a shipped raw log that differs slightly from the authors' original logs.

## 8. Limitations

- Step 1 (source code analysis) was not re-run; the authors' template index was used.
- Only the block-related part of the HDFS log is available, so Table 6 cannot be fully reproduced.
- No Darkstar data, so Section 6.2 and Figure 6 are out of scope. State ratio vectors were not implemented.
- The Table 7 category names were inferred by matching counts, because the authors' label names are not in the released data.
- The paper's figures came from 2009 runs, possibly in MATLAB. Small numeric differences (±2 blocks) are within what borderline blocks near the threshold produce.
