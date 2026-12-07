# Replicating Xu et al., SOSP 2009, with the logm code

Paper: W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan, *Detecting Large-Scale
System Problems by Mining Console Logs*, SOSP 2009. HDFS experiment (Section 6.3).

## How to run

Open a Command Prompt in this folder (`logm-master\logm-master\java`). A JDK 8 or newer
must be on the PATH (`java -version` should work).

| Step | Command | Time | Output |
|---|---|---|---|
| 1 | `offline_build.bat` | ~30 s | compiled classes in `bin_offline\` |
| 2 | `offline_run.bat` | ~2 min | Table 5, Table 7 and Figure 7 in `results\` |
| 3 | `offline_parse.bat` (optional) | ~20 min | Table 6 plus the matrix rebuilt from the raw log, in `results\parsed\` |

Results:

- `results\table7_norm1.txt`: Table 7, "Raw" column
- `results\table7_norm3.txt`: Table 7, "TF-IDF" column
- `results\table7_norm2.txt`: TF-IDF with the original `TFIDF.java`, for comparison
- `results\log_norm*.txt`: `Number of selected PC` (k, Table 5) and the threshold Q_alpha
- `results\decision_tree.txt` and `.dot`: Figure 7
- `results\parsed\table6_parsing.txt`: parsing accuracy (Table 6)

Data used (all already in this repository):

- `..\..\200nodes\`: `rawTFVector.txt` (message count matrix, 575,139 × 29), `mlabel.txt`
  (manual labels), `col_header.txt` (the 29 message templates), `nameIndex.txt` (block ids)
- `..\..\demobuild\data\online1\lg\sorted.log.gz`: the raw HDFS log, 11.2 million lines
  that contain a block id
- `..\..\demobuild\data\online1\SrcIndex\`: the Lucene index of message templates
  extracted from the Hadoop source code (the output of paper step 1)

## Paper steps compared with the code

| Paper | Code in this repository | Status before | What was done |
|---|---|---|---|
| Step 1: source code analysis gives message templates (Section 3, App. A) | `src/ast/` | Needs Eclipse JDT and the Hadoop 0.18 source, neither of which is shipped | Not rerun. Its output, `SrcIndex`, is shipped and is used. The compiled `ast` classes are taken from the authors' build. |
| Step 2: log parsing with the reverse index (Section 3) | `src/scale/LogParserImpl.java` | Only a Hadoop map-reduce driver | **Added** `offline/ParseHDFSLog.java`, a local driver around the authors' parser (prints Table 6) |
| Step 3: message count vectors (Section 4.2, Algorithm 1) | `src/scale/MsgCount.java` (map-reduce) | Only map-reduce | **Added** to `ParseHDFSLog`: groups by block_id and counts the 29 message types |
| Step 4: PCA, k at 95% variance, Q-statistic with alpha = 0.001 (Section 5) | `src/pca/PCATrain.java`, `PCADetection.java` | Works; entry points hard-coded to the online demo's files | **Added** `offline/RunPCA.java`, which calls `PCATrain` and `PCADetection` unchanged |
| TF-IDF: w_ij = y_ij · log(n/df_j), normalized by vector length (Section 5, Table 7) | `src/pca/TFIDF.java` | **Differs from the paper** (see below) | **Added** normalization method 3, as in the paper. Method 2 is kept unchanged. |
| Evaluation, Table 7 | `src/online/PCACountDetection.java` | Written for the online demo; merges duplicate block ids | **Added** to `RunPCA`: per-row scoring in the Table 7 layout |
| Decision tree visualization (Section 6.4, Figure 7) | none | **Missing** | **Added** `offline/DecisionTreeVis.java` (Weka J48, already in `lib/weka.jar`) |
| Darkstar experiment, state ratio vectors (Sections 4.1, 6.2) | `src/stream/StateRatioStream.java` etc. | Darkstar data is not shipped | Not replicated |

## Changes to existing files

All changes are marked in the code with `SOSP'09 replication` or `REPLICATION`.

1. **`src/pca/TFIDF.java`**: methods added; the original methods are unchanged.
   The paper defines df_j as *the number of message groups that contain message type j*
   and normalizes each vector by its length. The original constructor instead sums the
   counts (df_j = Σ_i y_ij), which makes the IDF negative for common messages, and
   `normalizeLength()` divides by an integer-truncated row sum. The MATLAB code quoted at
   the top of the file uses the paper's definition. Added: `paperTFIDF()`,
   `normalizeVectorLength()` and `applyTFIDFPaper()`.
2. **`src/pca/PCA.java`**: new constant `NORMALIZE_TFIDF_PAPER = 3`.
3. **`src/pca/PCATrain.java`, `src/pca/PCADetection.java`**: `case 3` added to the
   normalization switch.
4. **`src/index/LogLineMatcher.java`**: an unused import of `sun.misc.FpUtils` (an
   internal JDK 6 class that no longer exists) is commented out so the file compiles.
   There is no change in behaviour.
5. **`conf/config.xml`**: points to the new `conf/proj_hdfs_sosp09.xml` (log format type 5
   = Hadoop, location of `SrcIndex`). Before, it pointed to `proj_hadoop_demo.xml`, which
   is not in this folder.

New files: `src/offline/*.java`, `conf/proj_hdfs_sosp09.xml`, `offline_*.bat`, this README.

## Settings and why

- **Paper "Raw" column = normalization 1** (each count divided by the row total, the
  code's `NORMALIZE_TF`). Plain counts (normalization 0) give a very different result
  (about 3,300 detected and 13,700 false positives). Normalization 1 matches the paper's
  per-category pattern, for example Write exception 3,225, Write failed 2,950, Empty
  packet 476 and Not-belong-to-file 20.
- **Paper "TF-IDF" column = normalization 3** (the paper's definition, see above).
- **alpha = 0.001, 95% variance**: Section 5 and Table 5.
- **Per-row scoring**: `rawTFVector.txt` has 575,139 rows but 575,061 distinct blocks. In 78
  rows, the authors' parser put exception text into the block id (message type 14). All 78
  are labeled as anomalies. The paper's totals (16,916 actual anomalies) count every row,
  so `RunPCA` scores per row.
- **Table 7 categories**: `mlabel.txt` holds a category code per row, but the authors'
  names for the codes are not in the released data. The mapping in `RunPCA` was derived by
  matching each category's count with the "Actual" column of Table 7; every row matches
  exactly (for example codes 5 + 12 = 4,167 + 130 = 4,297).
- **Rebuilt matrix (`offline_parse.bat`)**: one row per distinct block (575,061), with the
  clean block id. Labels are matched by block id through `nameIndex.txt`, so this run has
  16,838 anomalous blocks. Each message counts once per block, even when the id appears
  twice in it (e.g. `Deleting block blk_x file /.../blk_x`).
- **The shipped raw log is not exactly the log behind `rawTFVector.txt`.** `sorted.log.gz`
  was prepared for the online demo, and a few lines are missing from it. For example,
  `blk_7503483334202473044` has 3 "Receiving block" lines in the log but 6 in the released
  matrix. This affects mainly "Got exception while serving" (about 7,000 blocks, usually
  off by one) and "Receiving block" (137 blocks). The rebuilt matrix therefore differs
  slightly from the released one; the authors' full 24.4-million-line logs are not shipped.
- **Decision tree**: the paper used RapidMiner. J48 is the Weka implementation of C4.5
  (Witten & Frank, the paper's reference [34]). The labels are the PCA results, as the
  paper states. The minimum leaf size is 100, to keep the tree readable.

## Build note

`offline_build.bat` compiles everything in `src/` except `src/ast/`, `src/plugintest/`,
`utils/DbUtils.java` and `scripts/DumpDB.java`. Those need Eclipse JDT or Apache Derby,
which are not shipped. The authors' own compiled versions are taken from
`..\..\demobuild\demo.jar` (extracted to `lib_authors\main\main.jar`). The experiments do
not run those classes.
