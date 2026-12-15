@echo off
REM ==========================================================================
REM  COMMON HDFS EVALUATION - SOSP'09 PCA on LogLLM's HDFS split
REM    Input : LogLLM's train.csv and test.csv (LogHub HDFS_v1, random 80/20,
REM            random_state=42), in ..\..\logllm_train_test_splits\
REM    1. message count matrices from the CSVs (authors' parser + SrcIndex)
REM    2. check: PCA on all 575,061 blocks (no split), compare with the replication
REM    3. PCA trained on the 460,048 training blocks, tested on the 115,013 test
REM       blocks, scored with LogHub labels (the same blocks and labels as LogLLM)
REM  Run offline_build.bat first. Run from this folder:   offline_common.bat
REM  Parsing 11.2 million messages takes about 20 minutes. Results: results\common\
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist bin_offline\offline\RunPCACommon.class (
    echo Run offline_build.bat first.
    exit /b 1
)
set "CP=bin_offline;lib_authors\main\main.jar"
for %%f in (lib\*.jar) do set "CP=!CP!;%%f"

set "DATA=..\..\200nodes"
set "SPLIT=..\..\logllm_train_test_splits"
set "WORK=data\offline\common"
set "OUT=results\common"
mkdir %WORK% 2>nul
mkdir %OUT% 2>nul
mkdir %OUT%\all_blocks 2>nul

for %%f in (train test) do (
    if not exist %SPLIT%\%%f.csv (
        echo Missing %SPLIT%\%%f.csv  - copy LogLLM's train.csv and test.csv there.
        exit /b 1
    )
)

echo === 1a. train.csv -^> message count matrix  (progress: %OUT%\log_parse_train.txt) ===
java -Xmx6g -cp "%CP%" offline.ParseLogLLMSessions %SPLIT%\train.csv %DATA%\col_header.txt %WORK%\hdfs_matrix_train.txt %WORK%\labels_train.csv 2> %OUT%\log_parse_train.txt > %OUT%\parse_train.txt
if errorlevel 1 ( type %OUT%\log_parse_train.txt & exit /b 1 )
type %OUT%\parse_train.txt

echo.
echo === 1b. test.csv -^> message count matrix  (progress: %OUT%\log_parse_test.txt) ===
java -Xmx6g -cp "%CP%" offline.ParseLogLLMSessions %SPLIT%\test.csv %DATA%\col_header.txt %WORK%\hdfs_matrix_test.txt %WORK%\labels_test.csv 2> %OUT%\log_parse_test.txt > %OUT%\parse_test.txt
if errorlevel 1 ( type %OUT%\log_parse_test.txt & exit /b 1 )
type %OUT%\parse_test.txt

echo.
echo === 2. check: PCA (TF-IDF) on all blocks, no split, as in the replication ===
copy /b %WORK%\hdfs_matrix_train.txt + %WORK%\hdfs_matrix_test.txt %WORK%\hdfs_matrix_all.txt >nul
java -Xmx6g -cp "%CP%" offline.RunPCA %WORK%\hdfs_matrix_all.txt %DATA%\mlabel.txt 3 %OUT%\all_blocks %DATA%\nameIndex.txt 2> %OUT%\all_blocks\log_norm3.txt
if errorlevel 1 ( type %OUT%\all_blocks\log_norm3.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\all_blocks\log_norm3.txt

echo.
echo === 3. common run: train on train.csv blocks, detect on test.csv blocks (TF-IDF) ===
java -Xmx6g -cp "%CP%" offline.RunPCACommon %WORK%\hdfs_matrix_train.txt %WORK%\hdfs_matrix_test.txt %WORK%\labels_test.csv 3 %OUT% %DATA%\nameIndex.txt %DATA%\mlabel.txt 2> %OUT%\log_common_norm3.txt
if errorlevel 1 ( type %OUT%\log_common_norm3.txt & exit /b 1 )

echo.
echo DONE. Reports: %OUT%\common_report_norm3.txt  %OUT%\pca_common_predictions_norm3.csv  %OUT%\all_blocks\table7_norm3.txt
endlocal
