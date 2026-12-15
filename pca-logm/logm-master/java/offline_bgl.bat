@echo off
REM ==========================================================================
REM  SOSP'09 PCA on BGL, with LogLLM's BGL split
REM    Input : LogHub BGL.log in ..\..\bgl_data\
REM    1. rebuild LogLLM's train.csv / test.csv (100-line windows, chronological
REM       80/20; checked against LogLLM paper Table I)       bgl\make_logllm_bgl_split.py
REM    2. message types with Drain (training messages only), count matrices
REM                                                          bgl\build_bgl_matrix.py
REM    3. PCA (TF-IDF, k at 95%%, Q-statistic alpha = 0.001) trained on the
REM       training windows, tested on the test windows       offline.RunPCACommon
REM  Needs Python 3 with pandas and drain3 (pip install pandas drain3).
REM  Run offline_build.bat first. Run from this folder:   offline_bgl.bat
REM  Results: results\bgl\
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist bin_offline\offline\RunPCACommon.class (
    echo Run offline_build.bat first.
    exit /b 1
)
set "CP=bin_offline;lib_authors\main\main.jar"
for %%f in (lib\*.jar) do set "CP=!CP!;%%f"

set "BGL=..\..\bgl_data"
set "SPLIT=%BGL%\logllm_split"
set "WORK=%BGL%\pca_matrix"
set "OUT=results\bgl"
mkdir %OUT% 2>nul

if not exist %BGL%\BGL.log (
    echo Missing %BGL%\BGL.log  - download BGL.zip from LogHub ^(zenodo.org/records/8196385^) and unzip it there.
    exit /b 1
)

echo === 1. rebuild LogLLM's BGL split ===
python -I ..\..\bgl\make_logllm_bgl_split.py %BGL% %SPLIT% > %OUT%\split.txt
if errorlevel 1 ( type %OUT%\split.txt & exit /b 1 )
type %OUT%\split.txt
copy /y %SPLIT%\train_info.txt %OUT%\ >nul
copy /y %SPLIT%\test_info.txt %OUT%\ >nul

echo.
echo === 2. Drain templates and message count matrices ===
python -I ..\..\bgl\build_bgl_matrix.py %SPLIT% %WORK% > %OUT%\matrix.txt
if errorlevel 1 ( type %OUT%\matrix.txt & exit /b 1 )
type %OUT%\matrix.txt
copy /y %WORK%\templates.tsv %OUT%\ >nul

echo.
echo === 3. PCA: train on training windows, detect on test windows (TF-IDF) ===
java -Xmx6g -cp "%CP%" offline.RunPCACommon %WORK%\bgl_matrix_train.txt %WORK%\bgl_matrix_test.txt %WORK%\labels_test.csv 3 %OUT% 2> %OUT%\log_bgl_norm3.txt
if errorlevel 1 ( type %OUT%\log_bgl_norm3.txt & exit /b 1 )

echo.
echo DONE. Report: %OUT%\common_report_norm3.txt   Predictions: %OUT%\pca_common_predictions_norm3.csv
endlocal
