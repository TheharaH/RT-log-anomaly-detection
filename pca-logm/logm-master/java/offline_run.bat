@echo off
REM ==========================================================================
REM  SOSP'09 replication - RUN (released message count matrix)
REM    Table 5 : k, the number of principal components (95% of variance)
REM    Table 7 : anomalies detected / false positives, Raw and TF-IDF
REM    Fig. 7  : decision tree explaining the PCA results
REM  Run offline_build.bat first. Run from this folder:   offline_run.bat
REM  Takes about 2 minutes. Results are written to results\
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist bin_offline\offline\RunPCA.class (
    echo Run offline_build.bat first.
    exit /b 1
)
set "CP=bin_offline;lib_authors\main\main.jar"
for %%f in (lib\*.jar) do set "CP=!CP!;%%f"

set "DATA=..\..\200nodes"
set "MATRIX=data\offline\hdfs_matrix_released.txt"
set "OUT=results"
mkdir data\offline 2>nul
mkdir %OUT% 2>nul

echo === 1. prepare the released matrix (200nodes\rawTFVector.txt) ===
java -cp "%CP%" offline.PrepareMatrix %DATA%\rawTFVector.txt %MATRIX%
if errorlevel 1 exit /b 1

echo.
echo === 2. Table 7 "Raw" column  (normalization 1 = term frequency) ===
java -Xmx6g -cp "%CP%" offline.RunPCA %MATRIX% %DATA%\mlabel.txt 1 %OUT% 2> %OUT%\log_norm1.txt
if errorlevel 1 ( type %OUT%\log_norm1.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\log_norm1.txt

echo.
echo === 3. Table 7 "TF-IDF" column  (normalization 3 = TF-IDF as in the paper) ===
java -Xmx6g -cp "%CP%" offline.RunPCA %MATRIX% %DATA%\mlabel.txt 3 %OUT% 2> %OUT%\log_norm3.txt
if errorlevel 1 ( type %OUT%\log_norm3.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\log_norm3.txt

echo.
echo === 4. for comparison: original TFIDF.java as released  (normalization 2) ===
java -Xmx6g -cp "%CP%" offline.RunPCA %MATRIX% %DATA%\mlabel.txt 2 %OUT% 2> %OUT%\log_norm2.txt
if errorlevel 1 ( type %OUT%\log_norm2.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\log_norm2.txt

echo.
echo === 5. Table 5: k on the plain count matrix  (normalization 0) ===
java -Xmx6g -cp "%CP%" offline.RunPCA %MATRIX% none 0 %OUT% 2> %OUT%\log_norm0.txt
if errorlevel 1 ( type %OUT%\log_norm0.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\log_norm0.txt

echo.
echo === 6. Figure 7: decision tree on the TF-IDF detection results ===
java -Xmx6g -cp "%CP%" offline.DecisionTreeVis %MATRIX% %OUT%\detection_norm3.txt %DATA%\col_header.txt %OUT% 2> %OUT%\log_tree.txt
if errorlevel 1 ( type %OUT%\log_tree.txt & exit /b 1 )

echo.
echo DONE. Reports: %OUT%\table7_norm1.txt  %OUT%\table7_norm3.txt  %OUT%\table7_norm2.txt  %OUT%\decision_tree.txt
endlocal
