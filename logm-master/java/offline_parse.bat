@echo off
REM ==========================================================================
REM  SOSP'09 replication - PARSE (paper steps 2 and 3 from the raw log)
REM    Table 6     : log parsing accuracy
REM    Section 4.2 : message count matrix rebuilt from the raw HDFS log
REM    Table 7     : PCA (TF-IDF) on the rebuilt matrix
REM  Run offline_build.bat first. Run from this folder:   offline_parse.bat
REM  Parses 11.2 million lines: about 20 minutes. Results go to results\parsed\
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist bin_offline\offline\ParseHDFSLog.class (
    echo Run offline_build.bat first.
    exit /b 1
)
set "CP=bin_offline;lib_authors\main\main.jar"
for %%f in (lib\*.jar) do set "CP=!CP!;%%f"

set "DATA=..\..\200nodes"
set "LOG=..\..\demobuild\data\online1\lg\sorted.log.gz"
set "MATRIX=data\offline\hdfs_matrix_parsed.txt"
set "OUT=results\parsed"
mkdir data\offline 2>nul
mkdir %OUT% 2>nul

echo === 1. parse the raw log with the authors' parser and SrcIndex ===
echo     (progress every 500,000 lines is written to %OUT%\log_parse.txt)
java -Xmx6g -cp "%CP%" offline.ParseHDFSLog %LOG% %DATA%\col_header.txt %MATRIX% 2> %OUT%\log_parse.txt > %OUT%\table6_parsing.txt
if errorlevel 1 ( type %OUT%\log_parse.txt & exit /b 1 )
type %OUT%\table6_parsing.txt

echo.
echo === 2. PCA on the rebuilt matrix, TF-IDF as in the paper (normalization 3) ===
java -Xmx6g -cp "%CP%" offline.RunPCA %MATRIX% %DATA%\mlabel.txt 3 %OUT% %DATA%\nameIndex.txt 2> %OUT%\log_norm3.txt
if errorlevel 1 ( type %OUT%\log_norm3.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\log_norm3.txt

echo.
echo === 3. PCA on the rebuilt matrix, Raw (normalization 1) ===
java -Xmx6g -cp "%CP%" offline.RunPCA %MATRIX% %DATA%\mlabel.txt 1 %OUT% %DATA%\nameIndex.txt 2> %OUT%\log_norm1.txt
if errorlevel 1 ( type %OUT%\log_norm1.txt & exit /b 1 )
findstr /c:"Number of selected PC" /c:"Threshold =" %OUT%\log_norm1.txt

echo.
echo DONE. Reports: %OUT%\table6_parsing.txt  %OUT%\table7_norm3.txt  %OUT%\table7_norm1.txt
endlocal
