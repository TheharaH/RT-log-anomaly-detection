@echo off
REM ==========================================================================
REM  SOSP'09 replication - BUILD
REM  Compiles the logm Java code (src\) into bin_offline\.
REM  Run from this folder (logm-master\logm-master\java):   offline_build.bat
REM  Needs a JDK 8 or newer (javac, jar on the PATH).
REM ==========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM -- 1. the authors' own compiled classes, used only as a library ---------
REM    src\ast\ needs Eclipse JDT and src\utils\DbUtils.java needs Apache Derby;
REM    neither library is shipped. The authors' compiled versions of these
REM    classes are inside ..\..\demobuild\demo.jar (main\main.jar).
if not exist lib_authors\main\main.jar (
    echo Extracting the authors' compiled classes from demobuild\demo.jar ...
    mkdir lib_authors 2>nul
    pushd lib_authors
    jar xf "..\..\..\demobuild\demo.jar" main/main.jar
    popd
)
if not exist lib_authors\main\main.jar (
    echo ERROR: could not extract main\main.jar from ..\..\demobuild\demo.jar
    exit /b 1
)

REM -- 2. classpath -----------------------------------------------------------
set "CP=lib_authors\main\main.jar"
for %%f in (lib\*.jar) do set "CP=!CP!;%%f"

REM -- 3. list of sources (everything except the 4 parts that need the
REM       missing libraries; those come from lib_authors\main\main.jar) ------
if exist bin_offline rmdir /s /q bin_offline
mkdir bin_offline
if exist build_sources.txt del build_sources.txt
for /r src %%f in (*.java) do (
    set "p=%%f"
    set "p=!p:\=/!"
    echo !p! | findstr /i /c:"/src/ast/" /c:"/src/plugintest/" /c:"/DbUtils.java" /c:"/DumpDB.java" >nul
    if errorlevel 1 echo "!p!">>build_sources.txt
)

echo Compiling ...
javac -nowarn -encoding ISO-8859-1 --release 8 -cp "%CP%" -d bin_offline @build_sources.txt
if errorlevel 1 (
    echo BUILD FAILED
    exit /b 1
)
del build_sources.txt
echo.
echo BUILD OK  -  classes are in bin_offline\
echo Next:  offline_run.bat    (Table 5, Table 7, Figure 7)
echo        offline_parse.bat  (Table 6 + matrix rebuilt from the raw log, ~20 min)
endlocal
