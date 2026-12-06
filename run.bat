@echo off
REM ============================================================================
REM  Adaptive Ensemble Selection for Non-Stationary Data Streams (Spark)
REM  ONE command: sets up Python venv + dependencies, then runs the project.
REM
REM    run.bat             dummy (synthetic) data, full pipeline            [default]
REM    run.bat quick       tiny smoke test (~1-2 min)
REM    run.bat data        ONLY download real datasets into data\raw
REM    run.bat real        download real datasets (if missing) + run on them
REM    run.bat live        interactive live stream demo (add "nospark" for local mode)
REM    run.bat clean       delete results, processed data and the virtual env
REM    add "nospark" as a 2nd argument to skip the Spark stage, e.g.  run.bat quick nospark
REM ============================================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title Adaptive Ensemble Selection - setup ^& run

set "MODE=%~1"
if "%MODE%"=="" set "MODE=dummy"
set "NOSPARK="
if /I "%~2"=="nospark" set "NOSPARK=--no-spark"
if /I "%~1"=="nospark" (set "MODE=dummy" & set "NOSPARK=--no-spark")

if /I "%MODE%"=="clean" goto :clean

echo.
echo ===================== [1/5] Python =====================
set "PYEXE="
for %%V in (3.10 3.12 3.11) do (
    if not defined PYEXE (
        py -%%V -c "import sys" >nul 2>&1 && set "PYEXE=py -%%V"
    )
)
if not defined PYEXE (
    python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PYEXE=python"
)
if not defined PYEXE (
    echo Python 3.10-3.12 not found. Trying to install Python 3.11 with winget ...
    winget install -e --id Python.Python.3.11 --silent --accept-package-agreements --accept-source-agreements
    for %%V in (3.11) do (
        py -%%V -c "import sys" >nul 2>&1 && set "PYEXE=py -%%V"
    )
)
if not defined PYEXE (
    echo [ERROR] Please install Python 3.11 from https://www.python.org/downloads/ ^(tick "Add to PATH"^) and run again.
    exit /b 1
)
echo Using: %PYEXE%

echo.
echo ===================== [2/5] Virtual environment + packages =====================
if not exist ".venv\Scripts\python.exe" (
    %PYEXE% -m venv .venv
    if errorlevel 1 ( echo [ERROR] could not create virtual environment & exit /b 1 )
)
set "VPY=%~dp0.venv\Scripts\python.exe"
if not exist ".venv\.deps_ok" (
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 ( echo [ERROR] pip install failed & exit /b 1 )
    echo ok> ".venv\.deps_ok"
) else (
    echo Dependencies already installed.
)

if /I "%MODE%"=="data" goto :data

echo.
echo ===================== [3/5] Java + Hadoop shim for Spark =====================
if /I not "%NOSPARK%"=="--no-spark" (
    where java >nul 2>&1
    if errorlevel 1 (
        echo Java not found on PATH - trying to install Temurin 17 with winget ^(the Python code also searches standard install folders^) ...
        winget install -e --id EclipseAdoptium.Temurin.17.JDK --silent --accept-package-agreements --accept-source-agreements
    )
    "%VPY%" scripts\setup_hadoop_windows.py
) else (
    echo Spark stage disabled - skipping.
)

set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

if /I "%MODE%"=="real" goto :real
if /I "%MODE%"=="quick" goto :quick
if /I "%MODE%"=="dummy" goto :dummy
if /I "%MODE%"=="live" goto :live
echo [ERROR] unknown mode "%MODE%". Use: dummy ^| quick ^| data ^| real ^| live ^| clean
exit /b 1

:dummy
echo.
echo ===================== [4/5] Dummy data + [5/5] pipeline =====================
"%VPY%" -m ade.cli run --source dummy %NOSPARK%
if errorlevel 1 ( echo [ERROR] pipeline failed & exit /b 1 )
goto :done

:quick
echo.
echo ===================== [4/5] Dummy data + [5/5] pipeline (quick) =====================
"%VPY%" -m ade.cli run --source dummy --quick %NOSPARK%
if errorlevel 1 ( echo [ERROR] pipeline failed & exit /b 1 )
goto :done

:data
echo.
echo ===================== [4/5] Downloading real datasets into data\raw =====================
"%VPY%" scripts\download_real_data.py
exit /b %errorlevel%

:real
echo.
echo ===================== [4/5] Real datasets =====================
"%VPY%" scripts\download_real_data.py
echo.
echo ===================== [5/5] pipeline on real data =====================
"%VPY%" -m ade.cli run --source real %NOSPARK%
if errorlevel 1 ( echo [ERROR] pipeline failed & exit /b 1 )
goto :done

:live
echo.
echo ===================== Interactive live stream demo =====================
"%VPY%" -m ade.cli live %NOSPARK%
if errorlevel 1 ( echo [ERROR] live demo failed. The regular run.bat modes are unchanged. & exit /b 1 )
echo Live report : %~dp0results\live_demo\report.html
if exist "results\live_demo\report.html" start "" "results\live_demo\report.html"
endlocal
exit /b 0

:clean
echo Removing results, processed/dummy/stream data and .venv ...
rmdir /s /q results 2>nul
rmdir /s /q data\processed 2>nul
rmdir /s /q data\dummy 2>nul
rmdir /s /q data\stream 2>nul
rmdir /s /q .venv 2>nul
mkdir results & mkdir data\processed & mkdir data\dummy & mkdir data\stream
echo (data\raw is kept)
exit /b 0

:done
echo.
echo ==================== FINISHED ====================
echo Report : %~dp0results\report.html
if exist "results\report.html" start "" "results\report.html"
endlocal
exit /b 0
