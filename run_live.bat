@echo off
title Adaptive Ensemble Selection - interactive live demo
call "%~dp0run.bat" live %*
if errorlevel 1 echo Live demo did not complete. The original run_spark.bat and run_no_spark.bat launchers are still available.
pause
