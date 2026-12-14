@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
title SAFER - Pose progress
"%~dp0.venv\Scripts\python.exe" -B "%~dp0view_safer_pose.py" %*
if "%~1"=="" pause
