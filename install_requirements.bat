@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ===============================================================
echo  SenseNova U1.5 AEGIS - OPTIONAL recovery installer
echo ===============================================================
echo.

set "PY="

REM ComfyUI portable layout:
REM <portable>\python_embeded\python.exe
REM <portable>\ComfyUI\custom_nodes\<this node>\
for %%P in (
  "%~dp0..\..\..\python_embeded\python.exe"
  "%~dp0..\..\..\..\python_embeded\python.exe"
  "%~dp0..\..\python_embeded\python.exe"
  "%~dp0..\python_embeded\python.exe"
) do (
  if not defined PY if exist "%%~fP" set "PY=%%~fP"
)

if not defined PY (
  for /f "delims=" %%P in ('where python.exe 2^>nul') do (
    if not defined PY set "PY=%%P"
  )
)

if not defined PY (
  echo [ERROR] Could not find ComfyUI portable python_embeded\python.exe.
  echo Expected layout:
  echo   ComfyUI_windows_portable\python_embeded\python.exe
  echo   ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI-SenseNova-U1.5-AEGIS\
  pause
  exit /b 1
)

echo [OK] Python:
echo      %PY%
"%PY%" -c "import sys; print('[OK] executable:', sys.executable); print('[OK] version:', sys.version)"
if errorlevel 1 goto :fail

echo.
echo [1/4] Validating shared ComfyUI environment and auxiliary packages...
"%PY%" -s ensure_environment.py
if errorlevel 1 goto :fail

echo.
echo [2/4] Vendoring official OpenSenseNova U1.5-capable runtime...
"%PY%" -s bootstrap_runtime.py
if errorlevel 1 goto :fail

echo.
echo [3/4] Fetching local-loader helpers and config/tokenizer only...
"%PY%" -s bootstrap_helpers.py
if errorlevel 1 goto :fail

echo.
echo [4/4] Import self-test...
"%PY%" -s self_test.py
if errorlevel 1 goto :fail

echo.
echo ===============================================================
echo [OK] SenseNova U1.5 AEGIS installation is ready.
echo      Restart ComfyUI.
echo ===============================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Installation/self-test failed. No ComfyUI core packages were intentionally replaced.
pause
exit /b 1
