@echo off
REM Endotrainer 3D - Windows + NVIDIA. Uso: run3d_windows.bat [--check] [pelvis^|anastomosis^|anastomosis_colon^|vats^|tamis^|uniportal] [otras opciones]
setlocal
cd /d "%~dp0"
set PY=
for %%V in (3.12 3.11 3.10) do (if not defined PY (py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V))
if not defined PY (echo [ERROR] Instala Python 3.10-3.12 de python.org ^(taichi no soporta 3.13^). & pause & exit /b 1)
if not exist .venv3d\Scripts\python.exe (
  echo Creando entorno .venv3d con %PY% ...
  %PY% -m venv .venv3d || (pause & exit /b 1)
  .venv3d\Scripts\python -m pip install --upgrade pip
  .venv3d\Scripts\python -m pip install -r requirements-3d.txt || (pause & exit /b 1)
)
where nvidia-smi >nul 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || echo [AVISO] nvidia-smi no encontrado: se usara Vulkan o CPU.
set PROC=pelvis
if /i "%1"=="--check" (.venv3d\Scripts\python main3d.py --check & pause & exit /b 0)
if /i "%1"=="pelvis" (set PROC=pelvis& shift)
if /i "%1"=="anastomosis" (set PROC=anastomosis& shift)
if /i "%1"=="anastomosis_colon" (set PROC=anastomosis_colon& shift)
if /i "%1"=="vats" (set PROC=vats& shift)
if /i "%1"=="tamis" (set PROC=tamis& shift)
if /i "%1"=="uniportal" (set PROC=uniportal& shift)
.venv3d\Scripts\python main3d.py --proc %PROC% %1 %2 %3 %4 %5 %6
pause
