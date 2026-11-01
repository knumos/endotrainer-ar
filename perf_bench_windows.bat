@echo off
REM ======================================================================
REM  Endotrainer 3D - prueba de rendimiento (sin webcam), doble clic.
REM  Usa el entorno .venv3d creado por run3d_windows.bat (ejecutalo antes una vez).
REM  Dura unos 4-6 minutos. Resultado en informes\rendimiento_*.txt y .json
REM ======================================================================
setlocal
cd /d "%~dp0"
chcp 65001 >nul 2>&1
set "VPY=.venv3d\Scripts\python.exe"
if not exist "%VPY%" (
  echo [ERROR] No existe .venv3d. Ejecuta primero run3d_windows.bat una vez para instalarlo.
  pause
  exit /b 1
)
echo Prueba de rendimiento: no toques el equipo hasta que termine. Tenlo enchufado.
"%VPY%" tools\perf_bench.py %*
echo.
echo Envia el archivo informes\rendimiento_*.txt mas reciente al desarrollador.
start "" "%~dp0informes"
pause
