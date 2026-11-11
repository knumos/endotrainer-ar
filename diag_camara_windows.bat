@echo off
REM ======================================================================
REM  Endotrainer - diagnostico de camara (EXPERIMENTAL), doble clic.
REM  Mide fps reales por backend (DSHOW/MSMF), formato (MJPG/YUY2/NV12) y resolucion.
REM  No cambia nada. Usa el entorno .venv3d (ejecuta run3d_windows.bat una vez antes).
REM  Uso: diag_camara_windows.bat [--camera 1] [--secs 3]
REM  Resultado: informes\diag_camara_*.md (tabla + config.yaml recomendado)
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
echo Cierra cualquier programa que use la camara (Zoom, Teams, el simulador). Tarda 1-3 minutos.
"%VPY%" tools\diag_camara.py %*
start "" "%~dp0informes"
pause
