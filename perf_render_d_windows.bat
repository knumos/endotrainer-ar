@echo off
REM ======================================================================
REM  Endotrainer 3D - opcion D (mejora visual): A/B de rendimiento, doble clic.
REM  NO sustituye a perf_bench_windows.bat. Usa .venv3d (run3d_windows.bat una vez antes).
REM  Pares OFF/AUTO intercalados, preset media, pelvis (1 mano) y colecistectomia (2 manos),
REM  3 repeticiones de 40 s, con timers GL por pasada. Dura unos 10-12 minutos.
REM  Al final, un caso corto por modo con el profiler de kernels de fisica (Taichi/CUDA).
REM  Resultado: informes\rendimiento_*.txt y .json (columnas gl_ms, etapas por frame,
REM  seccion render_d y seccion KERNELS de fisica)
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
echo Prueba A/B de la opcion D: no toques el equipo hasta que termine. Tenlo enchufado.
"%VPY%" tools\perf_bench.py --presets media --modos una_mano,colecisto --ab-render-d off,auto --repeticiones 3 --segundos 40 --gl-timers --perfil-fisica %*
echo.
echo Envia el archivo informes\rendimiento_*.txt y .json mas recientes al desarrollador.
start "" "%~dp0informes"
pause
