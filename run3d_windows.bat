@echo off
REM ======================================================================
REM  Endotrainer 3D - lanzador para Windows + NVIDIA
REM  Uso: run3d_windows.bat                 (menu)
REM       run3d_windows.bat pelvis|anastomosis|anastomosis_colon|vats|tamis|uniportal|tamis_cierre|ivor_abdominal|ivor_toracica|ivor_anastomosis|hemicolectomia_der|hemicolectomia_izq|anastomosis_ileocolica|gastrectomia_distal|anastomosis_gastroyeyunal|resection_anterior_baja|anastomosis_colorrectal|apendicectomia|colecistectomia [opciones]
REM       run3d_windows.bat --setup         asistente de primer uso (camara, colores, ArUco)
REM       run3d_windows.bat --check         diagnostico rapido + elige calidad por FPS
REM       run3d_windows.bat --selftest      autodiagnostico completo -> carpeta informes\
REM       run3d_windows.bat --2d            version 2D (superposicion AR, sin GPU)
REM       run3d_windows.bat --reinstall     borra y recrea el entorno .venv3d
REM ======================================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul 2>&1
set "VENV=.venv3d"
set "VPY=%VENV%\Scripts\python.exe"

if /i "%~1"=="--reinstall" (
  echo Borrando %VENV% ...
  if exist "%VENV%" rmdir /s /q "%VENV%"
  shift
)

REM ---- 1. Python 3.10-3.12 (taichi no publica paquetes para 3.13+) ----
set "PY="
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo [ERROR] No se encontro Python 3.10, 3.11 o 3.12.
  echo   1. Descarga Python 3.12 de https://www.python.org/downloads/windows/
  echo   2. En el instalador marca "Add python.exe to PATH" y "py launcher".
  echo   3. Vuelve a ejecutar este archivo.
  echo   Nota: Python 3.13 o superior NO sirve para el motor 3D.
  pause
  exit /b 1
)

REM ---- 2. Entorno virtual y dependencias (se reinstalan si cambia requirements-3d.txt) ----
if not exist "%VPY%" (
  echo Creando entorno %VENV% con !PY! ...
  !PY! -m venv "%VENV%"
  if errorlevel 1 (
    echo [ERROR] No se pudo crear el entorno virtual. Prueba: run3d_windows.bat --reinstall
    pause
    exit /b 1
  )
)
set "NEEDDEPS=1"
if exist "%VENV%\deps_ok.txt" (
  fc /b requirements-3d.txt "%VENV%\deps_ok.txt" >nul 2>&1 && set "NEEDDEPS=0"
)
if "!NEEDDEPS!"=="1" (
  echo Instalando dependencias ^(necesita internet, 2-5 minutos la primera vez^) ...
  REM Eliminar variantes que comparten cv2 ANTES de reinstalar desde los requisitos.
  "%VPY%" -m pip uninstall -y opencv-python opencv-python-headless >nul 2>&1
  "%VPY%" -m pip install --force-reinstall -r requirements-3d.txt
  if errorlevel 1 (
    echo Reintentando la instalacion ...
    "%VPY%" -m pip install --force-reinstall -r requirements-3d.txt
  )
  if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de dependencias. Revisa la conexion a internet y vuelve a ejecutar.
    echo         Si persiste: run3d_windows.bat --reinstall
    pause
    exit /b 1
  )
  copy /y requirements-3d.txt "%VENV%\deps_ok.txt" >nul
)

where nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo [AVISO] nvidia-smi no encontrado: instala el driver NVIDIA reciente; mientras tanto se usara Vulkan o CPU.
) else (
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
)

REM ---- 3. Acciones especiales ----
if /i "%~1"=="--setup" ( "%VPY%" main3d.py --setup & pause & exit /b 0 )
if /i "%~1"=="--check" ( "%VPY%" main3d.py --check & pause & exit /b 0 )
if /i "%~1"=="--selftest" (
  "%VPY%" main3d.py --selftest
  echo.
  echo Envia el archivo informes\autotest_*.txt mas reciente al desarrollador.
  start "" "%~dp0informes"
  pause
  exit /b 0
)
if /i "%~1"=="--2d" ( "%VPY%" main.py & pause & exit /b 0 )

REM ---- 4. Primer uso: asistente + diagnostico (solo la primera vez) ----
if not exist ".primer_uso_ok" if "%~1"=="" (
  echo.
  echo === PRIMER USO: asistente de camara y colores, despues diagnostico ===
  "%VPY%" main3d.py --setup
  "%VPY%" main3d.py --check
)

REM ---- 5. Procedimiento ----
set "PROC="
for %%P in (pelvis anastomosis anastomosis_colon vats tamis uniportal tamis_cierre ivor_abdominal ivor_toracica ivor_anastomosis hemicolectomia_der hemicolectomia_izq anastomosis_ileocolica gastrectomia_distal anastomosis_gastroyeyunal resection_anterior_baja anastomosis_colorrectal apendicectomia colecistectomia drill_posicion drill_agarre drill_transferencia drill_clipaje drill_corte drill_energia drill_esponja drill_nudo_virtual drill_sutura_continua drill_needle_targeting drill_ring_tower drill_recorrer_intestino drill_cateter) do (
  if /i "%~1"=="%%P" set "PROC=%%P"
)
if defined PROC (
  shift
)
if "!PROC!"=="__2d" ( "%VPY%" main.py & pause & exit /b 0 )
if defined PROC (
  "%VPY%" main3d.py --proc !PROC! %1 %2 %3 %4 %5 %6
) else (
  REM sin procedimiento: menu grafico (las teclas 1-6, A-N siguen siendo atajos)
  "%VPY%" main3d.py %1 %2 %3 %4 %5 %6
)
pause
exit /b 0

:menu
echo.
echo  Endotrainer 3D - elige procedimiento (agrupado por nivel N0-N4; se recomienda, no se bloquea):
echo   == N0 Habilidades basicas ==
echo    2 Anastomosis intestino delgado
echo   == N1 Procedimientos basicos ==
echo    A Apendicectomia: arteria apendicular + ventana en la base (APROXIMADO)
echo    B Colecistectomia: vision critica de seguridad antes de ligar (APROXIMADO)
echo   == N2 Intermedios ==
echo    1 Linfadenectomia pelvica + diseccion
echo    4 VATS izquierda (4L / 7 / 10L)
echo    5 TAMIS (escision de espesor completo)
echo    C TAMIS: cierre del defecto (sutura)
echo   == N3 Avanzados oncologicos ==
echo    H Hemicolectomia derecha: control vascular + D2 + movilizacion
echo    J Anastomosis ileocolica
echo    I Hemicolectomia izquierda: control vascular + D2 + movilizacion
echo    3 Anastomosis colocolica (tras hemi izquierda)
echo    E Ivor Lewis 1/3: fase abdominal
echo   == N4 Expertos ==
echo    K Gastrectomia distal: control vascular + D2 + movilizacion
echo    L Anastomosis gastroyeyunal manual (APROXIMADO)
echo    M Reseccion anterior baja: ligadura alta AMI + D3 + TME (APROXIMADO)
echo    N Anastomosis colorrectal manual (APROXIMADO)
echo    F Ivor Lewis 2/3: fase toracica (VATS dcha.)
echo    G Ivor Lewis 3/3: anastomosis esofagogastrica
echo    6 Uniportal (sleeve bronquial)
echo   == Calentamiento tipo FLS ==
echo      en el menu grafico (teclas R-Z, D, O, 7, 8) o: run3d_windows.bat drill_posicion / drill_agarre / drill_transferencia / drill_clipaje / drill_corte / drill_energia / drill_esponja / drill_nudo_virtual / drill_sutura_continua / drill_needle_targeting / drill_ring_tower / drill_recorrer_intestino / drill_cateter
echo   == Herramientas ==
echo    7 Version 2D (sin GPU)
echo    8 Asistente de camara y colores
echo    9 Autodiagnostico (informe para enviar)
choice /c 123456789CEFGHIJKLMNAB /n /m "Numero: "
set "OPT=%errorlevel%"
if "%OPT%"=="1" set "PROC=pelvis"
if "%OPT%"=="2" set "PROC=anastomosis"
if "%OPT%"=="3" set "PROC=anastomosis_colon"
if "%OPT%"=="4" set "PROC=vats"
if "%OPT%"=="5" set "PROC=tamis"
if "%OPT%"=="6" set "PROC=uniportal"
if "%OPT%"=="7" set "PROC=__2d"
if "%OPT%"=="8" ( "%VPY%" main3d.py --setup & goto :menu )
if "%OPT%"=="10" set "PROC=tamis_cierre"
if "%OPT%"=="11" set "PROC=ivor_abdominal"
if "%OPT%"=="12" set "PROC=ivor_toracica"
if "%OPT%"=="13" set "PROC=ivor_anastomosis"
if "%OPT%"=="14" set "PROC=hemicolectomia_der"
if "%OPT%"=="15" set "PROC=hemicolectomia_izq"
if "%OPT%"=="16" set "PROC=anastomosis_ileocolica"
if "%OPT%"=="17" set "PROC=gastrectomia_distal"
if "%OPT%"=="18" set "PROC=anastomosis_gastroyeyunal"
if "%OPT%"=="19" set "PROC=resection_anterior_baja"
if "%OPT%"=="20" set "PROC=anastomosis_colorrectal"
if "%OPT%"=="21" set "PROC=apendicectomia"
if "%OPT%"=="22" set "PROC=colecistectomia"
if "%OPT%"=="9" ( "%VPY%" main3d.py --selftest & start "" "%~dp0informes" & goto :menu )
exit /b 0
