@echo off
REM ======================================================================
REM  Endotrainer 3D - ACTUALIZAR y abrir (doble clic).
REM  1) git pull --ff-only  (trae la ultima version de GitHub sin mezclar nada)
REM  2) abre el simulador como siempre: run3d_windows.bat (con los mismos argumentos)
REM  Uso: actualizar.bat            (menu)
REM       actualizar.bat pelvis     (o cualquier opcion de run3d_windows.bat)
REM  config.yaml, calibracion_pinzas.json, sessions\ e informes\ no se suben a git: no se tocan.
REM  1.3.58: si git no esta en el PATH se usa el git que trae GitHub Desktop
REM          (o Git for Windows en sus carpetas habituales).
REM          Se ejecuta desde una copia en %TEMP% y todo va en un bloque ( ),
REM          asi git puede reemplazar este mismo archivo al actualizar sin romperlo.
REM ======================================================================
setlocal EnableExtensions EnableDelayedExpansion
(
if not defined ENDO_ACT_TMP (
  set "ENDO_ACT_TMP=1"
  set "ENDO_ACT_DIR=%~dp0"
  copy /y "%~f0" "%TEMP%\endotrainer_actualizar.bat" >nul 2>&1
  if not errorlevel 1 (
    "%ComSpec%" /d /c ""%TEMP%\endotrainer_actualizar.bat" %*"
    exit /b !errorlevel!
  )
)
if defined ENDO_ACT_DIR (cd /d "%ENDO_ACT_DIR%") else (cd /d "%~dp0")
chcp 65001 >nul 2>&1
set "GIT_TERMINAL_PROMPT=0"
set "ARGS=%*"
set "GIT="
for /f "delims=" %%G in ('where git 2^>nul') do if not defined GIT set "GIT=%%G"
if not defined GIT for /f "delims=" %%D in ('dir /b /ad /o-n "%LOCALAPPDATA%\GitHubDesktop\app-*" 2^>nul') do (
  if not defined GIT if exist "%LOCALAPPDATA%\GitHubDesktop\%%D\resources\app\git\cmd\git.exe" set "GIT=%LOCALAPPDATA%\GitHubDesktop\%%D\resources\app\git\cmd\git.exe"
)
if not defined GIT if exist "%ProgramFiles%\Git\cmd\git.exe" set "GIT=%ProgramFiles%\Git\cmd\git.exe"
if not defined GIT if exist "%ProgramFiles(x86)%\Git\cmd\git.exe" set "GIT=%ProgramFiles(x86)%\Git\cmd\git.exe"
if not defined GIT if exist "%LOCALAPPDATA%\Programs\Git\cmd\git.exe" set "GIT=%LOCALAPPDATA%\Programs\Git\cmd\git.exe"
set "SEGUIR=1"
if not defined GIT (
  echo.
  echo [ERROR] No se encontro git ni GitHub Desktop: no se puede actualizar.
  echo   Instala GitHub Desktop o Git for Windows: https://git-scm.com/download/win
  echo   Se abrira la version que ya tienes.
  pause
  set "SEGUIR="
)
if defined SEGUIR (
  "%GIT%" rev-parse --is-inside-work-tree >nul 2>&1
  if errorlevel 1 (
    echo.
    echo [ERROR] Esta carpeta no es un clon de git: "%CD%"
    echo   Se abrira la version que ya tienes sin actualizar.
    pause
    set "SEGUIR="
  )
)
if defined SEGUIR (
  set "ANTES="
  for /f "usebackq delims=" %%H in (`"%GIT%" rev-parse --short HEAD 2^>nul`) do set "ANTES=%%H"
  echo Buscando actualizaciones ^(git pull --ff-only^) ...
  "%GIT%" pull --ff-only
  if errorlevel 1 (
    echo.
    echo [ERROR] No se pudo actualizar sin mezclar cambios ^(fast-forward^).
    echo   Causas habituales:
    echo    - modificaste archivos del repositorio en esta carpeta ^(cambios locales^);
    echo    - tu copia tiene commits propios que no estan en GitHub;
    echo    - no hay internet o GitHub pidio iniciar sesion.
    echo   Archivos con cambios locales:
    "%GIT%" status --short
    echo   Para descartar los cambios locales de un archivo: git checkout -- ARCHIVO
    echo   Se abrira la version que ya tienes ^(sin actualizar^).
    pause
  ) else (
    set "DESPUES="
    for /f "usebackq delims=" %%H in (`"%GIT%" rev-parse --short HEAD 2^>nul`) do set "DESPUES=%%H"
    if "!ANTES!"=="!DESPUES!" (echo Ya tenias la ultima version.) else (echo Actualizado: !ANTES! -^> !DESPUES!)
  )
  "%GIT%" log -1 --date=short --format="Version local: %%h del %%cd"
)
call run3d_windows.bat !ARGS!
exit /b !errorlevel!
)
