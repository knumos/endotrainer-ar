@echo off
REM ======================================================================
REM  Endotrainer 3D - ACTUALIZAR y abrir (doble clic).
REM  1) git pull --ff-only  (trae la ultima version de GitHub sin mezclar nada)
REM  2) abre el simulador como siempre: run3d_windows.bat (con los mismos argumentos)
REM  Uso: actualizar.bat            (menu)
REM       actualizar.bat pelvis     (o cualquier opcion de run3d_windows.bat)
REM  config.yaml, calibracion_pinzas.json, sessions\ e informes\ no se suben a git: no se tocan.
REM ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul 2>&1

where git >nul 2>&1
if errorlevel 1 (
  echo.
  echo [ERROR] No se encontro git en el PATH: no se puede actualizar.
  echo   Instala Git for Windows: https://git-scm.com/download/win
  echo   Se abrira la version que ya tienes.
  pause
  goto :lanzar
)
git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
  echo.
  echo [ERROR] Esta carpeta no es un clon de git: "%CD%"
  echo   Se abrira la version que ya tienes sin actualizar.
  pause
  goto :lanzar
)

echo Buscando actualizaciones (git pull --ff-only) ...
git pull --ff-only
if errorlevel 1 (
  echo.
  echo [ERROR] No se pudo actualizar sin mezclar cambios ^(fast-forward^).
  echo   Causas habituales:
  echo    - modificaste archivos del repositorio en esta carpeta ^(cambios locales^);
  echo    - tu copia tiene commits propios que no estan en GitHub;
  echo    - no hay internet o GitHub pidio iniciar sesion.
  echo   Archivos con cambios locales:
  git status --short
  echo   Para descartar los cambios locales de un archivo: git checkout -- ARCHIVO
  echo   Se abrira la version que ya tienes ^(sin actualizar^).
  pause
  goto :lanzar
)
git log -1 --date=short --format="Version local: %%h del %%cd"

:lanzar
call run3d_windows.bat %*
exit /b %errorlevel%
