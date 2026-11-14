@echo off
REM ======================================================================
REM  Endotrainer 3D - abre el menu con calidad "alta" (doble clic).
REM  Equivale a: run3d_windows.bat --preset alta
REM ======================================================================
cd /d "%~dp0"
call run3d_windows.bat --preset alta
