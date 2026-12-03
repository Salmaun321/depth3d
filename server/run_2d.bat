@echo off
REM Desktop em 2D (mais nitido para texto). Ctrl+Alt+D ou botao Y no Pico alterna 2D/3D.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 --2d %*
if not errorlevel 99 pause
