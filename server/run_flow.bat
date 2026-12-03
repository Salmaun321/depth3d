@echo off
REM Igual ao run_server, com o NVIDIA Optical Flow ligado e a IA a cada 2 frames (pode trocar no menu do Pico).
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 --flow --ai-every 2 %*
if not errorlevel 99 pause
