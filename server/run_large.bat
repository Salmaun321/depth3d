@echo off
REM Modelo Large (profundidade mais detalhada). A IA roda em paralelo e o optical flow
REM leva a profundidade entre os resultados, entao o video continua a 60 fps.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 --engine depth_large.engine %*
pause
