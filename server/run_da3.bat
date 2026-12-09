@echo off
REM Depth Anything 3 Mono Large: formas e planos mais corretos que o V2. A IA roda em paralelo
REM e o optical flow leva a profundidade entre os resultados, entao o video continua a 60 fps.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 --engine depth_da3.engine %*
pause
