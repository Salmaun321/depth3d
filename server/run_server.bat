@echo off
REM Ajuste o caminho do TensorRT se mudar de pasta.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --fps 60 --mbps 150 %*
pause
