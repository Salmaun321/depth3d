@echo off
REM Jogo/programa que ja gera 3D lado a lado (ex.: ReShade SuperDepth3D em SBS ou Half-SBS):
REM o servidor so transmite, sem IA. Use --input ou para em cima/embaixo.
REM Tambem da para trocar a fonte pelo painel do Pico (item "Fonte").
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 --input sbs %*
pause
