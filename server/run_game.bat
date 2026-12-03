@echo off
REM Modo jogo: usa a imagem e o depth buffer reais do jogo (add-on Depth3D do ReShade), sem IA.
REM Atalhos no PC: Ctrl+Alt+Home/End = curva de profundidade | Ctrl+Alt+R = depth invertido (auto/sim/nao)
REM                Ctrl+Alt+F = depth de cabeca para baixo   | Ctrl+Alt+Cima/Baixo, Esq/Dir = forca e convergencia
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 --input game %*
if not errorlevel 99 pause
