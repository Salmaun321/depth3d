@echo off
REM Ajuste o caminho do TensorRT se mudar de pasta.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
REM Exemplos de --res: 7680x2160 (Full SBS 4K), 5120x1440, 3840x1080 (Full SBS 1080p)
REM Pastas extras de midia para o navegador do Pico (pode repetir, aceita \\NAS\pasta):
REM   --media "D:\Filmes" --media "\\NAS\Videos"
depth3d_server.exe --monitor 0 --res 7680x2160 --fps 60 --mbps 150 %*
pause
