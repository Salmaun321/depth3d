@echo off
REM Arraste um arquivo de video para cima deste .bat.
REM Arquivos com SBS / HSBS / OU / TAB no nome sao tocados no 3D original (sem IA).
REM Forcar formato: acrescente  --layout 2d|sbs|hsbs|ou|hou   Ajustar sincronia:  --audio-delay 50  (ms)
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
if "%~1"=="" (
  echo Arraste um arquivo de video para cima deste .bat
  pause
  exit /b 1
)
depth3d_server.exe --play "%~1" --res 7680x2160 --mbps 150
pause
