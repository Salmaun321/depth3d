@echo off
REM Arraste um arquivo de video para cima deste .bat.
REM Arquivos com SBS / HSBS / OU / TAB no nome sao tocados no 3D original (sem IA).
REM Forcar formato: acrescente  --layout 2d^|sbs^|hsbs^|ou^|hou   Ajustar sincronia:  --audio-delay 50  (ms)
chcp 65001 >nul
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
if "%~1"=="" goto semarquivo
echo Abrindo: %~nx1
depth3d_server.exe --play "%~1" --res 7680x2160 --mbps 150
echo.
echo O servidor terminou (codigo %errorlevel%).
if not errorlevel 99 pause
exit /b
:semarquivo
echo Arraste um arquivo de video para cima deste .bat
echo (ou abra pelo navegador de arquivos no Pico: clique no analogico).
if not errorlevel 99 pause
