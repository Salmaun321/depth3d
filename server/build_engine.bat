@echo off
REM Gera depth.engine a partir do ONNX (rode UMA vez, na sua maquina, com a 4090).
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
trtexec --onnx=depth_anything_v2_vitb_1036x588.onnx --saveEngine=depth.engine --fp16 --builderOptimizationLevel=5
if not errorlevel 99 pause
