@echo off
REM Gera depth_large.engine (modelo Large) a partir do ONNX. Rode UMA vez; leva alguns minutos.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
trtexec --onnx=depth_anything_v2_vitl_1036x588.onnx --saveEngine=depth_large.engine --fp16 --builderOptimizationLevel=5
pause
