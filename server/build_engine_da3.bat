@echo off
REM Gera depth_da3.engine (Depth Anything 3 Mono Large) a partir do ONNX. Rode UMA vez; leva alguns minutos.
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
trtexec --onnx=da3mono_large_1036x588.onnx --saveEngine=depth_da3.engine --fp16 --builderOptimizationLevel=5
pause
