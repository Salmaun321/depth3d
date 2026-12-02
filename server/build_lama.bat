@echo off
REM Gera lama.engine (outpaint do globo ambiente) a partir de lama_fp32.onnx. Rode UMA vez, na sua maquina.
REM Se o globo com IA ficar com manchas/artefatos, apague lama.engine e troque --fp16 por nada (FP32, mais lento).
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
trtexec --onnx=lama_fp32.onnx --saveEngine=lama.engine --fp16
pause
