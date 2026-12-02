@echo off
REM Gera as engines do LaMa (globo ambiente preenchido pela IA) a partir dos lama_<N>.onnx. Rode UMA vez, na sua maquina.
REM Cada resolucao (256, 384, 512, 768) vira lama_<N>.engine; o slider no Pico escolhe entre as que existirem.
REM Se o globo com IA ficar com manchas/artefatos, apague os .engine e tire o --fp16 abaixo (FP32, mais lento).
set TRT=H:\down\TensorRT-10.16.1.11
set PATH=%TRT%\bin;%TRT%\lib;%PATH%
cd /d "%~dp0"
for %%N in (256 384 512 768) do (
  if exist lama_%%N.onnx (
    echo === LaMa %%N x %%N ===
    trtexec --onnx=lama_%%N.onnx --saveEngine=lama_%%N.engine --fp16
  )
)
if exist lama_fp32.onnx if not exist lama_512.onnx (
  echo === LaMa 512 x 512 (arquivo antigo lama_fp32.onnx) ===
  trtexec --onnx=lama_fp32.onnx --saveEngine=lama_512.engine --fp16
)
pause
