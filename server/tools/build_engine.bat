@echo off
REM Compila o ONNX para uma engine TensorRT FP16 otimizada para a sua RTX 4090.
REM Uso: build_engine.bat depth_anything_v2_vitb_1036x588.onnx
if "%~1"=="" (
  echo Uso: build_engine.bat arquivo.onnx
  exit /b 1
)
trtexec --onnx=%1 --saveEngine=depth.engine --fp16 --builderOptimizationLevel=5 --useCudaGraph
echo.
echo Pronto: depth.engine (copie para a pasta do depth3d_server.exe)
