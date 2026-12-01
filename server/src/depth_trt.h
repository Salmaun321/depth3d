#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <string>

// Executa o Depth Anything V2 (engine TensorRT FP16, entrada/saida FP32).
class DepthTRT {
public:
    ~DepthTRT();
    bool load(const std::string& enginePath);
    bool infer(cudaStream_t s);

    float* input()  const { return in_; }   // 1x3xHxW, RGB normalizado ImageNet
    float* output() const { return out_; }  // 1xHxW, disparidade relativa (maior = mais perto)
    int inW()  const { return inW_; }
    int inH()  const { return inH_; }
    int outW() const { return outW_; }
    int outH() const { return outH_; }

private:
    nvinfer1::IRuntime*          rt_  = nullptr;
    nvinfer1::ICudaEngine*       eng_ = nullptr;
    nvinfer1::IExecutionContext* ctx_ = nullptr;
    float* in_  = nullptr;
    float* out_ = nullptr;
    int inW_ = 0, inH_ = 0, outW_ = 0, outH_ = 0;
};
