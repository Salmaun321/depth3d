#include "depth_trt.h"
#include <windows.h>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

using namespace nvinfer1;

namespace {
class Logger : public ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) printf("[TensorRT] %s\n", msg);
    }
} gLogger;
}  // namespace

bool DepthTRT::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("Engine nao encontrada: %s\n", path.c_str()); return false; }
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    // Carrega o TensorRT instalado no PC (nvinfer_10.dll precisa estar no PATH).
    HMODULE trt = LoadLibraryA("nvinfer_10.dll");
    if (!trt) { printf("nvinfer_10.dll nao encontrada. Coloque a pasta bin/lib do TensorRT no PATH.\n"); return false; }
    using CreateFn = void* (*)(void*, int32_t);
    auto create = (CreateFn)GetProcAddress(trt, "createInferRuntime_INTERNAL");
    if (!create) { printf("createInferRuntime_INTERNAL nao encontrada no TensorRT.\n"); return false; }
    rt_ = static_cast<IRuntime*>(create(&gLogger, NV_TENSORRT_VERSION));
    if (!rt_) { printf("Falha ao criar o runtime do TensorRT.\n"); return false; }
    eng_ = rt_->deserializeCudaEngine(data.data(), data.size());
    if (!eng_) { printf("Falha ao desserializar a engine (versao do TensorRT diferente?)\n"); return false; }
    ctx_ = eng_->createExecutionContext();

    for (int i = 0; i < eng_->getNbIOTensors(); ++i) {
        const char* name = eng_->getIOTensorName(i);
        Dims d = eng_->getTensorShape(name);
        size_t count = 1;
        for (int k = 0; k < d.nbDims; ++k) count *= (size_t)d.d[k];
        const int h = (int)d.d[d.nbDims - 2], w = (int)d.d[d.nbDims - 1];

        if (eng_->getTensorIOMode(name) == TensorIOMode::kINPUT) {
            inH_ = h; inW_ = w;
            cudaMalloc(&in_, count * sizeof(float));
            ctx_->setTensorAddress(name, in_);
        } else {
            outH_ = h; outW_ = w;
            cudaMalloc(&out_, count * sizeof(float));
            ctx_->setTensorAddress(name, out_);
        }
    }
    printf("Profundidade: %s (%.0f MB), entrada %dx%d, saida %dx%d\n", path.c_str(), data.size() / 1048576.0, inW_, inH_,
           outW_, outH_);
    return in_ && out_;
}

bool DepthTRT::infer(cudaStream_t s) { return ctx_->enqueueV3(s); }

DepthTRT::~DepthTRT() {
    cudaFree(in_);
    cudaFree(out_);
    delete ctx_;
    delete eng_;
    delete rt_;
}
