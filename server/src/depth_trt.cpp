#include "depth_trt.h"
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

    rt_ = createInferRuntime(gLogger);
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
    printf("Profundidade: entrada %dx%d, saida %dx%d\n", inW_, inH_, outW_, outH_);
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
