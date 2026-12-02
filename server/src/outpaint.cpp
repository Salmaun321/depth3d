#include "outpaint.h"
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

using namespace nvinfer1;

void launchOpPrep(cudaTextureObject_t src, const float area[4], int x0, int y0, int x1, int y1, float* img, float* mask,
                  int n, cudaStream_t s);
void launchOpPost(const float* out, float scale, float* hist, uint8_t* rgb, int n, int m, float alpha, bool reset,
                  cudaStream_t s);

namespace {
class OpLogger : public ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) printf("[TensorRT/LaMa] %s\n", msg);
    }
} gOpLogger;

long long msNow() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace

bool Outpaint::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    HMODULE trt = LoadLibraryA("nvinfer_10.dll");
    if (!trt) return false;
    using CreateFn = void* (*)(void*, int32_t);
    auto create = (CreateFn)GetProcAddress(trt, "createInferRuntime_INTERNAL");
    if (!create) return false;
    rt_ = static_cast<IRuntime*>(create(&gOpLogger, NV_TENSORRT_VERSION));
    if (!rt_) return false;
    eng_ = rt_->deserializeCudaEngine(data.data(), data.size());
    if (!eng_) { printf("Outpaint (LaMa): falha ao carregar a engine (gere de novo com build_lama.bat).\n"); return false; }
    ctx_ = eng_->createExecutionContext();
    {
        const Dims d0 = eng_->getTensorShape(eng_->getIOTensorName(0));
        n_ = d0.nbDims == 4 ? (int)d0.d[3] : 0;
    }
    // tamanho enviado ao Pico acompanha a resolucao do modelo: 256->128, 384->256, 512->384, 768->512
    m_ = n_ <= 256 ? 128 : (n_ <= 384 ? 256 : (n_ <= 512 ? 384 : 512));
    if (n_ < 128 || n_ > 1024) {
        printf("Outpaint (LaMa): resolucao do modelo invalida (%d).\n", n_);
        delete ctx_;
        ctx_ = nullptr;
        return false;
    }
    const size_t n = (size_t)n_ * n_;
    bool ok = cudaMalloc(&img_, 3 * n * sizeof(float)) == cudaSuccess && cudaMalloc(&mask_, n * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&out_, 3 * n * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&hist_, 3 * (size_t)m_ * m_ * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&rgbDev_, (size_t)m_ * m_ * 3) == cudaSuccess && cudaMallocHost(&rgbHost_, (size_t)m_ * m_ * 3) == cudaSuccess;
    int inputs = 0;
    for (int i = 0; i < eng_->getNbIOTensors() && ok; ++i) {
        const char* name = eng_->getIOTensorName(i);
        const Dims d = eng_->getTensorShape(name);
        if (d.nbDims != 4 || d.d[2] != n_ || d.d[3] != n_) {
            printf("Outpaint (LaMa): tensor %s com formato inesperado.\n", name);
            ok = false;
            break;
        }
        if (eng_->getTensorIOMode(name) == TensorIOMode::kINPUT) {
            ctx_->setTensorAddress(name, d.d[1] == 1 ? mask_ : img_);
            ++inputs;
        } else {
            ctx_->setTensorAddress(name, out_);
        }
    }
    if (!ok || inputs != 2) {
        delete ctx_;
        ctx_ = nullptr;
        printf("Outpaint (LaMa): engine incompativel.\n");
        return false;
    }
    cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&evPrep_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&evDone_, cudaEventDisableTiming);
    printf("Outpaint (LaMa): %s carregado (%dx%d, envia %dx%d ao Pico, %.0f MB).\n", path.c_str(), n_, n_, m_, m_,
           data.size() / 1048576.0);
    return true;
}

bool Outpaint::tick(cudaTextureObject_t tex, const float area[4], float aspect, float frac, int intervalMs, cudaStream_t st,
                    std::vector<uint8_t>& rgb, float rect[4]) {
    if (!ctx_) return false;
    bool got = false;
    if (busy_ && cudaEventQuery(evDone_) == cudaSuccess) {
        busy_ = false;
        if (!scaleKnown_) {  // algumas exportacoes devolvem 0..255, outras 0..1
            std::vector<float> probe(4096);
            cudaMemcpy(probe.data(), out_, probe.size() * sizeof(float), cudaMemcpyDeviceToHost);
            float mx = 0.f;
            for (float v : probe) if (std::isfinite(v)) mx = std::max(mx, v);
            outScale_ = mx > 2.f ? 1.f / 255.f : 1.f;
            scaleKnown_ = true;
        }
        const bool rst = resetHist_ || memcmp(busyRect_, rect_, sizeof(rect_)) != 0;
        resetHist_ = false;
        memcpy(rect_, busyRect_, sizeof(rect_));
        launchOpPost(out_, outScale_, hist_, rgbDev_, n_, m_, 0.35f, rst, st_);
        cudaMemcpyAsync(rgbHost_, rgbDev_, (size_t)m_ * m_ * 3, cudaMemcpyDeviceToHost, st_);
        cudaStreamSynchronize(st_);
        rgb.assign(rgbHost_, rgbHost_ + (size_t)m_ * m_ * 3);
        memcpy(rect, rect_, sizeof(rect_));
        got = true;
    }
    const long long now = msNow();
    if (!busy_ && now - lastStartMs_ >= intervalMs) {
        lastStartMs_ = now;
        // a imagem fica no meio da tela gerada, ocupando a fracao frac da largura (a IA inventa o resto)
        aspect = std::isfinite(aspect) && aspect > 0.2f ? aspect : 16.f / 9.f;
        frac = std::min(0.9f, std::max(0.2f, frac));
        int cw = (int)lrintf(n_ * frac), ch = (int)lrintf(cw / aspect);
        if (ch > n_ * 9 / 10) { ch = n_ * 9 / 10; cw = (int)lrintf(ch * aspect); }
        ch = std::max(16, ch);
        const int x0 = (n_ - cw) / 2, y0 = (n_ - ch) / 2;
        launchOpPrep(tex, area, x0, y0, x0 + cw, y0 + ch, img_, mask_, n_, st);
        cudaEventRecord(evPrep_, st);
        cudaStreamWaitEvent(st_, evPrep_, 0);
        ctx_->enqueueV3(st_);
        cudaEventRecord(evDone_, st_);
        busy_ = true;
        busyRect_[0] = (float)x0 / n_;
        busyRect_[1] = (float)y0 / n_;
        busyRect_[2] = (float)(x0 + cw) / n_;
        busyRect_[3] = (float)(y0 + ch) / n_;
    }
    return got;
}

Outpaint::~Outpaint() {
    if (st_) cudaStreamSynchronize(st_);
    cudaFree(img_);
    cudaFree(mask_);
    cudaFree(out_);
    cudaFree(hist_);
    cudaFree(rgbDev_);
    if (rgbHost_) cudaFreeHost(rgbHost_);
    delete ctx_;
    delete eng_;
    delete rt_;
}
