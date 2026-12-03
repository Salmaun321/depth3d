#include "fruc.h"
#include "kernels.h"
#include <cstdio>

Fruc::~Fruc() { cudaFree(prev_); }

bool Fruc::ensure(CUcontext ctx, int ow, int h, cudaStream_t s) {
    if (failed_) return false;
    if (of_ && ow == w_ && h == h_) return true;
    of_.reset();
    cudaFree(prev_);
    prev_ = nullptr;
    have_ = false;
    w_ = ow; h_ = h;
    div_ = (ow + 2047) / 2048;  // fluxo calculado com no maximo ~2048 px de largura
    if (div_ < 1) div_ = 1;
    of_ = std::make_unique<OpticalFlow>();
    if (!of_->init(ctx, ow / div_, h / div_, s) ||
        cudaMallocPitch(&prev_, &prevPitch_, (size_t)ow * 4, h) != cudaSuccess) {
        printf("Interpolacao de frames: optical flow indisponivel.\n");
        failed_ = true;
        of_.reset();
        return false;
    }
    printf("Interpolacao de frames: %dx%d (fluxo em %dx%d) -> 90 fps\n", ow, h, ow / div_, h / div_);
    return true;
}

bool Fruc::analyze(const uint8_t* cur, size_t pitch, cudaStream_t s) {
    slot_ = of_->runBGRA(cur, pitch, div_, s);
    return have_ && slot_ >= 0;
}

void Fruc::interp(const uint8_t* cur, size_t pitch, float t, int eyeW, uint8_t* out, size_t opitch, cudaStream_t s) {
    launchFruc(prev_, prevPitch_, cur, pitch, out, opitch, w_, h_, eyeW, of_->flow(slot_), of_->flowPitch(slot_),
               of_->flowW(), of_->flowH(), div_, t, s);
}

void Fruc::storePrev(const uint8_t* cur, size_t pitch, cudaStream_t s) {
    cudaMemcpy2DAsync(prev_, prevPitch_, cur, pitch, (size_t)w_ * 4, h_, cudaMemcpyDeviceToDevice, s);
    have_ = true;
}
