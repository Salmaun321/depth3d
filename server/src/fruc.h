#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include "optical_flow.h"

// Interpolacao de frames (FRUC) com o NVIDIA Optical Flow Accelerator: quando a fonte tem menos fps que o alvo
// (90), gera os frames intermediarios entre o frame anterior e o atual. Custa 1 frame da fonte de atraso.
class Fruc {
public:
    ~Fruc();
    // Prepara para frames ow x h (recria se mudar). false = optical flow indisponivel.
    bool ensure(CUcontext ctx, int ow, int h, cudaStream_t s);
    void reset() { have_ = false; if (of_) of_->reset(); }
    // Calcula o fluxo do frame atual para o anterior. false = ainda nao ha frame anterior.
    bool analyze(const uint8_t* cur, size_t pitch, cudaStream_t s);
    void interp(const uint8_t* cur, size_t pitch, float t, int eyeW, uint8_t* out, size_t opitch, cudaStream_t s);
    void storePrev(const uint8_t* cur, size_t pitch, cudaStream_t s);
    bool failed() const { return failed_; }

private:
    std::unique_ptr<OpticalFlow> of_;
    uint8_t* prev_ = nullptr;
    size_t prevPitch_ = 0;
    int w_ = 0, h_ = 0, div_ = 1, slot_ = -1;
    bool have_ = false, failed_ = false;
};
