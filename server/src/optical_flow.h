#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

// Optical flow em hardware (NVIDIA Optical Flow Accelerator da 4090), na resolucao do mapa de profundidade.
// Cada chamada de run() calcula o movimento do frame anterior para o atual.
class OpticalFlow {
public:
    ~OpticalFlow();
    bool init(CUcontext ctx, int w, int h, cudaStream_t s);
    // Calcula o fluxo do frame atual (textura da imagem) para o anterior. Retorna o slot do resultado (0..kRing-1)
    // ou -1 se ainda nao ha frame anterior / falhou.
    int run(cudaTextureObject_t tex, cudaStream_t s);
    // Igual, a partir de um buffer BGRA (w*div x h*div), reduzido por div.
    int runBGRA(const uint8_t* src, size_t pitch, int div, cudaStream_t s);
    void reset() { havePrev_ = false; }
    bool ok() const { return ok_; }

    static constexpr int kRing = 8;
    const short2* flow(int slot) const { return outPtr_[slot]; }
    size_t flowPitch(int slot) const { return outPitch_[slot]; }
    int flowW() const { return fw_; }
    int flowH() const { return fh_; }

private:
    int execute();
    void* fn_ = nullptr;   // NV_OF_CUDA_API_FUNCTION_LIST*
    void* hOf_ = nullptr;
    void* in_[2] = {};
    void* out_[kRing] = {};
    uint8_t* inPtr_[2] = {};
    size_t inPitch_[2] = {};
    short2* outPtr_[kRing] = {};
    size_t outPitch_[kRing] = {};
    int w_ = 0, h_ = 0, fw_ = 0, fh_ = 0, cur_ = 0, slot_ = 0;
    bool havePrev_ = false, ok_ = false;
};
