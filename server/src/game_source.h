#pragma once
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "game_share.h"

using Microsoft::WRL::ComPtr;

// Fonte "jogo": importa direto no CUDA (memoria externa) as texturas que o add-on do ReShade compartilha
// (imagem + depth R32F), sem passar pelo DirectX 11.
class GameSource {
public:
    ~GameSource();
    bool init(IDXGIAdapter1* adapter);
    bool available();
    // Prepara o frame mais recente e entrega texturas CUDA (imagem BGRA normalizada e depth float).
    bool acquire(cudaStream_t s, cudaTextureObject_t& color, cudaTextureObject_t& depth);
    void release(cudaStream_t) {}
    const char* reason();
    uint32_t frameCounter() const { return sh_ ? sh_->frame : 0; }
    int width() const { return w_; }
    int height() const { return h_; }

private:
    bool openTextures();
    void closeTextures();
    struct Imported {
        cudaExternalMemory_t mem = nullptr;
        cudaMipmappedArray_t mip = nullptr;
        cudaArray_t arr = nullptr;
        cudaTextureObject_t tex = 0;
    };
    bool import(uint64_t handle, uint32_t format, int w, int h, bool depth, Imported& out, const char* what, int i);

    ComPtr<ID3D12Device> d3d12_;
    HANDLE map_ = nullptr;
    const gameshare::Header* sh_ = nullptr;
    uint32_t generation_ = 0, lastFrame_ = 0, failedGeneration_ = 0;
    ULONGLONG lastFrameTick_ = 0;
    bool open_ = false;
    int w_ = 0, h_ = 0, dw_ = 0, dh_ = 0, colorFmt_ = 0;
    HANDLE proc_ = nullptr;
    Imported color_[gameshare::kSlots], depth_[gameshare::kSlots];
    cudaExternalSemaphore_t sem_ = nullptr;  // fence do jogo (le o frame mais novo)
public:
    bool hasFence() const { return sem_ != nullptr; }
private:
    cudaArray_t canvas_ = nullptr;
    cudaSurfaceObject_t canvasSurf_ = 0;
    cudaTextureObject_t canvasTex_ = 0;
};
