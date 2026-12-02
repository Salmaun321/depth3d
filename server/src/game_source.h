#pragma once
#include <d3d11_1.h>
#include <wrl/client.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "game_share.h"

using Microsoft::WRL::ComPtr;

// Fonte "jogo": abre as texturas que o add-on do ReShade compartilha (imagem + depth buffer) e as converte
// para formatos que o CUDA le (BGRA 8 bits e float), com um compute shader no D3D11.
class GameSource {
public:
    ~GameSource();
    bool init(ID3D11Device* dev, ID3D11DeviceContext* ctx);
    // Ha um jogo com o add-on enviando frames? (abre/reabre as texturas quando precisa)
    bool available();
    // Converte o frame mais recente e entrega texturas CUDA. Chame release() depois de usar.
    bool acquire(cudaStream_t s, cudaTextureObject_t& color, cudaTextureObject_t& depth);
    void release(cudaStream_t s);
    // Texto explicando por que nao ha jogo conectado (para o console).
    const char* reason();
    int width() const { return w_; }
    int height() const { return h_; }

private:
    bool openTextures();
    void closeTextures();

    ID3D11Device* dev_ = nullptr;
    ID3D11DeviceContext* ctx_ = nullptr;
    ComPtr<ID3D11Device1> dev1_;
    ComPtr<ID3D11ComputeShader> cs_;
    ComPtr<ID3D11Buffer> cb_;
    HANDLE map_ = nullptr;
    const gameshare::Header* sh_ = nullptr;
    uint32_t generation_ = 0, lastFrame_ = 0, failedGeneration_ = 0;
    ULONGLONG lastFrameTick_ = 0;
    bool open_ = false;
    int w_ = 0, h_ = 0, dw_ = 0, dh_ = 0;
    bool hdr_ = false;
    ComPtr<ID3D11Texture2D> srcC_[gameshare::kSlots], srcD_[gameshare::kSlots];
    ComPtr<ID3D11ShaderResourceView> srvC_[gameshare::kSlots], srvD_[gameshare::kSlots];
    ComPtr<ID3D11Texture2D> outC_, outD_;
    ComPtr<ID3D11UnorderedAccessView> uavC_, uavD_;
    cudaGraphicsResource* resC_ = nullptr;
    cudaGraphicsResource* resD_ = nullptr;
    cudaTextureObject_t texC_ = 0, texD_ = 0;
};
