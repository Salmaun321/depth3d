// Memoria compartilhada entre o add-on do ReShade (dentro do jogo) e o servidor Depth3D.
#pragma once
#include <cstdint>

#define DEPTH3D_SHARE_NAME "Local\\Depth3DGameShare"

namespace gameshare {
constexpr uint32_t kMagic = 0x47443344;  // 'D3DG'
constexpr uint32_t kVersion = 1;
constexpr int kSlots = 3;  // o jogo escreve num slot, o servidor le o anterior (sem disputa)

struct Header {
    uint32_t magic, version;
    uint32_t pid;         // processo do jogo (para duplicar os handles)
    uint32_t generation;  // muda quando as texturas sao recriadas (resolucao/formato)
    uint32_t frame;       // contador de frames do jogo
    uint32_t latest;      // slot do frame mais recente
    uint64_t color[kSlots];  // handles NT (no processo do jogo) das copias da imagem
    uint64_t depth[kSlots];  // ... e do depth buffer
    uint32_t width, height, colorFormat;            // formatos DXGI (sem tipo / typeless)
    uint32_t depthWidth, depthHeight, depthFormat;
    uint32_t api;         // 0x9000 D3D9, 0xa000 D3D10, 0xb000 D3D11, 0xc000 D3D12, ...
    // reserved[0] = estado do add-on, [1] contador de avisos,
    // [2..3] = handle NT do fence compartilhado (lo/hi), [4..6] = valor do fence de cada slot, [7] = 1 se ha fence
    uint32_t reserved[9];
};
}  // namespace gameshare
