#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "video_source.h"

// Desenha a legenda atual (texto com a fonte do Windows via GDI, ou bitmap PGS/DVD) numa imagem BGRA
// pre-multiplicada, posicionada no canvas do olho. A imagem vai para a GPU so quando a legenda muda;
// a mistura no frame (nos dois olhos, na profundidade da tela) e feita por launchOverlay.
class SubtitleOverlay {
public:
    ~SubtitleOverlay();
    // Atualiza a partir do evento atual (nullptr = sem legenda). Retorna true se ha algo para desenhar.
    bool update(const VideoSource::SubEvent* ev, float4 vrect, int eyeW, int eyeH, float sizePct, cudaStream_t s);
    void draw(uint8_t* dst, size_t pitch, int eyeW, int h, bool stereo, int shift, cudaStream_t s) const;
    void clear() { serial_ = 0; visible_ = false; }

private:
    bool renderText(const std::string& utf8, int fontPx, int maxW);
    uint32_t serial_ = 0;
    float sizeShown_ = 0;
    bool visible_ = false;
    std::vector<uint32_t> img_;
    int w_ = 0, h_ = 0, x_ = 0, y_ = 0;
    uchar4* dev_ = nullptr;
    size_t devCap_ = 0;
};
