#pragma once
#include <cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <cstdint>
#include <vector>

// NVENC HEVC de baixa latencia lendo direto de buffers CUDA (ARGB), sem copia.
// Varios buffers de entrada registrados permitem preparar o proximo frame enquanto este e codificado.
class NvencEncoder {
public:
    ~NvencEncoder();
    bool init(CUcontext ctx, int w, int h, int fps, int mbps, bool tenBit, int preset,
              const std::vector<CUdeviceptr>& inputs, size_t pitch, int eyes, bool focusMap);
    bool focusEnabled() const { return focusOk_; }
    bool setBitrate(int mbps);
    int bitrate() const { return mbps_; }
    void setFocus(bool on) { focus_ = on; }  // mais bits no centro de cada olho
    // frameId vira o timestamp do frame (usado na invalidacao de referencia).
    bool encode(int buf, uint64_t frameId, bool forceIdr, std::vector<uint8_t>& out, bool& isKey);
    // Marca um frame perdido no Pico: os proximos frames nao o usam mais como referencia.
    bool invalidate(uint64_t frameId);

private:
    NV_ENCODE_API_FUNCTION_LIST fn_{NV_ENCODE_API_FUNCTION_LIST_VER};
    void* enc_ = nullptr;
    std::vector<NV_ENC_REGISTERED_PTR> reg_;
    NV_ENC_OUTPUT_PTR bs_ = nullptr;
    int w_ = 0, h_ = 0, fps_ = 60, mbps_ = 0;
    size_t pitch_ = 0;
    NV_ENC_CONFIG cfg_{};
    NV_ENC_INITIALIZE_PARAMS ip_{};
    std::vector<int8_t> focusMap_;
    bool focus_ = true, focusOk_ = true;
    void buildFocusMap(int eyes);
};
