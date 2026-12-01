#pragma once
#include <cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <cstdint>
#include <vector>

// NVENC HEVC de baixa latencia lendo direto de um buffer CUDA (ARGB), sem copia.
class NvencEncoder {
public:
    ~NvencEncoder();
    bool init(CUcontext ctx, int w, int h, int fps, int mbps, bool tenBit,
              CUdeviceptr input, size_t pitch);
    bool encode(bool forceIdr, std::vector<uint8_t>& out, bool& isKey);

private:
    NV_ENCODE_API_FUNCTION_LIST fn_{NV_ENCODE_API_FUNCTION_LIST_VER};
    void* enc_ = nullptr;
    NV_ENC_REGISTERED_PTR reg_ = nullptr;
    NV_ENC_OUTPUT_PTR bs_ = nullptr;
    int w_ = 0, h_ = 0;
    size_t pitch_ = 0;
    uint64_t ts_ = 0;
};
