#include "encoder_nvenc.h"
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <cmath>

#define NV_CHECK(x)                                                         \
    do {                                                                    \
        NVENCSTATUS st__ = (x);                                             \
        if (st__ != NV_ENC_SUCCESS) {                                       \
            printf("NVENC erro %d em %s (linha %d)\n", st__, #x, __LINE__); \
            return false;                                                   \
        }                                                                   \
    } while (0)

bool NvencEncoder::init(CUcontext ctx, int w, int h, int fps, int mbps, bool tenBit, int presetNum,
                        const std::vector<CUdeviceptr>& inputs, size_t pitch, int eyes, bool focusMap) {
    focusOk_ = focusMap;
    w_ = w; h_ = h; pitch_ = pitch; fps_ = fps; mbps_ = mbps;
    HMODULE lib = LoadLibraryA("nvEncodeAPI64.dll");  // vem com o driver NVIDIA
    if (!lib) { printf("nvEncodeAPI64.dll nao encontrada (driver NVIDIA).\n"); return false; }
    using CreateFn = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
    auto create = (CreateFn)GetProcAddress(lib, "NvEncodeAPICreateInstance");
    if (!create) return false;
    NV_CHECK(create(&fn_));

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp{NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER};
    sp.device = ctx;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sp.apiVersion = NVENCAPI_VERSION;
    NV_CHECK(fn_.nvEncOpenEncodeSessionEx(&sp, &enc_));

    static const GUID presets[7] = {NV_ENC_PRESET_P1_GUID, NV_ENC_PRESET_P2_GUID, NV_ENC_PRESET_P3_GUID, NV_ENC_PRESET_P4_GUID,
                                    NV_ENC_PRESET_P5_GUID, NV_ENC_PRESET_P6_GUID, NV_ENC_PRESET_P7_GUID};
    presetNum = presetNum < 1 ? 1 : (presetNum > 7 ? 7 : presetNum);
    const GUID preset = presets[presetNum - 1];  // P1 = mais rapido ... P7 = melhor qualidade
    const NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;

    NV_ENC_PRESET_CONFIG pc{NV_ENC_PRESET_CONFIG_VER};
    pc.presetCfg.version = NV_ENC_CONFIG_VER;
    NV_CHECK(fn_.nvEncGetEncodePresetConfigEx(enc_, NV_ENC_CODEC_HEVC_GUID, preset, tuning, &pc));

    cfg_ = pc.presetCfg;
    NV_ENC_CONFIG& cfg = cfg_;
    cfg.profileGUID = tenBit ? NV_ENC_HEVC_PROFILE_MAIN10_GUID : NV_ENC_HEVC_PROFILE_MAIN_GUID;
    cfg.gopLength = NVENC_INFINITE_GOPLENGTH;
    cfg.frameIntervalP = 1;  // sem B-frames

    const uint32_t bitrate = (uint32_t)mbps * 1000000u;
    cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
    cfg.rcParams.averageBitRate = bitrate;
    cfg.rcParams.maxBitRate = bitrate;
    cfg.rcParams.vbvBufferSize = bitrate / fps * 2;   // ~2 frames: pouca latencia, sem picos enormes
    cfg.rcParams.vbvInitialDelay = cfg.rcParams.vbvBufferSize;
    cfg.rcParams.enableAQ = 1;                        // AQ espacial: menos blocos em areas lisas
    cfg.rcParams.aqStrength = 0;                      // automatico
    cfg.rcParams.multiPass = NV_ENC_MULTI_PASS_DISABLED;
    // Mapa "mais bits no centro" so quando pedido: com ele o NVENC deixava de dividir o frame entre os 2 chips
    // (o tempo de codificacao dobrava e 7680x2160 caia para ~47 fps).
    if (focusMap) cfg.rcParams.qpMapMode = NV_ENC_QP_MAP_DELTA;

    NV_ENC_CONFIG_HEVC& hc = cfg.encodeCodecConfig.hevcConfig;
    hc.idrPeriod = NVENC_INFINITE_GOPLENGTH;
    hc.repeatSPSPPS = 1;
    // Sem intra refresh: as perdas sao recuperadas por reenvio de pacotes e invalidacao de referencia,
    // e o intra refresh impede a codificacao dividida entre os 2 chips NVENC da 4090.
    hc.maxNumRefFramesInDPB = 6;         // guarda frames antigos validos para usar como referencia apos uma perda
    hc.chromaFormatIDC = 1;
    hc.level = NV_ENC_LEVEL_AUTOSELECT;
    hc.tier = NV_ENC_TIER_HEVC_HIGH;
    if (tenBit) {
        // Requer Video Codec SDK 12.2+: entrada 8 bits, codificacao 10 bits (menos banding).
        hc.inputBitDepth = NV_ENC_BIT_DEPTH_8;
        hc.outputBitDepth = NV_ENC_BIT_DEPTH_10;
    }

    ip_ = NV_ENC_INITIALIZE_PARAMS{NV_ENC_INITIALIZE_PARAMS_VER};
    NV_ENC_INITIALIZE_PARAMS& ip = ip_;
    ip.encodeGUID = NV_ENC_CODEC_HEVC_GUID;
    ip.presetGUID = preset;
    ip.tuningInfo = tuning;
    ip.encodeWidth = w;
    ip.encodeHeight = h;
    ip.darWidth = w;
    ip.darHeight = h;
    ip.maxEncodeWidth = w;
    ip.maxEncodeHeight = h;
    ip.frameRateNum = fps;
    ip.frameRateDen = 1;
    ip.enablePTD = 1;
    ip.encodeConfig = &cfg;
    ip.splitEncodeMode = NV_ENC_SPLIT_TWO_FORCED_MODE;  // usa os 2 NVENC da 4090 no mesmo frame
    NV_CHECK(fn_.nvEncInitializeEncoder(enc_, &ip));

    NV_ENC_CREATE_BITSTREAM_BUFFER bb{NV_ENC_CREATE_BITSTREAM_BUFFER_VER};
    NV_CHECK(fn_.nvEncCreateBitstreamBuffer(enc_, &bb));
    bs_ = bb.bitstreamBuffer;

    int engines = 0;
    {
        NV_ENC_CAPS_PARAM cp{NV_ENC_CAPS_PARAM_VER};
        cp.capsToQuery = NV_ENC_CAPS_NUM_ENCODER_ENGINES;
        fn_.nvEncGetEncodeCaps(enc_, NV_ENC_CODEC_HEVC_GUID, &cp, &engines);
    }

    for (CUdeviceptr input : inputs) {
        NV_ENC_REGISTER_RESOURCE rr{NV_ENC_REGISTER_RESOURCE_VER};
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.resourceToRegister = (void*)input;
        rr.width = w;
        rr.height = h;
        rr.pitch = (uint32_t)pitch;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_ARGB;  // bytes na memoria: B,G,R,A
        rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        NV_CHECK(fn_.nvEncRegisterResource(enc_, &rr));
        reg_.push_back(rr.registeredResource);
    }

    buildFocusMap(eyes);
    printf("NVENC HEVC %s %dx%d @ %d fps, %d Mbps CBR, preset P%d, %d chip(s) NVENC%s\n", tenBit ? "Main10" : "Main", w, h,
           fps, mbps, presetNum, engines, engines > 1 ? " (frame dividido entre eles)" : "");
    return true;
}

// Mapa de QP por bloco de 32x32: o centro de cada olho fica como esta e a qualidade cai aos poucos
// para as bordas (+QP = menos bits). Em CBR o total e o mesmo, entao o que sai da periferia vai para o centro.
void NvencEncoder::buildFocusMap(int eyes) {
    const int bw = (w_ + 31) / 32, bh = (h_ + 31) / 32;
    focusMap_.assign((size_t)bw * bh, 0);
    eyes = eyes < 1 ? 1 : eyes;
    const float eyeW = (float)w_ / eyes;
    for (int by = 0; by < bh; ++by)
        for (int bx = 0; bx < bw; ++bx) {
            const float px = (bx + 0.5f) * 32.f, py = (by + 0.5f) * 32.f;
            const float ex = fmodf(px, eyeW);
            const float dx = (ex - eyeW * 0.5f) / (eyeW * 0.5f);
            const float dy = (py - h_ * 0.5f) / (h_ * 0.5f);
            const float r = sqrtf(dx * dx + dy * dy);  // 0 no centro, 1 no meio da borda, ~1,41 nos cantos
            float t = (r - 0.55f) / 0.75f;
            t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
            focusMap_[(size_t)by * bw + bx] = (int8_t)lrintf(t * t * 7.f);  // ate +7 QP nos cantos
        }
}

// Muda o bitrate sem recriar o codificador (sem IDR).
bool NvencEncoder::setBitrate(int mbps) {
    if (mbps == mbps_) return true;
    const uint32_t bitrate = (uint32_t)mbps * 1000000u;
    cfg_.rcParams.averageBitRate = bitrate;
    cfg_.rcParams.maxBitRate = bitrate;
    cfg_.rcParams.vbvBufferSize = bitrate / fps_ * 2;
    cfg_.rcParams.vbvInitialDelay = cfg_.rcParams.vbvBufferSize;
    ip_.encodeConfig = &cfg_;
    NV_ENC_RECONFIGURE_PARAMS rp{NV_ENC_RECONFIGURE_PARAMS_VER};
    rp.reInitEncodeParams = ip_;
    rp.resetEncoder = 0;
    rp.forceIDR = 0;
    NVENCSTATUS st = fn_.nvEncReconfigureEncoder(enc_, &rp);
    if (st != NV_ENC_SUCCESS) { printf("NVENC: troca de bitrate falhou (%d)\n", st); return false; }
    mbps_ = mbps;
    return true;
}

bool NvencEncoder::invalidate(uint64_t frameId) {
    return fn_.nvEncInvalidateRefFrames(enc_, frameId) == NV_ENC_SUCCESS;
}

bool NvencEncoder::encode(int buf, uint64_t frameId, bool forceIdr, std::vector<uint8_t>& out, bool& isKey) {
    NV_ENC_MAP_INPUT_RESOURCE mr{NV_ENC_MAP_INPUT_RESOURCE_VER};
    mr.registeredResource = reg_[buf];
    NV_CHECK(fn_.nvEncMapInputResource(enc_, &mr));

    NV_ENC_PIC_PARAMS pp{NV_ENC_PIC_PARAMS_VER};
    pp.inputBuffer = mr.mappedResource;
    pp.bufferFmt = mr.mappedBufferFmt;
    pp.inputWidth = w_;
    pp.inputHeight = h_;
    pp.inputPitch = (uint32_t)pitch_;
    pp.outputBitstream = bs_;
    pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pp.inputTimeStamp = frameId;
    if (forceIdr) pp.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    if (focus_ && focusOk_ && !focusMap_.empty()) {
        pp.qpDeltaMap = focusMap_.data();
        pp.qpDeltaMapSize = (uint32_t)focusMap_.size();
    }
    NVENCSTATUS st = fn_.nvEncEncodePicture(enc_, &pp);
    if (st != NV_ENC_SUCCESS && pp.qpDeltaMap) {  // driver nao aceitou o mapa: segue sem ele
        printf("NVENC: mapa de foco nao suportado (%d); desligado.\n", st);
        focusOk_ = false;
        pp.qpDeltaMap = nullptr;
        pp.qpDeltaMapSize = 0;
        st = fn_.nvEncEncodePicture(enc_, &pp);
    }
    if (st != NV_ENC_SUCCESS) {
        fn_.nvEncUnmapInputResource(enc_, mr.mappedResource);
        printf("nvEncEncodePicture erro %d\n", st);
        return false;
    }

    NV_ENC_LOCK_BITSTREAM lb{NV_ENC_LOCK_BITSTREAM_VER};
    lb.outputBitstream = bs_;
    NV_CHECK(fn_.nvEncLockBitstream(enc_, &lb));
    out.assign((uint8_t*)lb.bitstreamBufferPtr, (uint8_t*)lb.bitstreamBufferPtr + lb.bitstreamSizeInBytes);
    isKey = (lb.pictureType == NV_ENC_PIC_TYPE_IDR);
    fn_.nvEncUnlockBitstream(enc_, bs_);
    fn_.nvEncUnmapInputResource(enc_, mr.mappedResource);
    return true;
}

NvencEncoder::~NvencEncoder() {
    if (!enc_) return;
    for (auto r : reg_) fn_.nvEncUnregisterResource(enc_, r);
    if (bs_) fn_.nvEncDestroyBitstreamBuffer(enc_, bs_);
    fn_.nvEncDestroyEncoder(enc_);
}
