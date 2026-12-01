#include "encoder_nvenc.h"
#include <windows.h>
#include <cstdio>
#include <cstring>

#define NV_CHECK(x)                                                         \
    do {                                                                    \
        NVENCSTATUS st__ = (x);                                             \
        if (st__ != NV_ENC_SUCCESS) {                                       \
            printf("NVENC erro %d em %s (linha %d)\n", st__, #x, __LINE__); \
            return false;                                                   \
        }                                                                   \
    } while (0)

bool NvencEncoder::init(CUcontext ctx, int w, int h, int fps, int mbps, bool tenBit,
                        CUdeviceptr input, size_t pitch) {
    w_ = w; h_ = h; pitch_ = pitch;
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

    const GUID preset = NV_ENC_PRESET_P5_GUID;  // P5: boa qualidade, ainda cabe em 16 ms a 7680x2160
    const NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;

    NV_ENC_PRESET_CONFIG pc{NV_ENC_PRESET_CONFIG_VER};
    pc.presetCfg.version = NV_ENC_CONFIG_VER;
    NV_CHECK(fn_.nvEncGetEncodePresetConfigEx(enc_, NV_ENC_CODEC_HEVC_GUID, preset, tuning, &pc));

    NV_ENC_CONFIG cfg = pc.presetCfg;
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

    NV_ENC_CONFIG_HEVC& hc = cfg.encodeCodecConfig.hevcConfig;
    hc.idrPeriod = NVENC_INFINITE_GOPLENGTH;
    hc.repeatSPSPPS = 1;
    hc.enableIntraRefresh = 1;           // espalha o "keyframe" em varios frames: sem picos no Wi-Fi
    hc.intraRefreshPeriod = fps * 2;
    hc.intraRefreshCnt = fps / 4;
    hc.chromaFormatIDC = 1;
    hc.level = NV_ENC_LEVEL_AUTOSELECT;
    hc.tier = NV_ENC_TIER_HEVC_HIGH;
    if (tenBit) {
        // Requer Video Codec SDK 12.2+: entrada 8 bits, codificacao 10 bits (menos banding).
        hc.inputBitDepth = NV_ENC_BIT_DEPTH_8;
        hc.outputBitDepth = NV_ENC_BIT_DEPTH_10;
    }

    NV_ENC_INITIALIZE_PARAMS ip{NV_ENC_INITIALIZE_PARAMS_VER};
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

    NV_ENC_REGISTER_RESOURCE rr{NV_ENC_REGISTER_RESOURCE_VER};
    rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.resourceToRegister = (void*)input;
    rr.width = w;
    rr.height = h;
    rr.pitch = (uint32_t)pitch;
    rr.bufferFormat = NV_ENC_BUFFER_FORMAT_ARGB;  // bytes na memoria: B,G,R,A
    rr.bufferUsage = NV_ENC_INPUT_IMAGE;
    NV_CHECK(fn_.nvEncRegisterResource(enc_, &rr));
    reg_ = rr.registeredResource;

    printf("NVENC HEVC %s %dx%d @ %d fps, %d Mbps CBR\n", tenBit ? "Main10" : "Main", w, h, fps, mbps);
    return true;
}

bool NvencEncoder::encode(bool forceIdr, std::vector<uint8_t>& out, bool& isKey) {
    NV_ENC_MAP_INPUT_RESOURCE mr{NV_ENC_MAP_INPUT_RESOURCE_VER};
    mr.registeredResource = reg_;
    NV_CHECK(fn_.nvEncMapInputResource(enc_, &mr));

    NV_ENC_PIC_PARAMS pp{NV_ENC_PIC_PARAMS_VER};
    pp.inputBuffer = mr.mappedResource;
    pp.bufferFmt = mr.mappedBufferFmt;
    pp.inputWidth = w_;
    pp.inputHeight = h_;
    pp.inputPitch = (uint32_t)pitch_;
    pp.outputBitstream = bs_;
    pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pp.inputTimeStamp = ts_++;
    if (forceIdr) pp.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    NVENCSTATUS st = fn_.nvEncEncodePicture(enc_, &pp);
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
    if (reg_) fn_.nvEncUnregisterResource(enc_, reg_);
    if (bs_) fn_.nvEncDestroyBitstreamBuffer(enc_, bs_);
    fn_.nvEncDestroyEncoder(enc_);
}
