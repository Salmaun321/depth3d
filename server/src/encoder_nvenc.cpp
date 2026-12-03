#include "encoder_nvenc.h"
#include "net_udp.h"
#include <windows.h>
#include <chrono>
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

static double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

bool AsyncEncoder::start(CUcontext ctx, int maxW, int maxH, int mbps, bool tenBit, int preset, bool intraRefresh,
                         UdpServer* net) {
    preset_ = preset < 1 ? 1 : (preset > 7 ? 7 : preset);
    intraRefresh_ = intraRefresh;
    ctx_ = ctx;
    net_ = net;
    mbps_ = mbps;
    tenBit_ = tenBit;
    for (int i = 0; i < kSlots; ++i) {
        size_t p = 0;
        if (cudaMallocPitch(&buf_[i], &p, (size_t)maxW * 4, maxH) != cudaSuccess) return false;
        cudaMemset2D(buf_[i], p, 0, (size_t)maxW * 4, maxH);
        pitch_ = p;
        if (cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming) != cudaSuccess) return false;
        free_.push_back(i);
    }

    HMODULE lib = LoadLibraryA("nvEncodeAPI64.dll");  // vem com o driver NVIDIA
    if (!lib) { printf("nvEncodeAPI64.dll nao encontrada (driver NVIDIA).\n"); return false; }
    using CreateFn = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
    auto create = (CreateFn)GetProcAddress(lib, "NvEncodeAPICreateInstance");
    if (!create) return false;
    NV_CHECK(create(&fn_));
    fnOk_ = true;

    run_ = true;
    encTh_ = std::thread(&AsyncEncoder::encodeLoop, this);
    outTh_ = std::thread(&AsyncEncoder::outputLoop, this);
    return true;
}

void AsyncEncoder::stop() {
    if (!run_.exchange(false)) return;
    cv_.notify_all();
    outCv_.notify_all();
    drainCv_.notify_all();
    if (encTh_.joinable()) encTh_.join();
    if (outTh_.joinable()) outTh_.join();
    cuCtxPushCurrent(ctx_);
    closeSession();
    for (int i = 0; i < kSlots; ++i) {
        cudaFree(buf_[i]);
        if (ready_[i]) cudaEventDestroy(ready_[i]);
    }
    CUcontext dummy;
    cuCtxPopCurrent(&dummy);
}

int AsyncEncoder::acquire(int timeoutMs) {
    std::unique_lock<std::mutex> lk(mx_);
    if (!cv_.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return !free_.empty() || !run_; }))
        return -1;
    if (free_.empty()) return -1;
    int s = free_.front();
    free_.pop_front();
    return s;
}

void AsyncEncoder::release(int slot) { freeSlot(slot); }

void AsyncEncoder::freeSlot(int slot) {
    {
        std::lock_guard<std::mutex> lk(mx_);
        free_.push_back(slot);
    }
    cv_.notify_all();
}

void AsyncEncoder::submit(int slot, cudaStream_t st, int w, int h, int fps, bool mono, bool forceIdr, uint16_t capMs) {
    cudaEventRecord(ready_[slot], st);
    {
        std::lock_guard<std::mutex> lk(mx_);
        jobs_.push_back(Job{slot, w, h, fps, mono, forceIdr, nowMs(), capMs});
    }
    cv_.notify_all();
}

void AsyncEncoder::takeStats(int& frames, double& encMs, double& bytes) {
    std::lock_guard<std::mutex> lk(stMx_);
    frames = stFrames_;
    encMs = stMs_;
    bytes = stBytes_;
    stFrames_ = 0;
    stMs_ = stBytes_ = 0;
}

bool AsyncEncoder::openSession(int w, int h, int fps) {
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp{NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER};
    sp.device = ctx_;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sp.apiVersion = NVENCAPI_VERSION;
    NV_CHECK(fn_.nvEncOpenEncodeSessionEx(&sp, &enc_));

    // modo assincrono (eventos de conclusao): so no Windows e se o driver suportar
    NV_ENC_CAPS_PARAM cp{NV_ENC_CAPS_PARAM_VER};
    cp.capsToQuery = NV_ENC_CAPS_ASYNC_ENCODE_SUPPORT;
    int asyncCap = 0;
    fn_.nvEncGetEncodeCaps(enc_, NV_ENC_CODEC_HEVC_GUID, &cp, &asyncCap);
    async_ = asyncCap != 0;

    static const GUID kPresets[7] = {NV_ENC_PRESET_P1_GUID, NV_ENC_PRESET_P2_GUID, NV_ENC_PRESET_P3_GUID,
                                     NV_ENC_PRESET_P4_GUID, NV_ENC_PRESET_P5_GUID, NV_ENC_PRESET_P6_GUID,
                                     NV_ENC_PRESET_P7_GUID};
    const GUID preset = kPresets[preset_ - 1];  // P1 = mais rapido ... P7 = melhor qualidade
    const NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;

    NV_ENC_PRESET_CONFIG pc{NV_ENC_PRESET_CONFIG_VER};
    pc.presetCfg.version = NV_ENC_CONFIG_VER;
    NV_CHECK(fn_.nvEncGetEncodePresetConfigEx(enc_, NV_ENC_CODEC_HEVC_GUID, preset, tuning, &pc));

    NV_ENC_CONFIG cfg = pc.presetCfg;
    cfg.profileGUID = tenBit_ ? NV_ENC_HEVC_PROFILE_MAIN10_GUID : NV_ENC_HEVC_PROFILE_MAIN_GUID;
    cfg.gopLength = NVENC_INFINITE_GOPLENGTH;
    cfg.frameIntervalP = 1;  // sem B-frames

    const uint32_t bitrate = (uint32_t)mbps_ * 1000000u;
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
    // Intra refresh impede a divisao do frame entre os 2 NVENC (fica ~2x mais lento): desligado por padrao.
    if (intraRefresh_) {
        hc.enableIntraRefresh = 1;
        hc.intraRefreshPeriod = fps * 2;
        hc.intraRefreshCnt = fps / 4;
    }
    hc.chromaFormatIDC = 1;
    hc.level = NV_ENC_LEVEL_AUTOSELECT;
    hc.tier = NV_ENC_TIER_HEVC_HIGH;
    if (tenBit_) {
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
    ip.enableEncodeAsync = async_ ? 1 : 0;
    ip.encodeConfig = &cfg;
    ip.splitEncodeMode = NV_ENC_SPLIT_TWO_FORCED_MODE;  // usa os 2 NVENC da 4090 no mesmo frame
    NV_CHECK(fn_.nvEncInitializeEncoder(enc_, &ip));

    for (int i = 0; i < kSlots; ++i) {
        NV_ENC_CREATE_BITSTREAM_BUFFER bb{NV_ENC_CREATE_BITSTREAM_BUFFER_VER};
        NV_CHECK(fn_.nvEncCreateBitstreamBuffer(enc_, &bb));
        bs_[i] = bb.bitstreamBuffer;

        NV_ENC_REGISTER_RESOURCE rr{NV_ENC_REGISTER_RESOURCE_VER};
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.resourceToRegister = (void*)buf_[i];
        rr.width = w;
        rr.height = h;
        rr.pitch = (uint32_t)pitch_;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_ARGB;  // bytes na memoria: B,G,R,A
        rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        NV_CHECK(fn_.nvEncRegisterResource(enc_, &rr));
        reg_[i] = rr.registeredResource;

        if (async_) {
            evt_[i] = CreateEventA(nullptr, FALSE, FALSE, nullptr);
            NV_ENC_EVENT_PARAMS ep{NV_ENC_EVENT_PARAMS_VER};
            ep.completionEvent = evt_[i];
            NV_CHECK(fn_.nvEncRegisterAsyncEvent(enc_, &ep));
        }
    }
    w_ = w; h_ = h; fps_ = fps;
    printf("NVENC HEVC %s %dx%d @ %d fps, %d Mbps CBR, P%d%s, %d buffers, modo %s\n", tenBit_ ? "Main10" : "Main", w,
           h, fps, mbps_, preset_, intraRefresh_ ? ", intra refresh" : "", kSlots,
           async_ ? "assincrono" : "sincrono (thread propria)");
    return true;
}

void AsyncEncoder::closeSession() {
    if (!enc_) return;
    for (int i = 0; i < kSlots; ++i) {
        if (evt_[i]) {
            NV_ENC_EVENT_PARAMS ep{NV_ENC_EVENT_PARAMS_VER};
            ep.completionEvent = evt_[i];
            fn_.nvEncUnregisterAsyncEvent(enc_, &ep);
            CloseHandle((HANDLE)evt_[i]);
            evt_[i] = nullptr;
        }
        if (reg_[i]) fn_.nvEncUnregisterResource(enc_, reg_[i]);
        if (bs_[i]) fn_.nvEncDestroyBitstreamBuffer(enc_, bs_[i]);
        reg_[i] = nullptr;
        bs_[i] = nullptr;
    }
    fn_.nvEncDestroyEncoder(enc_);
    enc_ = nullptr;
    w_ = h_ = fps_ = 0;
}

void AsyncEncoder::encodeLoop() {
    cuCtxSetCurrent(ctx_);
    while (run_) {
        Job j;
        {
            std::unique_lock<std::mutex> lk(mx_);
            cv_.wait(lk, [&] { return !jobs_.empty() || !run_; });
            if (!run_) break;
            j = jobs_.front();
            jobs_.pop_front();
        }
        if (!enc_ || j.w != w_ || j.h != h_ || j.fps != fps_) {
            // troca de resolucao/fps: espera os frames em voo saírem e recria a sessao
            {
                std::unique_lock<std::mutex> lk(mx_);
                drainCv_.wait(lk, [&] { return inflight_.empty() || !run_; });
            }
            if (!run_) break;
            closeSession();
            if (!openSession(j.w, j.h, j.fps)) {
                closeSession();
                freeSlot(j.slot);
                Sleep(200);
                continue;
            }
            j.idr = true;
        }
        cudaEventSynchronize(ready_[j.slot]);  // GPU terminou de desenhar este buffer

        NV_ENC_MAP_INPUT_RESOURCE mr{NV_ENC_MAP_INPUT_RESOURCE_VER};
        mr.registeredResource = reg_[j.slot];
        if (fn_.nvEncMapInputResource(enc_, &mr) != NV_ENC_SUCCESS) { freeSlot(j.slot); continue; }

        NV_ENC_PIC_PARAMS pp{NV_ENC_PIC_PARAMS_VER};
        pp.inputBuffer = mr.mappedResource;
        pp.bufferFmt = mr.mappedBufferFmt;
        pp.inputWidth = j.w;
        pp.inputHeight = j.h;
        pp.inputPitch = (uint32_t)pitch_;
        pp.outputBitstream = bs_[j.slot];
        pp.completionEvent = async_ ? evt_[j.slot] : nullptr;
        pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pp.inputTimeStamp = ts_++;
        if (j.idr || net_->takeIdrRequest()) {
            pp.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
            j.idr = true;
        }
        NVENCSTATUS st = fn_.nvEncEncodePicture(enc_, &pp);
        if (st != NV_ENC_SUCCESS && st != NV_ENC_ERR_NEED_MORE_INPUT) {
            printf("nvEncEncodePicture erro %d\n", st);
            fn_.nvEncUnmapInputResource(enc_, mr.mappedResource);
            freeSlot(j.slot);
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(mx_);
            inflight_.push_back(InFlight{j, mr.mappedResource});
        }
        outCv_.notify_all();
    }
}

void AsyncEncoder::outputLoop() {
    cuCtxSetCurrent(ctx_);
    while (run_) {
        InFlight f;
        {
            std::unique_lock<std::mutex> lk(mx_);
            outCv_.wait(lk, [&] { return !inflight_.empty() || !run_; });
            if (!run_) break;
            f = inflight_.front();  // continua na fila ate terminar (a recriacao espera)
        }
        if (async_) WaitForSingleObject((HANDLE)evt_[f.job.slot], 2000);

        NV_ENC_LOCK_BITSTREAM lb{NV_ENC_LOCK_BITSTREAM_VER};
        lb.outputBitstream = bs_[f.job.slot];
        std::vector<uint8_t> au;
        bool key = false;
        if (fn_.nvEncLockBitstream(enc_, &lb) == NV_ENC_SUCCESS) {
            au.assign((uint8_t*)lb.bitstreamBufferPtr, (uint8_t*)lb.bitstreamBufferPtr + lb.bitstreamSizeInBytes);
            key = lb.pictureType == NV_ENC_PIC_TYPE_IDR;
            fn_.nvEncUnlockBitstream(enc_, bs_[f.job.slot]);
        }
        fn_.nvEncUnmapInputResource(enc_, f.mapped);
        {
            std::lock_guard<std::mutex> lk(mx_);
            inflight_.pop_front();
            free_.push_back(f.job.slot);
        }
        cv_.notify_all();
        drainCv_.notify_all();

        if (!au.empty()) {
            const double ms = nowMs() - f.job.tSubmit;
            {
                std::lock_guard<std::mutex> lk(stMx_);
                ++stFrames_;
                stMs_ += ms;
                stBytes_ += (double)au.size();
            }
            net_->submit(std::move(au), frameId_++, key, f.job.w, f.job.h, f.job.mono, f.job.capMs);
        }
    }
}
