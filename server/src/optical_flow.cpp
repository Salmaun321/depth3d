#include "optical_flow.h"
#include "kernels.h"
#include <windows.h>
#include <nvOpticalFlowCuda.h>
#include <cstdio>

#define FN ((NV_OF_CUDA_API_FUNCTION_LIST*)fn_)

bool OpticalFlow::init(CUcontext ctx, int w, int h, cudaStream_t s) {
    HMODULE lib = LoadLibraryA("nvofapi64.dll");  // vem com o driver NVIDIA
    if (!lib) { printf("Optical flow: nvofapi64.dll nao encontrada.\n"); return false; }
    using CreateFn = NV_OF_STATUS(NVOFAPI*)(uint32_t, NV_OF_CUDA_API_FUNCTION_LIST*);
    auto create = (CreateFn)GetProcAddress(lib, "NvOFAPICreateInstanceCuda");
    if (!create) return false;
    fn_ = new NV_OF_CUDA_API_FUNCTION_LIST{};
    if (create(NV_OF_API_VERSION, FN) != NV_OF_SUCCESS) { printf("Optical flow: versao da API incompativel com o driver.\n"); return false; }
    NvOFHandle hof = nullptr;
    if (FN->nvCreateOpticalFlowCuda(ctx, &hof) != NV_OF_SUCCESS) return false;
    hOf_ = hof;

    NV_OF_INIT_PARAMS ip{};
    ip.width = w;
    ip.height = h;
    ip.outGridSize = NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
    ip.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
    ip.mode = NV_OF_MODE_OPTICALFLOW;
    ip.perfLevel = NV_OF_PERF_LEVEL_MEDIUM;
    ip.enableExternalHints = NV_OF_FALSE;
    ip.enableOutputCost = NV_OF_FALSE;
    ip.disparityRange = NV_OF_STEREO_DISPARITY_RANGE_UNDEFINED;
    ip.enableRoi = NV_OF_FALSE;
    if (FN->nvOFInit(hof, &ip) != NV_OF_SUCCESS) { printf("Optical flow: falha ao iniciar.\n"); return false; }

    w_ = w; h_ = h;
    fw_ = (w + 3) / 4;
    fh_ = (h + 3) / 4;
    for (int i = 0; i < 2; ++i) {
        NV_OF_BUFFER_DESCRIPTOR d{};
        d.width = w; d.height = h;
        d.bufferUsage = NV_OF_BUFFER_USAGE_INPUT;
        d.bufferFormat = NV_OF_BUFFER_FORMAT_GRAYSCALE8;
        NvOFGPUBufferHandle b = nullptr;
        if (FN->nvOFCreateGPUBufferCuda(hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &b) != NV_OF_SUCCESS) return false;
        in_[i] = b;
        inPtr_[i] = (uint8_t*)FN->nvOFGPUBufferGetCUdeviceptr(b);
        NV_OF_CUDA_BUFFER_STRIDE_INFO si{};
        FN->nvOFGPUBufferGetStrideInfo(b, &si);
        inPitch_[i] = si.strideInfo[0].strideXInBytes;
    }
    for (int i = 0; i < kRing; ++i) {
        NV_OF_BUFFER_DESCRIPTOR d{};
        d.width = fw_; d.height = fh_;
        d.bufferUsage = NV_OF_BUFFER_USAGE_OUTPUT;
        d.bufferFormat = NV_OF_BUFFER_FORMAT_SHORT2;
        NvOFGPUBufferHandle b = nullptr;
        if (FN->nvOFCreateGPUBufferCuda(hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &b) != NV_OF_SUCCESS) return false;
        out_[i] = b;
        outPtr_[i] = (short2*)FN->nvOFGPUBufferGetCUdeviceptr(b);
        NV_OF_CUDA_BUFFER_STRIDE_INFO si{};
        FN->nvOFGPUBufferGetStrideInfo(b, &si);
        outPitch_[i] = si.strideInfo[0].strideXInBytes;
    }
    FN->nvOFSetIOCudaStreams(hof, (CUstream)s, (CUstream)s);
    ok_ = true;
    printf("Optical flow: ativo (NVOF em hardware, %dx%d, grade 4x4)\n", w, h);
    return true;
}

int OpticalFlow::run(cudaTextureObject_t tex, cudaStream_t s) {
    if (!ok_) return -1;
    launchLuma(tex, inPtr_[cur_], inPitch_[cur_], w_, h_, s);
    return execute();
}

int OpticalFlow::runBGRA(const uint8_t* src, size_t pitch, int div, cudaStream_t s) {
    if (!ok_) return -1;
    launchLumaBGRA(src, pitch, div, inPtr_[cur_], inPitch_[cur_], w_, h_, s);
    return execute();
}

int OpticalFlow::execute() {
    int result = -1;
    if (havePrev_) {
        NV_OF_EXECUTE_INPUT_PARAMS in{};
        in.inputFrame = (NvOFGPUBufferHandle)in_[cur_];
        in.referenceFrame = (NvOFGPUBufferHandle)in_[cur_ ^ 1];
        in.disableTemporalHints = NV_OF_FALSE;
        NV_OF_EXECUTE_OUTPUT_PARAMS out{};
        slot_ = (slot_ + 1) % kRing;
        out.outputBuffer = (NvOFGPUBufferHandle)out_[slot_];
        if (FN->nvOFExecute((NvOFHandle)hOf_, &in, &out) == NV_OF_SUCCESS) result = slot_;
    }
    havePrev_ = true;
    cur_ ^= 1;
    return result;
}

OpticalFlow::~OpticalFlow() {
    if (!fn_) return;
    for (auto b : in_) if (b) FN->nvOFDestroyGPUBufferCuda((NvOFGPUBufferHandle)b);
    for (auto b : out_) if (b) FN->nvOFDestroyGPUBufferCuda((NvOFGPUBufferHandle)b);
    if (hOf_) FN->nvOFDestroy((NvOFHandle)hOf_);
    delete FN;
}
