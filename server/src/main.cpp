// Depth3D Server: captura a tela, converte 2D->3D com IA e envia Full SBS 7680x2160 ao Pico 4.
#include <winsock2.h>
#include <windows.h>
#include <timeapi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "capture.h"
#include "depth_trt.h"
#include "encoder_nvenc.h"
#include "kernels.h"
#include "net_udp.h"
#include "protocol.h"

struct Config {
    int monitor = 0;
    int streamW = proto::kDefaultW;  // largura total do SBS (2 olhos)
    int streamH = proto::kDefaultH;
    int fps = 60;
    int mbps = 180;
    bool tenBit = true;
    std::string engine = "depth.engine";
    int linkMbps = 450;    // ritmo de envio dos pacotes (abaixo da capacidade real do Wi-Fi)
    float maxDisp = 60.f;  // paralaxe maxima em pixels (por olho de 3840 px)
    float conv = 0.35f;    // profundidade que fica "no plano da tela" (0 = longe, 1 = perto)
    float alpha = 0.35f;   // suavizacao temporal (menor = mais estavel, maior = mais responsivo)
    bool swapEyes = false;
};

static Config parseArgs(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--monitor") c.monitor = atoi(next());
        else if (a == "--fps") c.fps = atoi(next());
        else if (a == "--mbps") c.mbps = atoi(next());
        else if (a == "--8bit") c.tenBit = false;
        else if (a == "--engine") c.engine = next();
        else if (a == "--disp") c.maxDisp = (float)atof(next());
        else if (a == "--conv") c.conv = (float)atof(next());
        else if (a == "--smooth") c.alpha = (float)atof(next());
        else if (a == "--swap") c.swapEyes = true;
        else if (a == "--link") c.linkMbps = atoi(next());
        else if (a == "--res") {
            int w = 0, h = 0;
            if (sscanf(next(), "%dx%d", &w, &h) == 2) { c.streamW = w; c.streamH = h; }
        }
    }
    return c;
}

static bool keyPressed(int vk) {
    static bool prev[256] = {};
    bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
    bool ctrlAlt = (GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_MENU) & 0x8000);
    bool hit = down && !prev[vk] && ctrlAlt;
    prev[vk] = down;
    return hit;
}

static bool handleKeys(Config& c) {
    bool changed = true;
    if (keyPressed(VK_UP)) c.maxDisp += 5.f;
    else if (keyPressed(VK_DOWN)) c.maxDisp = std::max(0.f, c.maxDisp - 5.f);
    else if (keyPressed(VK_RIGHT)) c.conv = std::min(1.f, c.conv + 0.02f);
    else if (keyPressed(VK_LEFT)) c.conv = std::max(0.f, c.conv - 0.02f);
    else if (keyPressed('S')) c.swapEyes = !c.swapEyes;
    else if (keyPressed('Q')) return false;
    else changed = false;
    if (changed) printf("3D: forca=%.0f px  convergencia=%.2f  olhos=%s\n", c.maxDisp, c.conv,
                        c.swapEyes ? "invertidos" : "normais");
    return true;
}

static cudaTextureObject_t makeTexture(cudaArray_t arr) {
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    cudaTextureObject_t t = 0;
    cudaCreateTextureObject(&t, &rd, &td, nullptr);
    return t;
}

#define CU_CHECK(x)                                                                      \
    do {                                                                                 \
        cudaError_t e__ = (x);                                                           \
        if (e__ != cudaSuccess) {                                                        \
            printf("CUDA erro %s em %s (linha %d)\n", cudaGetErrorString(e__), #x, __LINE__); \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int main(int argc, char** argv) {
    Config c = parseArgs(argc, argv);
    printf("=== Depth3D Server ===\n"
           "Atalhos: Ctrl+Alt+Cima/Baixo = forca 3D | Ctrl+Alt+Esq/Dir = convergencia |\n"
           "         Ctrl+Alt+S = inverter olhos     | Ctrl+Alt+Q = sair\n\n");

    timeBeginPeriod(1);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    c.streamW &= ~3;  // cada olho com largura par
    c.streamH &= ~1;
    if (c.streamW < 640 || c.streamH < 360 || c.streamW > proto::kMaxW || c.streamH > proto::kMaxH) {
        printf("Resolucao invalida %dx%d (min 640x360, max %dx%d).\n", c.streamW, c.streamH, proto::kMaxW, proto::kMaxH);
        return 1;
    }
    printf("Stream SBS: %dx%d (%dx%d por olho)\n", c.streamW, c.streamH, c.streamW / 2, c.streamH);

    DesktopCapture cap;
    if (!cap.init(c.monitor)) return 1;

    int cudaDev = 0;
    CU_CHECK(cudaD3D11GetDevice(&cudaDev, cap.adapter()));
    CU_CHECK(cudaSetDevice(cudaDev));
    CU_CHECK(cudaFree(0));
    CUcontext cuCtx = nullptr;
    cuCtxGetCurrent(&cuCtx);

    cudaStream_t stream;
    CU_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaGraphicsResource* capRes = nullptr;
    CU_CHECK(cudaGraphicsD3D11RegisterResource(&capRes, cap.texture(), cudaGraphicsRegisterFlagsSurfaceLoadStore));

    DepthTRT depth;
    if (!depth.load(c.engine)) return 1;

    const int W = c.streamW / 2, H = c.streamH, OW = c.streamW;
    const int lw = depth.outW(), lh = depth.outH(), ln = lw * lh;

    float* hist = nullptr;
    float* depthHi = nullptr;
    unsigned long long* zbuf = nullptr;
    uint8_t* sbs = nullptr;
    size_t pitch = 0;
    unsigned int* mmDev = nullptr;
    unsigned int* mmHost = nullptr;
    CU_CHECK(cudaMalloc(&hist, ln * sizeof(float)));
    CU_CHECK(cudaMalloc(&depthHi, (size_t)W * H * sizeof(float)));
    CU_CHECK(cudaMalloc(&zbuf, (size_t)OW * H * sizeof(unsigned long long)));
    CU_CHECK(cudaMallocPitch(&sbs, &pitch, (size_t)OW * 4, H));
    CU_CHECK(cudaMalloc(&mmDev, 2 * sizeof(unsigned int)));
    CU_CHECK(cudaMallocHost(&mmHost, 2 * sizeof(unsigned int)));
    unsigned int* cursorDev = nullptr;
    CU_CHECK(cudaMalloc(&cursorDev, 256 * 256 * sizeof(unsigned int)));

    NvencEncoder enc;
    if (!enc.init(cuCtx, OW, H, c.fps, c.mbps, c.tenBit, (CUdeviceptr)sbs, pitch)) return 1;

    UdpServer net;
    net.setStreamSize(OW, H);
    if (!net.start(proto::kPort, (double)c.linkMbps)) return 1;

    using clk = std::chrono::steady_clock;
    const auto period = std::chrono::nanoseconds(1000000000LL / c.fps);
    auto next = clk::now();
    auto statT = clk::now();
    int statFrames = 0;
    double statBytes = 0, statProcMs = 0, statDepthMs = 0, stat3dMs = 0, statEncMs = 0;

    bool reset = true;
    float emaMin = 0.f, emaMax = 1.f;
    uint32_t frameId = 0;

    while (true) {
        bool newFrame = false;
        if (!cap.acquire(0, newFrame)) break;
        if (!handleKeys(c)) break;
        if (!net.hasClient()) { Sleep(50); reset = true; next = clk::now(); continue; }

        auto t0 = clk::now();

        CU_CHECK(cudaGraphicsMapResources(1, &capRes, stream));
        cudaArray_t arr;
        CU_CHECK(cudaGraphicsSubResourceGetMappedArray(&arr, capRes, 0, 0));
        if (cap.takeCursorShapeDirty())
            cudaMemcpyAsync(cursorDev, cap.cursorPixels().data(), cap.cursorPixels().size() * 4,
                            cudaMemcpyHostToDevice, stream);
        if (cap.cursorVisible()) {
            cudaResourceDesc srd{};
            srd.resType = cudaResourceTypeArray;
            srd.res.array.array = arr;
            cudaSurfaceObject_t surf = 0;
            cudaCreateSurfaceObject(&surf, &srd);
            launchCursor(surf, cursorDev, cap.cursorW(), cap.cursorH(), cap.cursorX(), cap.cursorY(),
                         cap.width(), cap.height(), stream);
            cudaDestroySurfaceObject(surf);
        }
        cudaTextureObject_t tex = makeTexture(arr);

        // 1) Profundidade
        launchPreprocess(tex, depth.input(), depth.inW(), depth.inH(), stream);
        depth.infer(stream);
        launchMinMax(depth.output(), ln, mmDev, stream);
        cudaMemcpyAsync(mmHost, mmDev, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        auto tDepth = clk::now();
        float mn, mx;
        memcpy(&mn, &mmHost[0], 4);
        memcpy(&mx, &mmHost[1], 4);
        if (reset) { emaMin = mn; emaMax = mx; }
        else { emaMin += 0.1f * (mn - emaMin); emaMax += 0.1f * (mx - emaMax); }

        // 2) Estabilizacao temporal + upsample guiado ate 3840x2160
        launchTemporal(depth.output(), hist, ln, emaMin, emaMax, c.alpha, 0.15f, reset, stream);
        launchUpsample(hist, lw, lh, tex, depthHi, W, H, stream);

        // 3) DIBR -> SBS 7680x2160
        cudaMemsetAsync(zbuf, 0, (size_t)OW * H * sizeof(unsigned long long), stream);
        launchWarp(tex, depthHi, W, H, zbuf, c.maxDisp, c.conv, c.swapEyes, stream);
        launchFill(zbuf, W, H, sbs, pitch, (int)c.maxDisp + 4, stream);
        CU_CHECK(cudaStreamSynchronize(stream));

        cudaDestroyTextureObject(tex);
        cudaGraphicsUnmapResources(1, &capRes, stream);
        auto t3d = clk::now();

        // 4) Codificar e enviar
        const bool forceIdr = net.takeIdrRequest() || reset;
        reset = false;
        std::vector<uint8_t> au;
        bool key = false;
        if (!enc.encode(forceIdr, au, key)) break;
        auto tEnc = clk::now();
        statBytes += (double)au.size();
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        statDepthMs += ms(t0, tDepth);
        stat3dMs += ms(tDepth, t3d);
        statEncMs += ms(t3d, tEnc);
        net.submit(std::move(au), frameId++, key);

        statProcMs += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        ++statFrames;
        if (clk::now() - statT >= std::chrono::seconds(1)) {
            printf("%d fps | total %.1f ms (IA %.1f, 3D %.1f, NVENC %.1f) | %.0f Mbps\n", statFrames,
                   statProcMs / statFrames, statDepthMs / statFrames, stat3dMs / statFrames,
                   statEncMs / statFrames, statBytes * 8 / 1e6);
            statFrames = 0; statBytes = 0; statProcMs = 0; statDepthMs = 0; stat3dMs = 0; statEncMs = 0;
            statT = clk::now();
        }

        next += period;
        auto now = clk::now();
        if (next > now) std::this_thread::sleep_until(next);
        else next = now;
    }

    net.stop();
    cudaGraphicsUnregisterResource(capRes);
    timeEndPeriod(1);
    WSACleanup();
    return 0;
}
