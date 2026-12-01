// Depth3D Server: captura a tela (ou toca um arquivo de video), converte 2D->3D com IA
// e envia ao Pico 4 em Full SBS (ou 2D), com audio.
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
#include <memory>
#include <string>
#include <thread>

#include "audio_loopback.h"
#include "capture.h"
#include "depth_trt.h"
#include "encoder_nvenc.h"
#include "kernels.h"
#include "net_udp.h"
#include "protocol.h"
#include "video_source.h"

using clk = std::chrono::steady_clock;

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
    bool mode2d = false;   // 2D: um olho so, mesma imagem nos dois olhos
    bool audio = true;
    std::string play;      // arquivo de video (modo player)
    std::string layout = "auto";
    int audioDelayMs = 0;  // + atrasa o audio, - adianta
    bool loop = false;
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
        else if (a == "--2d") c.mode2d = true;
        else if (a == "--no-audio") c.audio = false;
        else if (a == "--play") c.play = next();
        else if (a == "--layout") c.layout = next();
        else if (a == "--audio-delay") c.audioDelayMs = atoi(next());
        else if (a == "--loop") c.loop = true;
        else if (a == "--res") {
            int w = 0, h = 0;
            if (sscanf(next(), "%dx%d", &w, &h) == 2) { c.streamW = w; c.streamH = h; }
        } else if (a.size() > 2 && a[0] != '-') {
            c.play = a;  // arquivo arrastado para o .exe/.bat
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

struct Commands { bool quit = false, toggle2d = false, playPause = false; int seek = 0; };

static Commands handleKeys(Config& c, UdpServer& net) {
    Commands cmd;
    bool changed = true;
    if (keyPressed(VK_UP)) c.maxDisp += 5.f;
    else if (keyPressed(VK_DOWN)) c.maxDisp = std::max(0.f, c.maxDisp - 5.f);
    else if (keyPressed(VK_RIGHT)) c.conv = std::min(1.f, c.conv + 0.02f);
    else if (keyPressed(VK_LEFT)) c.conv = std::max(0.f, c.conv - 0.02f);
    else if (keyPressed('S')) c.swapEyes = !c.swapEyes;
    else changed = false;
    if (changed) printf("3D: forca=%.0f px  convergencia=%.2f  olhos=%s\n", c.maxDisp, c.conv,
                        c.swapEyes ? "invertidos" : "normais");
    if (keyPressed('Q')) cmd.quit = true;
    if (keyPressed('D')) cmd.toggle2d = true;
    if (keyPressed('P')) cmd.playPause = true;
    if (keyPressed(VK_NEXT)) cmd.seek += 10;   // Page Down
    if (keyPressed(VK_PRIOR)) cmd.seek -= 10;  // Page Up
    if (net.cmdToggle2d.exchange(0)) cmd.toggle2d = true;
    if (net.cmdPlayPause.exchange(0)) cmd.playPause = true;
    cmd.seek += net.cmdSeek.exchange(0);
    return cmd;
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

#define CU_CHECK(x)                                                                           \
    do {                                                                                      \
        cudaError_t e__ = (x);                                                                \
        if (e__ != cudaSuccess) {                                                             \
            printf("CUDA erro %s em %s (linha %d)\n", cudaGetErrorString(e__), #x, __LINE__); \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

// Conversao 2D -> 3D (IA de profundidade + DIBR) e montagem do frame de saida.
struct Pipeline {
    int W = 0, H = 0, OW = 0;
    DepthTRT depth;
    float* hist = nullptr;
    float* depthHi = nullptr;
    unsigned long long* zbuf = nullptr;
    uint8_t* out = nullptr;
    size_t pitch = 0;
    unsigned int* mmDev = nullptr;
    unsigned int* mmHost = nullptr;
    bool reset = true;
    float emaMin = 0.f, emaMax = 1.f;
    double msDepth = 0;

    bool init(const Config& c) {
        W = c.streamW / 2; H = c.streamH; OW = c.streamW;
        if (!depth.load(c.engine)) return false;
        const int ln = depth.outW() * depth.outH();
        return cudaMalloc(&hist, ln * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&depthHi, (size_t)W * H * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&zbuf, (size_t)OW * H * sizeof(unsigned long long)) == cudaSuccess &&
               cudaMallocPitch(&out, &pitch, (size_t)OW * 4, H) == cudaSuccess &&
               cudaMalloc(&mmDev, 2 * sizeof(unsigned int)) == cudaSuccess &&
               cudaMallocHost(&mmHost, 2 * sizeof(unsigned int)) == cudaSuccess;
    }

    // Converte uma imagem 2D em SBS 3D (OW x H) em out.
    void convert3D(cudaTextureObject_t tex, const Config& c, cudaStream_t st) {
        auto t0 = clk::now();
        const int lw = depth.outW(), lh = depth.outH(), ln = lw * lh;
        launchPreprocess(tex, depth.input(), depth.inW(), depth.inH(), st);
        depth.infer(st);
        launchMinMax(depth.output(), ln, mmDev, st);
        cudaMemcpyAsync(mmHost, mmDev, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        msDepth += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        float mn, mx;
        memcpy(&mn, &mmHost[0], 4);
        memcpy(&mx, &mmHost[1], 4);
        if (reset) { emaMin = mn; emaMax = mx; }
        else { emaMin += 0.1f * (mn - emaMin); emaMax += 0.1f * (mx - emaMax); }
        launchTemporal(depth.output(), hist, ln, emaMin, emaMax, c.alpha, 0.15f, reset, st);
        reset = false;
        launchUpsample(hist, lw, lh, tex, depthHi, W, H, st);
        cudaMemsetAsync(zbuf, 0, (size_t)OW * H * sizeof(unsigned long long), st);
        launchWarp(tex, depthHi, W, H, zbuf, c.maxDisp, c.conv, c.swapEyes, st);
        launchFill(zbuf, W, H, out, pitch, (int)c.maxDisp + 4, st);
    }
};

// Codificador recriado quando muda resolucao (2D <-> 3D) ou fps (player).
struct EncoderHolder {
    std::unique_ptr<NvencEncoder> enc;
    int w = 0, h = 0, fps = 0;
    bool ensure(CUcontext ctx, const Config& c, Pipeline& p, UdpServer& net, int ew, int eh, int efps, bool mono) {
        if (enc && ew == w && eh == h && efps == fps) return true;
        enc.reset();
        enc = std::make_unique<NvencEncoder>();
        if (!enc->init(ctx, ew, eh, efps, c.mbps, c.tenBit, (CUdeviceptr)p.out, p.pitch)) return false;
        w = ew; h = eh; fps = efps;
        net.setStreamSize(ew, eh);
        net.setMono(mono);
        printf("Modo %s: stream %dx%d @ %d fps\n", mono ? "2D" : "3D", ew, eh, efps);
        return true;
    }
};

struct Stats {
    clk::time_point t = clk::now();
    int frames = 0;
    double bytes = 0, procMs = 0, encMs = 0;
    void add(double proc, double enc, size_t b) { ++frames; procMs += proc; encMs += enc; bytes += (double)b; }
    void print(Pipeline& p, const char* extra) {
        if (clk::now() - t < std::chrono::seconds(1)) return;
        if (frames) {
            printf("%d fps | total %.1f ms (IA %.1f, NVENC %.1f) | %.0f Mbps%s\n", frames, procMs / frames,
                   p.msDepth / frames, encMs / frames, bytes * 8 / 1e6, extra);
        }
        frames = 0; bytes = 0; procMs = 0; encMs = 0; p.msDepth = 0;
        t = clk::now();
    }
};

static void fmtTime(double s, char* buf) {
    int t = (int)s;
    sprintf(buf, "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60);
}

int main(int argc, char** argv) {
    Config c = parseArgs(argc, argv);
    const bool player = !c.play.empty();
    printf("=== Depth3D Server ===\n"
           "Atalhos: Ctrl+Alt+Cima/Baixo = forca 3D | Ctrl+Alt+Esq/Dir = convergencia | Ctrl+Alt+S = inverter olhos\n"
           "         Ctrl+Alt+D = alternar 2D/3D     | Ctrl+Alt+Q = sair\n");
    if (player) printf("Player:  Ctrl+Alt+P = play/pause | Ctrl+Alt+PgUp/PgDn = -10 s / +10 s\n");
    printf("\n");

    timeBeginPeriod(1);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    c.streamW &= ~3;
    c.streamH &= ~1;
    if (c.streamW < 640 || c.streamH < 360 || c.streamW > proto::kMaxW || c.streamH > proto::kMaxH) {
        printf("Resolucao invalida %dx%d (min 640x360, max %dx%d).\n", c.streamW, c.streamH, proto::kMaxW, proto::kMaxH);
        return 1;
    }
    printf("Stream: %dx%d em 3D (%dx%d por olho) / %dx%d em 2D\n", c.streamW, c.streamH, c.streamW / 2,
           c.streamH, c.streamW / 2, c.streamH);

    // CUDA (no mesmo adaptador do monitor, no modo desktop)
    DesktopCapture cap;
    int cudaDev = 0;
    if (!player) {
        if (!cap.init(c.monitor)) return 1;
        CU_CHECK(cudaD3D11GetDevice(&cudaDev, cap.adapter()));
    }
    CU_CHECK(cudaSetDevice(cudaDev));
    CU_CHECK(cudaFree(0));
    CUcontext cuCtx = nullptr;
    cuCtxGetCurrent(&cuCtx);
    cudaStream_t stream;
    CU_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    Pipeline pipe;
    if (!pipe.init(c)) return 1;
    const int W = pipe.W, H = pipe.H, OW = pipe.OW;

    UdpServer net;
    if (!net.start(proto::kPort, (double)c.linkMbps)) return 1;
    EncoderHolder enc;
    Stats stats;
    uint32_t frameId = 0;
    bool forceIdr = true;

    auto encodeAndSend = [&](bool mono, int fps, double procMs) -> bool {
        if (!enc.ensure(cuCtx, c, pipe, net, mono ? W : OW, H, fps, mono)) return false;
        auto t0 = clk::now();
        const bool idr = net.takeIdrRequest() || forceIdr;
        forceIdr = false;
        std::vector<uint8_t> au;
        bool key = false;
        if (!enc.enc->encode(idr, au, key)) return false;
        double encMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        stats.add(procMs + encMs, encMs, au.size());
        net.submit(std::move(au), frameId++, key);
        return true;
    };
    auto toggle2d = [&] {
        c.mode2d = !c.mode2d;
        pipe.reset = true;
        forceIdr = true;
        printf("Alternando para %s\n", c.mode2d ? "2D" : "3D");
    };

    // =====================================================================  MODO DESKTOP
    if (!player) {
        cudaGraphicsResource* capRes = nullptr;
        CU_CHECK(cudaGraphicsD3D11RegisterResource(&capRes, cap.texture(), cudaGraphicsRegisterFlagsSurfaceLoadStore));
        unsigned int* cursorDev = nullptr;
        CU_CHECK(cudaMalloc(&cursorDev, 256 * 256 * sizeof(unsigned int)));

        AudioLoopback loopback;
        if (c.audio) loopback.start(&net);

        const auto period = std::chrono::nanoseconds(1000000000LL / c.fps);
        auto next = clk::now();
        while (true) {
            bool newFrame = false;
            if (!cap.acquire(0, newFrame)) break;
            Commands cmd = handleKeys(c, net);
            if (cmd.quit) break;
            if (cmd.toggle2d) toggle2d();
            if (!net.hasClient()) { Sleep(50); pipe.reset = true; forceIdr = true; next = clk::now(); continue; }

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
            if (c.mode2d) launchCopyToOut(tex, pipe.out, pipe.pitch, W, H, 0, stream);
            else pipe.convert3D(tex, c, stream);
            CU_CHECK(cudaStreamSynchronize(stream));
            cudaDestroyTextureObject(tex);
            cudaGraphicsUnmapResources(1, &capRes, stream);
            double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

            if (!encodeAndSend(c.mode2d, c.fps, procMs)) break;
            stats.print(pipe, "");

            next += period;
            auto now = clk::now();
            if (next > now) std::this_thread::sleep_until(next);
            else next = now;
        }
        loopback.stop();
        net.stop();
        cudaGraphicsUnregisterResource(capRes);
        timeEndPeriod(1);
        WSACleanup();
        return 0;
    }

    // =====================================================================  MODO PLAYER
    VideoSource vid;
    if (!vid.open(c.play, cuCtx, W, H, c.layout)) return 1;
    const int vfps = std::max(1, std::min(120, (int)lround(vid.fps())));
    const double delay = c.audioDelayMs / 1000.0;
    char durBuf[32];
    fmtTime(vid.duration(), durBuf);

    // Relogio de reproducao: posicao = basePts + (agora - baseWall), parado quando pausado.
    double basePts = 0;
    clk::time_point baseWall = clk::now();
    bool paused = false, started = false;
    double pausedPos = 0;
    auto position = [&] {
        if (paused) return pausedPos;
        return basePts + std::chrono::duration<double>(clk::now() - baseWall).count();
    };
    auto pumpAudio = [&] {
        VideoSource::AudioChunk ch;
        while (vid.popAudio(position() - delay, ch))
            if (c.audio) net.sendAudio(ch.samples.data(), VideoSource::kChunkFrames, 2, VideoSource::kAudioRate);
    };

    printf("Aguardando o Pico para comecar a reproducao...\n");
    bool quit = false;
    while (!quit) {
        Commands cmd = handleKeys(c, net);
        if (cmd.quit) break;
        if (cmd.toggle2d) toggle2d();
        if (!net.hasClient()) { Sleep(50); forceIdr = true; if (started && !paused) { pausedPos = position(); paused = true; } continue; }
        if (cmd.playPause && started) {
            if (paused) { basePts = pausedPos; baseWall = clk::now(); paused = false; printf("Play\n"); }
            else { pausedPos = position(); paused = true; printf("Pausado\n"); }
        }
        if (cmd.seek && started) {
            double target = position() + cmd.seek;
            vid.seek(target);
            char b[32];
            fmtTime(std::max(0.0, target), b);
            printf("Pulando para %s\n", b);
            started = false;  // o relogio reinicia no proximo frame decodificado
            pipe.reset = true;
            forceIdr = true;
        }
        if (paused) {
            // reenvia o ultimo frame de vez em quando para o Pico nao ficar sem imagem
            Sleep(20);
            continue;
        }

        double pts = 0;
        VideoSource::Result r = vid.next(pts, stream);
        if (r == VideoSource::End) {
            if (c.loop) { vid.seek(0); started = false; continue; }
            printf("Fim do video. Ctrl+Alt+PgUp volta 10 s, Ctrl+Alt+Q sai.\n");
            pausedPos = position();
            paused = true;
            continue;
        }
        if (r == VideoSource::Error) { printf("Erro ao decodificar o video.\n"); break; }

        if (!started) { basePts = pts; baseWall = clk::now(); started = true; }
        // espera a hora do frame (enviando o audio no tempo certo enquanto isso)
        while (position() < pts) {
            pumpAudio();
            if (net.cmdPlayPause.load() || net.cmdSeek.load()) break;
            Sleep(1);
        }
        pumpAudio();
        // frame muito atrasado: descarta (a decodificacao continua)
        if (position() - pts > 2.0 / vfps) continue;

        auto t0 = clk::now();
        if (vid.stereo()) {
            // 3D nativo do arquivo: nada de IA
            launchCopyToOut(vid.texLeft(), pipe.out, pipe.pitch, W, H, 0, stream);
            if (!c.mode2d) launchCopyToOut(vid.texRight(), pipe.out, pipe.pitch, W, H, W, stream);
        } else if (c.mode2d) {
            launchCopyToOut(vid.texLeft(), pipe.out, pipe.pitch, W, H, 0, stream);
        } else {
            pipe.convert3D(vid.texLeft(), c, stream);
        }
        CU_CHECK(cudaStreamSynchronize(stream));
        double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (!encodeAndSend(c.mode2d, vfps, procMs)) break;

        char extra[64], posBuf[32];
        fmtTime(pts, posBuf);
        snprintf(extra, sizeof(extra), " | %s / %s", posBuf, durBuf);
        stats.print(pipe, extra);
    }

    net.stop();
    timeEndPeriod(1);
    WSACleanup();
    return 0;
}
