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
#include <vector>
#include <shellapi.h>
#include <shlobj.h>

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
    std::vector<std::string> media;  // pastas de midia navegaveis pelo Pico
};

static Config parseArgs(int argc, std::vector<std::string>& argvS) {
    std::vector<char*> argvP;
    for (auto& a : argvS) argvP.push_back(a.data());
    char** argv = argvP.data();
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
        else if (a == "--media") c.media.push_back(next());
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

static std::string toUtf8(const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

static std::string baseName(const std::string& p) {
    size_t k = p.find_last_of("/\\");
    return k == std::string::npos ? p : p.substr(k + 1);
}

enum class Next { Quit, Desktop, Open };

int main() {
    SetConsoleOutputCP(CP_UTF8);
    int wargc = 0;
    wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    std::vector<std::string> args;
    for (int i = 0; i < wargc; ++i) args.push_back(toUtf8(wargv[i]));
    LocalFree(wargv);
    Config c = parseArgs((int)args.size(), args);

    // Pastas de midia: Videos do usuario + as passadas com --media
    {
        PWSTR vids = nullptr;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Videos, 0, nullptr, &vids))) c.media.insert(c.media.begin(), toUtf8(vids));
        CoTaskMemFree(vids);
    }

    printf("=== Depth3D Server ===\n"
           "Atalhos: Ctrl+Alt+Cima/Baixo = forca 3D | Ctrl+Alt+Esq/Dir = convergencia | Ctrl+Alt+S = inverter olhos\n"
           "         Ctrl+Alt+D = alternar 2D/3D     | Ctrl+Alt+Q = sair\n"
           "Player:  Ctrl+Alt+P = play/pause | Ctrl+Alt+PgUp/PgDn = -10 s / +10 s\n"
           "Pastas de midia visiveis no Pico:\n");
    for (auto& m : c.media) printf("  - %s\n", m.c_str());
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

    Pipeline pipe;
    if (!pipe.init(c)) return 1;
    const int W = pipe.W, H = pipe.H, OW = pipe.OW;

    UdpServer net;
    net.setMediaRoots(c.media);
    if (!net.start(proto::kPort, (double)c.linkMbps)) return 1;
    EncoderHolder enc;
    Stats stats;
    uint32_t frameId = 0;
    bool forceIdr = true;

    // Extensao ambiente (64x36 RGB), enviada ~30x por segundo
    uint8_t* ambDev = nullptr;
    uint8_t* ambHost = nullptr;
    CU_CHECK(cudaMalloc(&ambDev, proto::kAmbW * proto::kAmbH * 3));
    CU_CHECK(cudaMallocHost(&ambHost, proto::kAmbW * proto::kAmbH * 3));
    auto lastAmb = clk::now();
    auto sendAmbient = [&](cudaTextureObject_t tex, const float r[4]) {
        if (clk::now() - lastAmb < std::chrono::milliseconds(33)) return;
        lastAmb = clk::now();
        launchAmbient(tex, r[0], r[1], r[2], r[3], ambDev, proto::kAmbW, proto::kAmbH, stream);
        cudaMemcpyAsync(ambHost, ambDev, proto::kAmbW * proto::kAmbH * 3, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        uint16_t rr[4];
        for (int i = 0; i < 4; ++i) rr[i] = (uint16_t)lrintf(std::min(std::max(r[i], 0.f), 1.f) * 65535.f);
        net.sendAmbient(ambHost, rr);
    };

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

    cudaGraphicsResource* capRes = nullptr;
    CU_CHECK(cudaGraphicsD3D11RegisterResource(&capRes, cap.texture(), cudaGraphicsRegisterFlagsSurfaceLoadStore));
    unsigned int* cursorDev = nullptr;
    CU_CHECK(cudaMalloc(&cursorDev, 256 * 256 * sizeof(unsigned int)));
    std::string openPath = c.play;
    // Video para continuar depois de ir para a area de trabalho
    struct Resume { std::string file; double pos = 0; int sub = -2; } resume;
    double startPos = 0;
    int startSub = -2;

    // ================================================================= MODO DESKTOP
    auto runDesktop = [&]() -> Next {
        printf("Modo area de trabalho.\n");
        AudioLoopback loopback;
        if (c.audio) loopback.start(&net);
        const auto period = std::chrono::nanoseconds(1000000000LL / c.fps);
        auto next = clk::now();
        auto lastStatus = clk::now();
        net.cmdDesktop = 0;
        net.cmdResume = 0;
        while (true) {
            bool newFrame = false;
            if (!cap.acquire(0, newFrame)) return Next::Quit;
            if (net.cmdResume.exchange(0) && !resume.file.empty()) {
                openPath = resume.file;
                startPos = resume.pos;
                startSub = resume.sub;
                return Next::Open;
            }
            Commands cmd = handleKeys(c, net);
            if (cmd.quit) return Next::Quit;
            if (cmd.toggle2d) toggle2d();
            openPath = net.takeOpenRequest();
            if (!openPath.empty()) return Next::Open;
            if (!net.hasClient()) { Sleep(50); pipe.reset = true; forceIdr = true; next = clk::now(); continue; }
            if (clk::now() - lastStatus > std::chrono::seconds(1)) { net.sendStatus(0, 0, 0, ""); lastStatus = clk::now(); }

            auto t0 = clk::now();
            if (cudaGraphicsMapResources(1, &capRes, stream) != cudaSuccess) return Next::Quit;
            cudaArray_t arr;
            cudaGraphicsSubResourceGetMappedArray(&arr, capRes, 0, 0);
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
            static const float full[4] = {0, 0, 1, 1};
            sendAmbient(tex, full);
            cudaStreamSynchronize(stream);
            cudaDestroyTextureObject(tex);
            cudaGraphicsUnmapResources(1, &capRes, stream);
            double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

            if (!encodeAndSend(c.mode2d, c.fps, procMs)) return Next::Quit;
            stats.print(pipe, "");

            next += period;
            auto now = clk::now();
            if (next > now) std::this_thread::sleep_until(next);
            else next = now;
        }
    };

    // ================================================================= MODO PLAYER
    auto clearSubtitle = [&] {
        proto::SubHeader none{proto::SUB_NONE, 0, 0};
        net.sendChunks(proto::PKT_SUB, 0, std::string((const char*)&none, sizeof(none)));
    };
    auto runPlayer = [&](const std::string& file) -> Next {
        VideoSource vid;
        const double seekTo = startPos;
        const int subWanted = startSub;
        startPos = 0;
        startSub = -2;
        if (!vid.open(file, cuCtx, W, H, c.layout)) return Next::Desktop;
        const std::string name = baseName(file);
        net.setResumeLabel("");
        if (subWanted != -2) vid.setSubTrack(subWanted);
        printf("Tocando: %s\n", name.c_str());
        const int vfps = std::max(1, std::min(120, (int)lround(vid.fps())));
        const double delay = c.audioDelayMs / 1000.0;
        const uint32_t durMs = (uint32_t)(vid.duration() * 1000);
        char durBuf[32];
        fmtTime(vid.duration(), durBuf);
        pipe.reset = true;
        forceIdr = true;
        net.cmdPlayPause = 0;
        net.cmdSeek = 0;
        net.cmdDesktop = 0;

        double basePts = 0, pausedPos = 0, lastPts = 0;
        if (seekTo > 1.0) {
            vid.seek(seekTo);
            lastPts = seekTo;
            char b[32];
            fmtTime(seekTo, b);
            printf("Continuando de %s\n", b);
        }
        clk::time_point baseWall = clk::now();
        bool paused = false, started = false;
        auto position = [&] {
            if (paused || !started) return started ? pausedPos : lastPts;
            return basePts + std::chrono::duration<double>(clk::now() - baseWall).count();
        };
        auto lastStatus = clk::now() - std::chrono::seconds(1);
        auto status = [&](bool force) {
            if (!force && clk::now() - lastStatus < std::chrono::milliseconds(250)) return;
            lastStatus = clk::now();
            net.sendStatus((uint32_t)(std::max(0.0, position()) * 1000), durMs,
                           proto::ST_PLAYER | (paused ? proto::ST_PAUSED : 0), name);
        };
        // Legenda atual -> Pico (reenvia a cada 1 s, pois UDP pode perder pacotes)
        uint32_t lastSubId = 0xffffffff;
        auto lastSubSend = clk::now();
        auto sendSubtitle = [&](bool force) {
            uint32_t id;
            std::string blob;
            vid.subtitleAt(position(), id, blob);
            const bool changed = id != lastSubId;
            if (!changed && !force && clk::now() - lastSubSend < std::chrono::seconds(1)) return;
            lastSubId = id;
            lastSubSend = clk::now();
            if (blob.empty()) {
                proto::SubHeader none{proto::SUB_NONE, 0, 0};
                blob.assign((const char*)&none, sizeof(none));
            }
            net.sendChunks(proto::PKT_SUB, id, blob);
        };
        auto pumpAudio = [&] {
            VideoSource::AudioChunk ch;
            while (vid.popAudio(position() - delay, ch))
                if (c.audio) net.sendAudio(ch.samples.data(), VideoSource::kChunkFrames, 2, VideoSource::kAudioRate);
        };

        while (true) {
            Commands cmd = handleKeys(c, net);
            if (cmd.quit) return Next::Quit;
            if (cmd.toggle2d) toggle2d();
            if (net.cmdDesktop.exchange(0)) {
                resume.file = file;
                resume.pos = std::max(0.0, position() - 2.0);  // volta 2 s para retomar o contexto
                resume.sub = vid.subTrack();
                char b[32];
                fmtTime(resume.pos, b);
                net.setResumeLabel(std::string("Continuar: ") + name + "  (" + b + ")");
                printf("Area de trabalho. O Pico pode continuar o video de %s.\n", b);
                return Next::Desktop;
            }
            openPath = net.takeOpenRequest();
            if (!openPath.empty()) return Next::Open;
            if (!net.hasClient()) {
                static auto lastMsg = clk::now() - std::chrono::seconds(10);
                if (clk::now() - lastMsg > std::chrono::seconds(5)) {
                    printf("Aguardando o Pico... abra o app Depth3D no headset (mesma rede Wi-Fi).\n");
                    lastMsg = clk::now();
                }
                Sleep(50);
                forceIdr = true;
                if (started && !paused) { pausedPos = position(); paused = true; }
                continue;
            }
            if (cmd.playPause && started) {
                if (paused) { basePts = pausedPos; baseWall = clk::now(); paused = false; printf("Play\n"); }
                else { pausedPos = position(); paused = true; printf("Pausado\n"); }
                status(true);
            }
            if (cmd.seek && started) {
                double target = std::max(0.0, position() + cmd.seek);
                if (vid.duration() > 0) target = std::min(target, std::max(0.0, vid.duration() - 1));
                vid.seek(target);
                char b[32];
                fmtTime(target, b);
                printf("Pulando para %s\n", b);
                lastPts = target;
                started = false;
                pipe.reset = true;
                forceIdr = true;
                status(true);
            }
            // Legendas: lista / troca de faixa pedidas pelo Pico
            int64_t subReq = net.cmdSubList.exchange(-1);
            if (subReq >= 0) {
                std::string txt = "C|" + std::to_string(vid.subTrack()) + "\nT|-1|Desligada\n";
                for (size_t i = 0; i < vid.subTracks().size(); ++i)
                    txt += "T|" + std::to_string(i) + "|" + vid.subTracks()[i].label + "\n";
                net.sendChunks(proto::PKT_SUBTRACKS, (uint32_t)subReq, txt);
            }
            int subSet = net.cmdSubSet.exchange(-2);
            if (subSet != -2) {
                vid.setSubTrack(subSet);
                printf("Legenda: %s\n", subSet >= 0 && subSet < (int)vid.subTracks().size() ? vid.subTracks()[subSet].label.c_str() : "desligada");
                if (started) {  // relê a partir daqui para pegar as falas da nova faixa embutida
                    double here = position();
                    vid.seek(here);
                    lastPts = here;
                    started = false;
                    forceIdr = true;
                }
                lastSubId = 0xffffffff;
            }
            sendSubtitle(false);
            if (paused) { status(false); Sleep(20); continue; }

            double pts = 0;
            VideoSource::Result r = vid.next(pts, stream);
            if (r == VideoSource::End) {
                if (c.loop) { vid.seek(0); started = false; continue; }
                printf("Fim do video.\n");
                pausedPos = position();
                paused = true;
                status(true);
                continue;
            }
            if (r == VideoSource::Error) { printf("Erro ao decodificar o video.\n"); return Next::Desktop; }

            if (!started) { basePts = pts; baseWall = clk::now(); started = true; paused = false; }
            lastPts = pts;
            while (position() < pts) {
                pumpAudio();
                status(false);
                sendSubtitle(false);
                if (net.cmdPlayPause.load() || net.cmdSeek.load() || net.cmdDesktop.load()) break;
                Sleep(1);
            }
            pumpAudio();
            status(false);
            if (position() - pts > 2.0 / vfps) continue;  // atrasado: descarta

            auto t0 = clk::now();
            if (vid.stereo()) {
                launchCopyToOut(vid.texLeft(), pipe.out, pipe.pitch, W, H, 0, stream);
                if (!c.mode2d) launchCopyToOut(vid.texRight(), pipe.out, pipe.pitch, W, H, W, stream);
            } else if (c.mode2d) {
                launchCopyToOut(vid.texLeft(), pipe.out, pipe.pitch, W, H, 0, stream);
            } else {
                pipe.convert3D(vid.texLeft(), c, stream);
            }
            sendAmbient(vid.texLeft(), vid.contentRect());
            cudaStreamSynchronize(stream);
            double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (!encodeAndSend(c.mode2d, vfps, procMs)) return Next::Quit;

            char extra[64], posBuf[32];
            fmtTime(pts, posBuf);
            snprintf(extra, sizeof(extra), " | %s / %s", posBuf, durBuf);
            stats.print(pipe, extra);
        }
    };

    Next nx = openPath.empty() ? Next::Desktop : Next::Open;
    while (nx != Next::Quit) {
        if (nx == Next::Open) {
            std::string f = openPath;
            nx = runPlayer(f);
            clearSubtitle();
        } else {
            nx = runDesktop();
        }
    }

    net.stop();
    cudaGraphicsUnregisterResource(capRes);
    timeEndPeriod(1);
    WSACleanup();
    return 0;
}
