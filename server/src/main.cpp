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
#include <cmath>
#include <shellapi.h>
#include <shlobj.h>

#include "audio_loopback.h"
#include "capture.h"
#include "depth_trt.h"
#include "splat.h"
#include "encoder_nvenc.h"
#include "kernels.h"
#include "net_udp.h"
#include "protocol.h"
#include "video_source.h"
#include "optical_flow.h"
#include "game_source.h"
#include <condition_variable>
#include <functional>
#include <deque>
#include <mutex>
#include <atomic>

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
    int preset = 4;        // NVENC P1 (rapido) .. P7 (qualidade)
    int aiEvery = 1;       // intervalo minimo (em frames) entre execucoes da IA de profundidade
    bool flow = true;      // optical flow para levar a profundidade entre frames
    int input = 0;         // 0 = 2D (IA), 1 = Half SBS, 2 = ja em cima/embaixo, 3 = jogo (depth do ReShade), 4 = Full SBS
    int proj = 0;          // projecao: 0 = automatica (player detecta no arquivo), 1 = plana, 2 = VR180, 3 = VR360
    int depthReversed = -1;  // jogo: -1 automatico, 0 normal, 1 invertido
    bool depthFlip = false;  // jogo: depth de cabeca para baixo
    float depthCurve = 0.5f; // jogo: < 1 realca o cenario distante (o mais perto costuma ser a arma/maos)
    bool autoRate = true;    // bitrate automatico (ate --mbps) conforme o que o Pico aguenta
    bool passthrough = true; // player: manda o video original quando o Pico consegue decodificar
    double startPos = 0;     // player: comecar neste ponto (segundos); usado ao reiniciar com outra resolucao
    int startSub = -2;       // player: faixa de legenda ao comecar (-2 = padrao)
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
        else if (a == "--preset") c.preset = atoi(next());
        else if (a == "--ai-every") c.aiEvery = std::max(1, atoi(next()));
        else if (a == "--no-flow") c.flow = false;
        else if (a == "--no-auto-rate" || a == "--fixed-rate") c.autoRate = false;
        else if (a == "--no-passthrough") c.passthrough = false;
        else if (a == "--input") {
            std::string m = next();
            c.input = (m == "sbs" || m == "hsbs") ? 1 : (m == "fsbs" || m == "fullsbs") ? 4 : (m == "ou" || m == "tb" || m == "hou") ? 2
                    : (m == "game" || m == "jogo") ? 3 : 0;
        }
        else if (a == "--proj") {
            std::string m = next();
            c.proj = (m == "flat" || m == "plana") ? 1 : (m == "180" || m == "vr180") ? 2 : (m == "360" || m == "vr360") ? 3 : 0;
        }
        else if (a == "--depth-reversed") { std::string m = next(); c.depthReversed = m == "1" ? 1 : m == "0" ? 0 : -1; }
        else if (a == "--depth-flip") c.depthFlip = true;
        else if (a == "--depth-curve") c.depthCurve = std::min(2.f, std::max(0.1f, (float)atof(next())));
        else if (a == "--splat") c.play = next();
        else if (a == "--start") c.startPos = std::max(0.0, atof(next()));
        else if (a == "--sub") c.startSub = atoi(next());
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

struct Commands { bool quit = false, toggle2d = false, playPause = false, cfgChanged = false, passChanged = false;
                  bool projChanged = false, layoutChanged = false, restart = false; int seek = 0; };

// Formato do arquivo no player, como o Pico escolhe (indice de StreamCfg::layout).
static const char* kLayoutOpts[6] = {"auto", "2d", "sbs", "hsbs", "ou", "hou"};
static int layoutIndex(const std::string& l) {
    for (int i = 1; i < 6; ++i) if (l == kLayoutOpts[i]) return i;
    return 0;
}

static Commands handleKeys(Config& c, UdpServer& net) {
    Commands cmd;
    bool changed = true;
    if (keyPressed(VK_UP)) c.maxDisp += 5.f;
    else if (keyPressed(VK_DOWN)) c.maxDisp = std::max(0.f, c.maxDisp - 5.f);
    else if (keyPressed(VK_RIGHT)) c.conv = std::min(1.f, c.conv + 0.02f);
    else if (keyPressed(VK_LEFT)) c.conv = std::max(0.f, c.conv - 0.02f);
    else if (keyPressed('S')) c.swapEyes = !c.swapEyes;
    else changed = false;
    // Ajustes feitos no menu do Pico
    proto::StreamCfg sc;
    if (net.takeCfg(sc)) {
        auto fin = [](float v, float lo, float hi, float def) { return std::isfinite(v) ? std::min(hi, std::max(lo, v)) : def; };
        const bool passOld = c.passthrough;
        const int mbpsOld = c.mbps;
        const bool autoOld = c.autoRate;
        c.maxDisp = fin(sc.disp, 0.f, 200.f, c.maxDisp);
        c.conv = fin(sc.conv, 0.f, 1.f, c.conv);
        c.depthCurve = fin(sc.curve, 0.1f, 2.f, c.depthCurve);
        c.swapEyes = sc.swap != 0;
        c.autoRate = sc.autoRate != 0;
        c.passthrough = sc.passthrough != 0;
        if (sc.mbps >= 20 && sc.mbps <= 500) c.mbps = sc.mbps;
        if (sc.proj <= 3 && sc.proj != c.proj) {
            c.proj = sc.proj;
            cmd.projChanged = true;
            static const char* pn[4] = {"automatica", "plana", "VR180", "VR360"};
            printf("Projecao: %s\n", pn[c.proj]);
        }
        if (sc.layout <= 5 && (int)sc.layout != layoutIndex(c.layout)) {
            c.layout = kLayoutOpts[sc.layout];
            cmd.layoutChanged = true;
            printf("Formato do video no player: %s\n", c.layout.c_str());
        }
        cmd.cfgChanged = true;
        cmd.passChanged = passOld != c.passthrough;
        changed = true;
        if (c.mbps != mbpsOld || c.autoRate != autoOld)
            printf("Bitrate: %s %d Mbps\n", c.autoRate ? "automatico, ate" : "fixo em", c.mbps);
        if (cmd.passChanged) printf("Video original no player: %s\n", c.passthrough ? "ligado" : "desligado");
    }
    if (changed) {
        printf("3D: forca=%.0f px  convergencia=%.2f  olhos=%s\n", c.maxDisp, c.conv, c.swapEyes ? "invertidos" : "normais");
        cmd.cfgChanged = true;
    }
    if (keyPressed(VK_HOME)) { c.depthCurve = std::min(2.f, c.depthCurve + 0.05f); cmd.cfgChanged = true; printf("Jogo: curva de profundidade %.2f\n", c.depthCurve); }
    if (keyPressed(VK_END)) { c.depthCurve = std::max(0.1f, c.depthCurve - 0.05f); cmd.cfgChanged = true; printf("Jogo: curva de profundidade %.2f\n", c.depthCurve); }
    if (keyPressed('R')) {
        c.depthReversed = c.depthReversed < 0 ? 1 : (c.depthReversed == 1 ? 0 : -1);
        printf("Jogo: depth invertido = %s\n", c.depthReversed < 0 ? "automatico" : c.depthReversed ? "sim" : "nao");
    }
    if (keyPressed('F')) { c.depthFlip = !c.depthFlip; printf("Jogo: depth de cabeca para baixo = %s\n", c.depthFlip ? "sim" : "nao"); }
    if (keyPressed('Q')) cmd.quit = true;
    // Nova resolucao/fps pedida no Pico: o servidor se reinicia com ela (o supervisor relanca o processo)
    proto::VideoMode vm;
    if (net.takeVideoMode(vm)) {
        const int w = vm.w & ~3, h = vm.h & ~1, f = vm.fps;
        if (w >= 640 && h >= 360 && w <= proto::kMaxW && h <= proto::kMaxH && f >= 24 && f <= 144 &&
            (w != c.streamW || h != c.streamH || f != c.fps)) {
            printf("Pico pediu %dx%d @ %d fps: reiniciando o servidor...\n", w, h, f);
            c.streamW = w; c.streamH = h; c.fps = f;
            cmd.restart = true;
        }
    }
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

static uint64_t nowUs() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (uint64_t)(c.QuadPart * 1000000.0 / f.QuadPart);
}

// Conversao 2D -> 3D. A IA de profundidade roda em paralelo (stream proprio); quando o resultado de um
// frame anterior fica pronto, o optical flow o "carrega" ate o frame atual. Entre resultados, o mapa de
// profundidade acompanha o movimento pelo optical flow. Sem optical flow, roda de forma sincrona como antes.
struct Pipeline {
    int W = 0, H = 0, OW = 0, lw = 0, lh = 0, ln = 0;
    DepthTRT depth;
    OpticalFlow flow;
    bool flowOn = false;
    float* hist[2] = {};
    int hc = 0;
    float* fresh[2] = {};
    float* depthHi = nullptr;
    unsigned long long* zbuf = nullptr;
    uint8_t* out[2] = {};
    uint8_t* post = nullptr;  // copia do frame para os ajustes de imagem
    size_t pitch = 0;
    unsigned int* mmDev = nullptr;
    float* emaDev = nullptr;
    cudaStream_t stAI = nullptr;
    cudaEvent_t evPre = nullptr, evAI = nullptr;
    bool aiBusy = false;
    long long frameNo = 0, aiFrame = 0, lastAIStart = -1000;
    int flowSlotOf[16];
    std::atomic<bool> reset{true};
    std::atomic<int> aiDone{0}, frames3d{0};

    bool init(const Config& c, CUcontext ctx, cudaStream_t st) {
        W = c.streamW / 2; H = c.streamH; OW = c.streamW;
        if (!depth.load(c.engine)) return false;
        lw = depth.outW(); lh = depth.outH(); ln = lw * lh;
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            ok &= cudaMalloc(&hist[i], ln * sizeof(float)) == cudaSuccess;
            ok &= cudaMalloc(&fresh[i], ln * sizeof(float)) == cudaSuccess;
        }
        size_t p2 = 0;
        ok &= cudaMalloc(&depthHi, (size_t)W * H * sizeof(float)) == cudaSuccess;
        ok &= cudaMalloc(&zbuf, (size_t)OW * H * sizeof(unsigned long long)) == cudaSuccess;
        ok &= cudaMallocPitch(&out[0], &pitch, (size_t)OW * 4, H) == cudaSuccess;
        ok &= cudaMallocPitch(&out[1], &p2, (size_t)OW * 4, H) == cudaSuccess;
        size_t p3 = 0;
        ok &= cudaMallocPitch(&post, &p3, (size_t)OW * 4, H) == cudaSuccess;  // copia para os ajustes de imagem
        ok &= cudaMalloc(&mmDev, 2 * sizeof(unsigned int)) == cudaSuccess;
        ok &= cudaMalloc(&emaDev, 2 * sizeof(float)) == cudaSuccess;
        cudaMemset(emaDev, 0, 2 * sizeof(float));
        cudaStreamCreateWithFlags(&stAI, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&evPre, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&evAI, cudaEventDisableTiming);
        for (int& v : flowSlotOf) v = -1;
        if (c.flow) flowOn = flow.init(ctx, lw, lh, st);
        if (!flowOn) printf("Optical flow desligado: IA sincrona a cada frame.\n");
        return ok;
    }

    void runAI(cudaTextureObject_t tex, cudaStream_t s, bool resetEma) {
        launchPreprocess(tex, depth.input(), depth.inW(), depth.inH(), s);
        depth.infer(s);
        launchMinMax(depth.output(), ln, mmDev, s);
        launchEma(mmDev, emaDev, resetEma, s);
        launchNormalize(depth.output(), emaDev, fresh[0], ln, s);
    }

    float* gameStats = nullptr;  // [0] media do depth bruto, [1] acumulador, [2] iniciado
    // 3D a partir do depth real do jogo: sem IA.
    void convertGame(cudaTextureObject_t color, cudaTextureObject_t depthTex, const Config& c, cudaStream_t st, int buf) {
        ++frames3d;
        if (!gameStats) { cudaMalloc(&gameStats, 4 * sizeof(float)); cudaMemsetAsync(gameStats, 0, 4 * sizeof(float), st); }
        const bool rst = reset.exchange(false);
        launchGameDisparity(depthTex, depthHi, W, H, c.depthReversed, c.depthFlip, gameStats, st);
        launchMinMax(depthHi, W * H, mmDev, st);
        launchEma(mmDev, emaDev, rst, st);
        launchNormCurve(depthHi, emaDev, W * H, c.depthCurve, st);
        cudaMemsetAsync(zbuf, 0, (size_t)OW * H * sizeof(unsigned long long), st);
        launchWarp(color, depthHi, W, H, zbuf, c.maxDisp, c.conv, c.swapEyes, st);
        launchFill(color, zbuf, W, H, out[buf], pitch, (int)c.maxDisp + 4, st);
    }

    // Converte uma imagem 2D em SBS 3D (OW x H) em out[buf].
    void convert3D(cudaTextureObject_t tex, const Config& c, cudaStream_t st, int buf) {
        ++frameNo;
        ++frames3d;
        const bool rst = reset.exchange(false);
        if (rst) flow.reset();
        const int slot = flowOn ? flow.run(tex, st) : -1;
        flowSlotOf[frameNo % 16] = slot;

        if (!flowOn || rst) {
            if (aiBusy) { cudaStreamSynchronize(stAI); aiBusy = false; }
            runAI(tex, st, rst);
            launchMerge(fresh[0], hist[hc], ln, c.alpha, 0.15f, rst, st);
            ++aiDone;
        } else {
            // 1) o historico acompanha o movimento ate este frame
            if (slot >= 0) {
                launchWarpFlow(hist[hc], hist[hc ^ 1], lw, lh, flow.flow(slot), flow.flowPitch(slot), flow.flowW(), flow.flowH(), st);
                hc ^= 1;
            }
            // 2) resultado novo da IA? leva do frame em que foi calculado ate agora e junta
            if (aiBusy && cudaEventQuery(evAI) == cudaSuccess) {
                int a = 0;
                for (long long f = aiFrame + 1; f <= frameNo; ++f) {
                    const int sl = flowSlotOf[f % 16];
                    if (sl < 0 || frameNo - f >= OpticalFlow::kRing) continue;
                    launchWarpFlow(fresh[a], fresh[a ^ 1], lw, lh, flow.flow(sl), flow.flowPitch(sl), flow.flowW(), flow.flowH(), st);
                    a ^= 1;
                }
                launchMerge(fresh[a], hist[hc], ln, c.alpha, 0.15f, false, st);
                aiBusy = false;
                ++aiDone;
            }
            // 3) dispara a proxima execucao da IA (em paralelo)
            if (!aiBusy && frameNo - lastAIStart >= c.aiEvery) {
                launchPreprocess(tex, depth.input(), depth.inW(), depth.inH(), st);
                cudaEventRecord(evPre, st);
                cudaStreamWaitEvent(stAI, evPre, 0);
                depth.infer(stAI);
                launchMinMax(depth.output(), ln, mmDev, stAI);
                launchEma(mmDev, emaDev, false, stAI);
                launchNormalize(depth.output(), emaDev, fresh[0], ln, stAI);
                cudaEventRecord(evAI, stAI);
                aiBusy = true;
                aiFrame = frameNo;
                lastAIStart = frameNo;
            }
        }
        launchUpsample(hist[hc], lw, lh, tex, depthHi, W, H, st);
        cudaMemsetAsync(zbuf, 0, (size_t)OW * H * sizeof(unsigned long long), st);
        launchWarp(tex, depthHi, W, H, zbuf, c.maxDisp, c.conv, c.swapEyes, st);
        launchFill(tex, zbuf, W, H, out[buf], pitch, (int)c.maxDisp + 4, st);
    }
};

// Bitrate automatico: sobe devagar enquanto o Pico acompanha e desce rapido quando aparecem sinais de
// sobrecarga (congelamento, frame perdido, perda alta ou latencia subindo = decodificador/Wi-Fi no limite).
struct RateCtl {
    std::atomic<int> cur{0};
    clk::time_point last = clk::now(), lastDrop = clk::now() - std::chrono::seconds(30);
    float baseLat = 0.f;
    int good = 0;
    void update(const Config& c, UdpServer& net) {
        if (!c.autoRate) { cur = c.mbps; return; }
        if (cur <= 0 || cur > c.mbps) cur = c.mbps;
        const auto now = clk::now();
        if (now - last < std::chrono::seconds(1)) return;
        last = now;
        proto::ClientStats cs;
        if (!net.hasClient() || !net.clientStats(cs) || cs.latencyMs <= 0.f) return;
        const double loss = cs.rxPackets ? 100.0 * cs.lostPackets / (cs.rxPackets + cs.lostPackets) : 0.0;
        // referencia de latencia: o menor valor recente, que sobe devagar para acompanhar mudancas de cena/modo
        if (baseLat <= 0.f || cs.latencyMs < baseLat) baseLat = cs.latencyMs;
        else baseLat += 0.5f;
        const bool bad = cs.freezeMs > 0 || cs.framesLost > 0 || loss > 3.0 || cs.latencyMs > baseLat + 30.f;
        const int minMbps = std::min(30, c.mbps);
        if (bad) {
            const int n = std::max(minMbps, (int)(cur * 0.8f));
            if (n != cur) printf("Bitrate automatico: %d -> %d Mbps (%s)\n", cur.load(), n,
                                 cs.freezeMs || cs.framesLost ? "congelamento/perda no Pico" : loss > 3.0 ? "perda no Wi-Fi" : "latencia subindo");
            cur = n;
            good = 0;
            lastDrop = now;
        } else if (++good >= 2 && now - lastDrop > std::chrono::seconds(6) && cur < c.mbps) {
            cur = std::min(c.mbps, cur + std::max(5, c.mbps / 20));
            good = 0;
        }
    }
};

// Codificador recriado quando muda resolucao (2D <-> 3D) ou fps (player).
struct EncoderHolder {
    std::unique_ptr<NvencEncoder> enc;
    int w = 0, h = 0, fps = 0;
    std::atomic<bool> reinit{false};  // recriar (ex.: depois do passthrough, para reaplicar o formato do stream)
    bool ensure(CUcontext ctx, const Config& c, Pipeline& p, UdpServer& net, int ew, int eh, int efps, bool mono, int mbps) {
        if (enc && ew == w && eh == h && efps == fps && !reinit.exchange(false)) return true;
        enc.reset();
        enc = std::make_unique<NvencEncoder>();
        if (!enc->init(ctx, ew, eh, efps, mbps > 0 ? mbps : c.mbps, c.tenBit, c.preset,
                       {(CUdeviceptr)p.out[0], (CUdeviceptr)p.out[1]}, p.pitch))
            return false;
        w = ew; h = eh; fps = efps;
        net.setStreamSize(ew, eh);
        net.setMono(mono);
        net.setVideoFlags(0);
        printf("Modo %s: stream %dx%d @ %d fps\n", mono ? "2D" : "3D", ew, eh, efps);
        return true;
    }
};

struct Stats {
    std::mutex mx;
    clk::time_point t = clk::now();
    int frames = 0, recov = 0, idr = 0;
    double bytes = 0, procMs = 0, encMs = 0;
    std::atomic<int> target{0};       // bitrate alvo (automatico); 0 = nao mostrar
    std::atomic<bool> passMode{false}; // player mandando o video original
    void addProc(double ms) { std::lock_guard<std::mutex> lk(mx); procMs += ms; }
    void addEnc(double ms, size_t b, bool rec, bool key) {
        std::lock_guard<std::mutex> lk(mx);
        ++frames; encMs += ms; bytes += (double)b; recov += rec; idr += key;
    }
    // Imprime no console e envia o resumo ao Pico (1x por segundo).
    void print(Pipeline& p, UdpServer& net, const char* extra) {
        if (clk::now() - t < std::chrono::seconds(1)) return;
        std::lock_guard<std::mutex> lk(mx);
        const int ai = p.aiDone.exchange(0), f3 = p.frames3d.exchange(0);
        const uint32_t re = net.retransSent.exchange(0);
        char line[256];
        if (frames) {
            char aiTxt[48] = "2D";
            if (f3) snprintf(aiTxt, sizeof(aiTxt), "IA %d/%d frames%s", ai, f3, p.flowOn ? " + flow" : "");
            char tgt[32] = "";
            if (target > 0) snprintf(tgt, sizeof(tgt), " (alvo %d)", target.load());
            if (passMode)
                snprintf(line, sizeof(line), "%d fps | video original (sem recodificar) | %.0f Mbps | reenvios %u, keyframes %d",
                         frames, bytes * 8 / 1e6, re, idr);
            else
                snprintf(line, sizeof(line), "%d fps | preparo %.1f ms, NVENC %.1f ms | %s | %.0f Mbps%s | reenvios %u, recup. %d, IDR %d",
                         frames, procMs / frames, encMs / frames, aiTxt, bytes * 8 / 1e6, tgt, re, recov, idr);
            printf("%s%s\n", line, extra);
            net.sendSrvStats(line);
        }
        proto::ClientStats cs;
        if (net.clientStats(cs)) {
            const double lossPct = cs.rxPackets ? 100.0 * cs.lostPackets / (cs.rxPackets + cs.lostPackets) : 0;
            printf("  Pico: perda %.2f%% (FEC %u, reenvio %u) | RTT %.1f ms, jitter %.1f ms | latencia %.0f ms | "
                   "Wi-Fi %d Mbps %d dBm %d MHz | frames perdidos %u, congelado %u ms\n",
                   lossPct, cs.fecRecovered, cs.retransRecv, cs.rttMs, cs.jitterMs, cs.latencyMs, cs.linkMbps, cs.rssi,
                   cs.freqMHz, cs.framesLost, cs.freezeMs);
        }
        frames = 0; bytes = 0; procMs = 0; encMs = 0; recov = 0; idr = 0;
        t = clk::now();
    }
};

// Thread do NVENC: codifica o buffer N enquanto o laco principal ja prepara o N+1.
struct EncodeThread {
    struct Job { int buf; bool mono; int fps; uint32_t frameId; uint16_t capMs; };
    std::thread th;
    std::mutex mx;
    std::condition_variable cv;
    std::deque<Job> q;
    bool busy[2] = {false, false};
    bool run = true, failed = false;

    int acquire() {  // espera um buffer livre
        std::unique_lock<std::mutex> lk(mx);
        cv.wait(lk, [&] { return !busy[0] || !busy[1] || failed; });
        int b = !busy[0] ? 0 : 1;
        busy[b] = true;
        return b;
    }
    void release(int b) {  // buffer preparado mas nao enviado (ex.: frame descartado)
        std::lock_guard<std::mutex> lk(mx);
        busy[b] = false;
        cv.notify_all();
    }
    // Espera o NVENC terminar tudo o que esta na fila (antes de mandar frames de outra origem).
    void drain() {
        std::unique_lock<std::mutex> lk(mx);
        cv.wait(lk, [&] { return (q.empty() && !busy[0] && !busy[1]) || failed; });
    }
    void submit(const Job& j) {
        std::lock_guard<std::mutex> lk(mx);
        q.push_back(j);
        cv.notify_all();
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mx);
            run = false;
            cv.notify_all();
        }
        if (th.joinable()) th.join();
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

static bool isSplatFile(const std::string& p) {
    std::string e = p.size() > 6 ? p.substr(p.size() - 6) : p;
    for (auto& ch : e) ch = (char)tolower((unsigned char)ch);
    const std::string e4 = e.size() >= 4 ? e.substr(e.size() - 4) : e;
    return e == ".splat" || e4 == ".ply" || e4 == ".spz";
}

// Camera orbital da cena de splats. A cena nao tem um "para cima" padrao (COLMAP costuma usar -Y), entao o eixo
// pode ser trocado pelo Pico.
struct SplatOrbit {
    float tgt[3] = {0, 0, 0};
    float yaw = 0.f, pitch = 0.2f, dist = 1.f;
    int up = 0;  // 0 = -Y, 1 = +Y, 2 = +Z, 3 = -Z, 4 = +X, 5 = -X
};
static const float kSplatUp[6][3] = {{0, -1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}};
static const float kSplatFwd[6][3] = {{0, 0, 1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 1}};
static void cross3(const float a[3], const float b[3], float o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
static void norm3(float v[3]) {
    const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1e-12f) { v[0] /= l; v[1] /= l; v[2] /= l; }
}
// Direcao do olhar (F), direita e baixo da camera para a orbita atual.
static void splatAxes(const SplatOrbit& o, float F[3], float right[3], float down[3]) {
    const float* u = kSplatUp[o.up];
    const float* f = kSplatFwd[o.up];
    float sdir[3];
    cross3(f, u, sdir);
    const float cp = std::cos(o.pitch), sp = std::sin(o.pitch), cy = std::cos(o.yaw), sy = std::sin(o.yaw);
    for (int i = 0; i < 3; ++i) F[i] = cp * (cy * f[i] + sy * sdir[i]) - sp * u[i];
    norm3(F);
    cross3(F, u, right);
    norm3(right);
    cross3(F, right, down);
}

// ---- Reinicio com outra resolucao/fps ----
// O .exe roda como um supervisor leve que inicia o servidor de verdade como processo filho. Quando o Pico pede
// outra resolucao, o filho grava a nova linha de comando e sai com kRestartCode; o supervisor o relanca.
// (Recriar captura, IA, optical flow e NVENC dentro do mesmo processo seria bem mais arriscado.)
static constexpr int kRestartCode = 75;

static std::wstring toWide(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

// Aspas no padrao do Windows (CommandLineToArgvW)
static std::wstring quoteArg(const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\"") == std::wstring::npos) return a;
    std::wstring o = L"\"";
    size_t bs = 0;
    for (wchar_t ch : a) {
        if (ch == L'\\') { ++bs; continue; }
        if (ch == L'"') o.append(bs * 2 + 1, L'\\');
        else o.append(bs, L'\\');
        bs = 0;
        o += ch;
    }
    o.append(bs * 2, L'\\');
    return o + L"\"";
}

// Linha de comando do servidor com o estado atual (resolucao, fps, modo, ajustes e o video aberto).
static std::string restartArgs(const std::vector<std::string>& orig, const Config& c, const std::string& file, double pos, int sub) {
    static const char* withValue[] = {"--monitor", "--fps", "--mbps", "--engine", "--disp", "--conv", "--smooth", "--link", "--play",
                                      "--layout", "--audio-delay", "--media", "--preset", "--ai-every", "--input", "--proj",
                                      "--depth-reversed", "--depth-curve", "--res", "--start", "--sub", "--splat"};
    static const char* dropValue[] = {"--fps", "--mbps", "--disp", "--conv", "--play", "--layout", "--input", "--proj",
                                      "--depth-curve", "--res", "--start", "--sub", "--splat"};
    static const char* dropFlag[] = {"--swap", "--2d", "--no-auto-rate", "--fixed-rate", "--no-passthrough"};
    auto in = [](const std::string& a, auto& list) { for (const char* k : list) if (a == k) return true; return false; };
    std::vector<std::string> out;
    for (size_t i = 1; i < orig.size(); ++i) {
        const std::string& a = orig[i];
        if (in(a, withValue)) {
            const bool drop = in(a, dropValue);
            if (!drop) out.push_back(a);
            if (i + 1 < orig.size()) { if (!drop) out.push_back(orig[i + 1]); ++i; }
        } else if (a.size() > 1 && a[0] == '-') {
            if (!in(a, dropFlag)) out.push_back(a);
        }  // senao: arquivo arrastado (sai; o video atual vai em --play)
    }
    char b[64];
    auto add = [&](const char* k, const std::string& v) { out.push_back(k); out.push_back(v); };
    snprintf(b, sizeof(b), "%dx%d", c.streamW, c.streamH); add("--res", b);
    add("--fps", std::to_string(c.fps));
    add("--mbps", std::to_string(c.mbps));
    snprintf(b, sizeof(b), "%.2f", c.maxDisp); add("--disp", b);
    snprintf(b, sizeof(b), "%.3f", c.conv); add("--conv", b);
    snprintf(b, sizeof(b), "%.3f", c.depthCurve); add("--depth-curve", b);
    static const char* inputs[5] = {"2d", "sbs", "ou", "game", "fsbs"};
    add("--input", inputs[c.input >= 0 && c.input <= 4 ? c.input : 0]);
    static const char* projs[4] = {"auto", "flat", "180", "360"};
    add("--proj", projs[c.proj >= 0 && c.proj <= 3 ? c.proj : 0]);
    add("--layout", c.layout);
    if (c.swapEyes) out.push_back("--swap");
    if (c.mode2d) out.push_back("--2d");
    if (!c.autoRate) out.push_back("--no-auto-rate");
    if (!c.passthrough) out.push_back("--no-passthrough");
    if (!file.empty()) {
        add("--play", file);
        snprintf(b, sizeof(b), "%.2f", std::max(0.0, pos - 1.0)); add("--start", b);
        if (sub != -2) add("--sub", std::to_string(sub));
    }
    std::string line;
    for (auto& a : out) { if (!line.empty()) line += ' '; std::wstring q = quoteArg(toWide(a)); line += toUtf8(q.c_str()); }
    return line;
}

// Supervisor: relanca o servidor (este mesmo .exe, com DEPTH3D_CHILD=1) enquanto ele pedir reinicio.
static int supervise() {
    wchar_t exe[MAX_PATH * 4];
    GetModuleFileNameW(nullptr, exe, (DWORD)(sizeof(exe) / sizeof(exe[0])));
    wchar_t tmp[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp);
    const std::wstring restartFile = std::wstring(tmp) + L"depth3d_restart_" + std::to_wstring(GetCurrentProcessId()) + L".txt";
    SetEnvironmentVariableW(L"DEPTH3D_CHILD", L"1");
    SetEnvironmentVariableW(L"DEPTH3D_RESTART_FILE", restartFile.c_str());
    // Se o supervisor fechar, o servidor fecha junto
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job) SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li));
    SetConsoleCtrlHandler(nullptr, TRUE);  // Ctrl+C: o servidor encerra; o supervisor so espera ele sair
    std::wstring cmd = GetCommandLineW();
    while (true) {
        STARTUPINFOW si{sizeof(si)};
        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> buf(cmd.begin(), cmd.end());
        buf.push_back(0);
        if (!CreateProcessW(exe, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
            printf("Falha ao iniciar o servidor (erro %lu).\n", GetLastError());
            return 1;
        }
        if (job) AssignProcessToJobObject(job, pi.hProcess);
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD code = 1;
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        if (code != kRestartCode) return (int)code;
        std::string line;
        if (FILE* f = _wfopen(restartFile.c_str(), L"rb")) {
            char tmpb[4096];
            size_t n;
            while ((n = fread(tmpb, 1, sizeof(tmpb), f)) > 0) line.append(tmpb, n);
            fclose(f);
        }
        _wremove(restartFile.c_str());
        cmd = quoteArg(exe) + L" " + toWide(line);
        printf("\n=== Reiniciando com a nova resolucao ===\n\n");
    }
}

int main() {
    SetConsoleOutputCP(CP_UTF8);
    if (!GetEnvironmentVariableW(L"DEPTH3D_CHILD", nullptr, 0)) return supervise();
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
    if (!pipe.init(c, cuCtx, stream)) return 1;
    const int W = pipe.W, H = pipe.H, OW = pipe.OW;

    GameSource game;
    const bool gameOk = game.init(cap.adapter());

    UdpServer net;
    net.setMediaRoots(c.media);
    if (!net.start(proto::kPort, (double)c.linkMbps)) return 1;
    EncoderHolder enc;
    RateCtl rate;
    rate.cur = c.mbps;
    Stats stats;
    uint32_t frameId = 0;
    std::atomic<bool> forceIdr{true};
    EncodeThread encTh;
    encTh.th = std::thread([&] {
        cuCtxSetCurrent(cuCtx);
        std::vector<uint8_t> au;
        while (true) {
            EncodeThread::Job j;
            {
                std::unique_lock<std::mutex> lk(encTh.mx);
                encTh.cv.wait(lk, [&] { return !encTh.q.empty() || !encTh.run; });
                if (!encTh.run) break;
                j = encTh.q.front();
                encTh.q.pop_front();
            }
            if (!enc.ensure(cuCtx, c, pipe, net, j.mono ? W : OW, H, j.fps, j.mono, rate.cur.load())) {
                std::lock_guard<std::mutex> lk(encTh.mx);
                encTh.failed = true;
                encTh.cv.notify_all();
                break;
            }
            // Perda no Pico: invalida o frame perdido como referencia (ou IDR se ja e antigo demais)
            bool recovery = false;
            const int64_t lost = net.takeLoss();
            if (lost >= 0) {
                if ((int64_t)j.frameId - lost <= 5 && enc.enc->invalidate((uint64_t)lost)) recovery = true;
                else forceIdr = true;
            }
            const bool idr = net.takeIdrRequest() | forceIdr.exchange(false);
            if (rate.cur > 0 && rate.cur != enc.enc->bitrate()) enc.enc->setBitrate(rate.cur);
            auto t0 = clk::now();
            bool key = false;
            if (!enc.enc->encode(j.buf, j.frameId, idr, au, key)) {
                std::lock_guard<std::mutex> lk(encTh.mx);
                encTh.failed = true;
                encTh.cv.notify_all();
                break;
            }
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            stats.addEnc(ms, au.size(), recovery && !key, key);
            net.submit(std::move(au), j.frameId, key, recovery && !key, j.capMs);
            au = std::vector<uint8_t>();
            encTh.release(j.buf);
        }
    });

    // Extensao ambiente (64x36 RGB), enviada ~30x por segundo
    uint8_t* ambDev = nullptr;
    uint8_t* ambHost = nullptr;
    CU_CHECK(cudaMalloc(&ambDev, proto::kAmbW * proto::kAmbH * 3));
    CU_CHECK(cudaMallocHost(&ambHost, proto::kAmbW * proto::kAmbH * 3));
    auto lastAmb = clk::now();
    // sample: area da textura de onde tirar as cores; content: area util da tela (para o Pico)
    float postRect[4] = {0, 0, 1, 1};  // area util no olho (atualizada junto com o ambiente)
    auto sendAmbientEx = [&](cudaTextureObject_t tex, const float sample[4], const float r[4], float aspect = 0.f) {
        if (clk::now() - lastAmb < std::chrono::milliseconds(33)) return;
        lastAmb = clk::now();
        launchAmbient(tex, sample[0], sample[1], sample[2], sample[3], ambDev, proto::kAmbW, proto::kAmbH, stream);
        cudaMemcpyAsync(ambHost, ambDev, proto::kAmbW * proto::kAmbH * 3, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        uint16_t rr[4];
        for (int i = 0; i < 4; ++i) rr[i] = (uint16_t)lrintf(std::min(std::max(r[i], 0.f), 1.f) * 65535.f);
        net.sendAmbient(ambHost, rr);
        for (int i = 0; i < 4; ++i) postRect[i] = r[i];
    };
    auto sendAmbient = [&](cudaTextureObject_t tex, const float r[4]) { sendAmbientEx(tex, r, r); };

    // Entrega o buffer preparado ao NVENC (em outra thread) e segue.
    auto encodeAndSend = [&](int buf, bool mono, int fps, double procMs, uint16_t capMs) -> bool {
        if (encTh.failed) return false;
        // Ajustes de imagem do Pico (brilho, contraste, saturacao, gama, nitidez, borda suave) aplicados aqui:
        // o Pico so exibe o frame, sem trabalho extra na GPU dele.
        proto::PicCfg pc;
        if (net.pic(pc)) {
            auto fin = [](float v, float lo, float hi, float def) { return std::isfinite(v) ? std::min(hi, std::max(lo, v)) : def; };
            PostParams pp{};
            pp.bright = fin(pc.bright, -0.5f, 0.5f, 0.f);
            pp.contrast = fin(pc.contrast, 0.5f, 1.5f, 1.f);
            pp.sat = fin(pc.sat, 0.f, 2.f, 1.f);
            pp.gamma = fin(pc.gamma, 0.6f, 1.6f, 1.f);
            pp.sharp = fin(pc.sharp, 0.f, 1.f, 0.f);
            pp.feather = fin(pc.feather, 0.f, 0.2f, 0.f);
            const float crop = fin(pc.crop, 0.f, 0.25f, 0.f);
            const float rh = postRect[3] - postRect[1];
            pp.rect[0] = postRect[0]; pp.rect[2] = postRect[2];
            pp.rect[1] = postRect[1] + rh * crop; pp.rect[3] = postRect[3] - rh * crop;
            const bool neutral = fabsf(pp.bright) < 1e-3f && fabsf(pp.contrast - 1.f) < 1e-3f && fabsf(pp.sat - 1.f) < 1e-3f &&
                                 fabsf(pp.gamma - 1.f) < 1e-3f && pp.sharp < 0.01f && pp.feather < 1e-4f;
            if (!neutral && pipe.post) {
                const int ow = mono ? W : OW;
                cudaMemcpy2DAsync(pipe.post, pipe.pitch, pipe.out[buf], pipe.pitch, (size_t)ow * 4, H, cudaMemcpyDeviceToDevice, stream);
                launchPost(pipe.post, pipe.out[buf], pipe.pitch, ow, H, W, pp, stream);
                cudaStreamSynchronize(stream);
            }
        }
        stats.addProc(procMs);
        encTh.submit({buf, mono, fps, frameId++, capMs});
        return true;
    };
    // Ajustes atuais -> Pico (menu "Ajustes 3D e stream"), 1x por segundo ou logo apos uma mudanca.
    auto lastCfg = clk::now() - std::chrono::seconds(10);
    bool passActive = false;
    int projOn = 0, layoutOn = 0;  // projecao em uso (0 plana, 1 VR180, 2 VR360) e formato do arquivo no player
    auto syncCfg = [&](bool force) {
        if (!force && clk::now() - lastCfg < std::chrono::seconds(1)) return;
        lastCfg = clk::now();
        proto::StreamCfg sc{};
        sc.disp = c.maxDisp; sc.conv = c.conv; sc.curve = c.depthCurve;
        sc.swap = c.swapEyes; sc.autoRate = c.autoRate; sc.passthrough = c.passthrough;
        sc.mbps = (uint16_t)c.mbps;
        sc.curMbps = passActive ? 0 : (uint16_t)std::max(0, rate.cur.load());
        sc.proj = (uint8_t)c.proj;
        sc.projOn = (uint8_t)projOn;
        sc.layout = (uint8_t)layoutIndex(c.layout);
        sc.layoutOn = (uint8_t)layoutOn;
        sc.fps = (uint8_t)std::min(255, c.fps);
        sc.streamW = (uint16_t)c.streamW;
        sc.streamH = (uint16_t)c.streamH;
        net.sendCfg(sc);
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
    double startPos = c.startPos;
    int startSub = c.startSub;
    // Reinicio pedido pelo Pico (outra resolucao/fps): grava a nova linha de comando para o supervisor
    bool restart = false;
    auto requestRestart = [&](const std::string& file, double pos, int sub) {
        const std::string line = restartArgs(args, c, file, pos, sub);
        wchar_t path[MAX_PATH * 2];
        if (GetEnvironmentVariableW(L"DEPTH3D_RESTART_FILE", path, MAX_PATH * 2)) {
            if (FILE* f = _wfopen(path, L"wb")) { fwrite(line.data(), 1, line.size(), f); fclose(f); restart = true; }
        }
        if (!restart) printf("Nao foi possivel reiniciar sozinho: feche e abra o servidor com --res %dx%d --fps %d\n",
                             c.streamW, c.streamH, c.fps);
    };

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
        bool gameLive = false;
        auto lastGameMsg = clk::now() - std::chrono::seconds(10);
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
            if (cmd.restart) { requestRestart("", 0, -2); if (restart) return Next::Quit; }
            if (cmd.toggle2d) toggle2d();
            openPath = net.takeOpenRequest();
            if (!openPath.empty()) return Next::Open;
            if (!net.hasClient()) { Sleep(50); pipe.reset = true; forceIdr = true; next = clk::now(); continue; }
            rate.update(c, net);
            stats.target = c.autoRate ? rate.cur.load() : 0;
            {
                const int p = (c.input == 3 || c.proj <= 1) ? 0 : c.proj - 1;  // jogo e "automatica": tela plana
                if (p != projOn) { projOn = p; pipe.reset = true; forceIdr = true; cmd.cfgChanged = true; }
                layoutOn = 0;
            }
            syncCfg(cmd.cfgChanged);
            {
                const int im = net.cmdInputMode.exchange(-1);
                if (im >= 0 && im <= 4 && im != c.input) {
                    c.input = im;
                    pipe.reset = true;
                    forceIdr = true;
                    lastStatus = clk::now() - std::chrono::seconds(5);
                    static const char* names[5] = {"2D (a IA converte para 3D)", "Half SBS (lado a lado comprimido)", "ja em cima/embaixo",
                                                   "jogo (depth do ReShade)", "Full SBS (lado a lado completo)"};
                    printf("Fonte da area de trabalho: %s\n", names[im]);
                }
            }
            if (clk::now() - lastStatus > std::chrono::seconds(1)) {
                uint8_t fl = c.input == 1 ? proto::ST_INPUT_SBS : c.input == 4 ? (proto::ST_INPUT_SBS | proto::ST_INPUT_FULL)
                           : c.input == 2 ? proto::ST_INPUT_OU : c.input == 3 ? proto::ST_INPUT_GAME : 0;
                if (c.input == 3 && gameLive) fl |= proto::ST_GAME_LIVE;
                net.sendStatus(0, 0, fl, "");
                lastStatus = clk::now();
            }

            // ---- fonte "jogo": imagem + depth vindos do add-on do ReShade ----
            if (c.input == 3) {
                const bool live = gameOk && game.available();
                if (live != gameLive) {
                    gameLive = live;
                    pipe.reset = true;
                    forceIdr = true;
                    lastStatus = clk::now() - std::chrono::seconds(5);
                    if (!live) printf("Jogo: sem frames do add-on; usando a captura da area de trabalho (IA).\n");
                }
                if (!live && clk::now() - lastGameMsg > std::chrono::seconds(10)) {
                    printf("Jogo: sem conexao - %s\n", gameOk ? game.reason() : "falha ao iniciar o modo jogo.");
                    lastGameMsg = clk::now();
                }
                if (live) {
                    const int buf = encTh.acquire();
                    if (encTh.failed) return Next::Quit;
                    auto t0 = clk::now();
                    const uint16_t capMs = (uint16_t)((nowUs() / 1000) & 0xFFFF);
                    cudaTextureObject_t ctex = 0, dtex = 0;
                    if (game.acquire(stream, ctex, dtex)) {
                        if (c.mode2d) launchCopyToOut(ctex, pipe.out[buf], pipe.pitch, W, H, 0, stream);
                        else pipe.convertGame(ctex, dtex, c, stream, buf);
                        static const float fullG[4] = {0, 0, 1, 1};
                        sendAmbient(ctex, fullG);
                        cudaStreamSynchronize(stream);
                        game.release(stream);
                        const double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
                        if (!encodeAndSend(buf, c.mode2d, c.fps, procMs, capMs)) return Next::Quit;
                    } else {
                        encTh.release(buf);
                    }
                    stats.print(pipe, net, " | jogo");
                    next += period;
                    auto now2 = clk::now();
                    if (next > now2) std::this_thread::sleep_until(next);
                    else next = now2;
                    continue;
                }
            }

            const int buf = encTh.acquire();
            if (encTh.failed) return Next::Quit;
            auto t0 = clk::now();
            const uint16_t capMs = (uint16_t)((nowUs() / 1000) & 0xFFFF);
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
            static const float full[4] = {0, 0, 1, 1};
            // Area da tela com o video e o recorte de cada olho. Half SBS / cima-embaixo em tela plana usam a tela
            // inteira (como antes). Full SBS: cada olho tem a proporcao inteira (16:9 na tela plana), entao o quadro
            // 32:9 aparece com barras no monitor e so essa faixa e usada. VR: o quadro tem a proporcao do formato
            // equiretangular (VR180 = 1:1 por olho, VR360 = 2:1 por olho), encaixado no monitor.
            bool monoOut = c.mode2d;
            bool sbsCut = c.input == 1 || c.input == 4, ouCut = c.input == 2;
            float rc[4] = {0, 0, 1, 1};
            if (projOn || c.input == 4) {
                const float eyeA = projOn == 1 ? 1.f : projOn == 2 ? 2.f : 16.f / 9.f;
                float fa = eyeA;                          // 2D (mono) ou Half SBS: o quadro tem a proporcao de um olho
                if (c.input == 4) fa = eyeA * 2.f;        // Full SBS: dois olhos inteiros lado a lado
                else if (c.input == 2) fa = eyeA * 0.5f;  // VR cima/embaixo (VR360 3D costuma ser 1:1)
                const float ma = (float)cap.width() / std::max(1, cap.height());
                if (fa > ma) { const float h = ma / fa; rc[1] = (1.f - h) * 0.5f; rc[3] = 1.f - rc[1]; }
                else { const float w = fa / ma; rc[0] = (1.f - w) * 0.5f; rc[2] = 1.f - rc[0]; }
            }
            if (sbsCut || ouCut) {
                float l[4] = {rc[0], rc[1], rc[2], rc[3]}, r[4] = {rc[0], rc[1], rc[2], rc[3]};
                if (sbsCut) { l[2] = r[0] = (rc[0] + rc[2]) * 0.5f; }
                else { l[3] = r[1] = (rc[1] + rc[3]) * 0.5f; }
                launchCopyRegion(tex, l[0], l[1], l[2], l[3], pipe.out[buf], pipe.pitch, W, H, 0, stream);
                if (!monoOut) launchCopyRegion(tex, r[0], r[1], r[2], r[3], pipe.out[buf], pipe.pitch, W, H, W, stream);
                sendAmbientEx(tex, l, full);
            } else if (projOn) {  // video VR 2D: a mesma imagem esferica nos dois olhos (sem IA)
                monoOut = true;
                launchCopyRegion(tex, rc[0], rc[1], rc[2], rc[3], pipe.out[buf], pipe.pitch, W, H, 0, stream);
                sendAmbientEx(tex, rc, full);
            } else {
                if (c.mode2d) launchCopyToOut(tex, pipe.out[buf], pipe.pitch, W, H, 0, stream);
                else pipe.convert3D(tex, c, stream, buf);
                sendAmbient(tex, full);
            }
            cudaStreamSynchronize(stream);
            cudaDestroyTextureObject(tex);
            cudaGraphicsUnmapResources(1, &capRes, stream);
            double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

            if (!encodeAndSend(buf, monoOut, c.fps, procMs, capMs)) return Next::Quit;
            stats.print(pipe, net, "");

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

        // ---- Projecao (tela plana ou VR) ----
        // VR: cada olho vira a imagem esferica inteira (sem barras); video VR 2D vai igual nos dois olhos, sem IA.
        auto applyProj = [&] {
            projOn = c.proj == 0 ? vid.proj() : c.proj - 1;
            vid.setFill(projOn > 0);
            layoutOn = (int)vid.layout() + 1;
        };
        applyProj();
        auto monoOut = [&] { return c.mode2d || (projOn > 0 && !vid.stereo()); };

        // ---- Passthrough: video original direto ao Pico ----
        bool pass = false;
        auto setPass = [&](bool want) -> bool {  // true = mudou (o chamador deve reposicionar no keyframe)
            std::string why;
            if (want && !vid.passEligible(monoOut(), why)) {
                static std::string lastWhy;
                if (why != lastWhy) { printf("Video original: nao da para este arquivo (%s); recodificando.\n", why.c_str()); lastWhy = why; }
                want = false;
            }
            if (want == pass) return false;
            if (want) {
                encTh.drain();  // nada do NVENC pode chegar depois dos frames do arquivo
                vid.setPassthrough(true);
                if (!vid.passthrough()) return false;
                net.setStreamSize(vid.passW(), vid.passH());
                net.setMono(!vid.stereo());
                net.setVideoFlags(vid.passFlags());
                printf("Video original: enviando o arquivo sem recodificar (%dx%d %s).\n", vid.passW(), vid.passH(),
                       (vid.passFlags() & proto::FLAG_H264) ? "H.264" : "HEVC");
            } else {
                vid.setPassthrough(false);
                net.setVideoFlags(0);
                enc.reinit = true;  // o NVENC reaplica tamanho/formato do stream e comeca com IDR
                forceIdr = true;
                printf("Video original: desligado; recodificando com o NVENC.\n");
            }
            pass = vid.passthrough();
            passActive = pass;
            stats.passMode = pass;
            syncCfg(true);
            return true;
        };
        struct PassGuard {  // ao sair do player, volta ao formato do NVENC
            std::function<void()> f;
            ~PassGuard() { f(); }
        } passGuard{[&] {
            if (!pass) return;
            net.setVideoFlags(0);
            enc.reinit = true;
            forceIdr = true;
            passActive = false;
            stats.passMode = false;
        }};
        setPass(c.passthrough);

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
        // Manda os pacotes do arquivo cujo prazo chegou (na ordem de decodificacao).
        auto pumpPass = [&] {
            if (!pass || paused || !started) return;
            VideoSource::PassPkt pk;
            while (vid.popPass(position() + 0.5 / vfps, pk)) {
                const uint16_t capMs = (uint16_t)((nowUs() / 1000) & 0xFFFF);
                stats.addEnc(0.0, pk.data.size(), false, pk.key);
                net.submit(std::move(pk.data), frameId++, pk.key, false, capMs);
            }
        };
        auto pumpAudio = [&] {
            VideoSource::AudioChunk ch;
            while (vid.popAudio(position() - delay, ch))
                if (c.audio) net.sendAudio(ch.samples.data(), VideoSource::kChunkFrames, 2, VideoSource::kAudioRate);
        };

        auto restartHere = [&] {  // recomeca do keyframe anterior a posicao atual
            const double here = started ? position() : lastPts;
            vid.seek(here);
            lastPts = here;
            started = false;
            pipe.reset = true;
            forceIdr = true;
        };
        while (true) {
            Commands cmd = handleKeys(c, net);
            if (cmd.quit) return Next::Quit;
            if (cmd.restart) {
                requestRestart(file, started ? position() : lastPts, vid.subTrack());
                if (restart) return Next::Quit;
            }
            if (cmd.toggle2d) toggle2d();
            if (net.hasClient()) {
                rate.update(c, net);
                stats.target = (c.autoRate && !pass) ? rate.cur.load() : 0;
                syncCfg(cmd.cfgChanged);
            }
            if (cmd.layoutChanged) {  // outro formato 3D: reabre o arquivo no mesmo ponto
                openPath = file;
                startPos = started ? position() : lastPts;
                startSub = vid.subTrack();
                return Next::Open;
            }
            if (cmd.projChanged) {
                applyProj();
                pipe.reset = true;
                forceIdr = true;
                syncCfg(true);
            }
            if (cmd.toggle2d || cmd.passChanged || cmd.projChanged) {
                if (setPass(c.passthrough) && pass) restartHere();
            }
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
                if (pass) {  // o que sobrou do arquivo
                    std::vector<VideoSource::PassPkt> rest;
                    vid.flushPass(rest);
                    for (auto& pk : rest) {
                        stats.addEnc(0.0, pk.data.size(), false, pk.key);
                        net.submit(std::move(pk.data), frameId++, pk.key, false, (uint16_t)((nowUs() / 1000) & 0xFFFF));
                    }
                }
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
                pumpPass();
                pumpAudio();
                status(false);
                sendSubtitle(false);
                if (net.cmdPlayPause.load() || net.cmdSeek.load() || net.cmdDesktop.load()) break;
                Sleep(1);
            }
            pumpPass();
            pumpAudio();
            status(false);
            if (pass) {  // o video vai direto do arquivo; o frame decodificado aqui so alimenta o ambiente
                static const float fullR[4] = {0, 0, 1, 1};
                const float* cr = vid.contentRect();
                sendAmbientEx(vid.texLeft(), cr, fullR, ((cr[2] - cr[0]) * W) / std::max(1e-3f, (cr[3] - cr[1]) * H));
                char extra[64], posBuf[32];
                fmtTime(pts, posBuf);
                snprintf(extra, sizeof(extra), " | %s / %s", posBuf, durBuf);
                stats.print(pipe, net, extra);
                continue;
            }
            if (position() - pts > 2.0 / vfps) continue;  // atrasado: descarta

            const int buf = encTh.acquire();
            if (encTh.failed) return Next::Quit;
            auto t0 = clk::now();
            const uint16_t capMs = (uint16_t)((nowUs() / 1000) & 0xFFFF);
            if (vid.stereo()) {
                launchCopyToOut(vid.texLeft(), pipe.out[buf], pipe.pitch, W, H, 0, stream);
                if (!c.mode2d) launchCopyToOut(vid.texRight(), pipe.out[buf], pipe.pitch, W, H, W, stream);
            } else if (monoOut()) {
                launchCopyToOut(vid.texLeft(), pipe.out[buf], pipe.pitch, W, H, 0, stream);
            } else {
                pipe.convert3D(vid.texLeft(), c, stream, buf);
            }
            sendAmbient(vid.texLeft(), vid.contentRect());
            cudaStreamSynchronize(stream);
            double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (!encodeAndSend(buf, monoOut(), vfps, procMs, capMs)) return Next::Quit;

            char extra[64], posBuf[32];
            fmtTime(pts, posBuf);
            snprintf(extra, sizeof(extra), " | %s / %s", posBuf, durBuf);
            stats.print(pipe, net, extra);
        }
    };

    // ================================================================= MODO SPLAT
    // Cena de gaussian splats renderizada aqui, uma vista por olho (3D exato, sem IA). Os analogicos do Pico
    // giram a camera em volta da cena, aproximam e deslocam; a tela continua parada no espaco.
    auto runSplat = [&](const std::string& file) -> Next {
        const std::string name = baseName(file);
        printf("Carregando a cena de splats: %s\n", name.c_str());
        net.sendStatus(0, 0, proto::ST_SPLAT, "Carregando " + name + "...");
        auto tLoad = clk::now();
        SplatRenderer sr;
        std::string err;
        if (!sr.load(file, err)) {
            printf("Nao foi possivel abrir a cena: %s\n", err.c_str());
            return Next::Desktop;
        }
        printf("%d gaussianas (harmonicos esfericos grau %d), carregadas em %.1f s\n", sr.count(), sr.shDegree(),
               std::chrono::duration<double>(clk::now() - tLoad).count());
        printf("Pico: analogico direito gira, esquerdo aproxima (cima/baixo) e desloca (lados), B volta a camera,\n"
               "      X troca o eixo \"para cima\" se a cena aparecer de lado ou de cabeca para baixo.\n");
        SplatOrbit home;
        for (int i = 0; i < 3; ++i) home.tgt[i] = sr.center()[i];
        home.dist = sr.radius() * 1.6f;
        SplatOrbit v = home;
        net.cmdDesktop = 0;
        { float tmp[4]; net.splatInput(tmp); }
        projOn = 0;
        layoutOn = 0;
        for (int i = 0; i < 4; ++i) postRect[i] = i < 2 ? 0.f : 1.f;
        syncCfg(true);
        forceIdr = true;
        const auto period = std::chrono::nanoseconds(1000000000LL / c.fps);
        auto next = clk::now();
        auto last = clk::now();
        auto lastStatus = clk::now() - std::chrono::seconds(5);
        double renderMs = 0;
        while (true) {
            next += period;
            const auto now0 = clk::now();
            if (next < now0) next = now0;
            std::this_thread::sleep_until(next);
            const auto now = clk::now();
            const float dt = std::min(0.1f, std::chrono::duration<float>(now - last).count());
            last = now;
            Commands cmd = handleKeys(c, net);
            if (cmd.quit) return Next::Quit;
            if (cmd.restart) { requestRestart(file, 0, -2); if (restart) return Next::Quit; }
            if (cmd.toggle2d) toggle2d();
            openPath = net.takeOpenRequest();
            if (!openPath.empty()) return Next::Open;
            if (net.cmdDesktop.exchange(0)) return Next::Desktop;
            if (!net.hasClient()) { Sleep(50); forceIdr = true; next = clk::now(); continue; }
            rate.update(c, net);
            stats.target = c.autoRate ? rate.cur.load() : 0;
            syncCfg(cmd.cfgChanged);
            if (clk::now() - lastStatus > std::chrono::seconds(1)) {
                net.sendStatus(0, 0, proto::ST_SPLAT, name);
                lastStatus = clk::now();
            }

            // ---- controles ----
            float st[4];
            const uint32_t btn = net.splatInput(st);
            if (btn & proto::SPLAT_BTN_UP) {
                home.up = v.up = (v.up + 1) % 6;
                static const char* ups[6] = {"-Y", "+Y", "+Z", "-Z", "+X", "-X"};
                printf("Eixo para cima: %s\n", ups[v.up]);
                const SplatOrbit keep = v;
                v = home;
                v.up = keep.up;
            }
            if (btn & proto::SPLAT_BTN_RESET) v = home;
            const float lx = st[0], ly = st[1], rx = st[2], ry = st[3];
            v.yaw += rx * 1.6f * dt;
            v.pitch = std::min(1.5f, std::max(-1.5f, v.pitch - ry * 1.1f * dt));
            float F[3], right[3], down[3];
            splatAxes(v, F, right, down);
            const float minDist = sr.radius() * 0.03f;
            if (ly != 0.f) {
                const float nd = v.dist * std::exp(-ly * 1.3f * dt);
                if (nd < minDist) {  // ja perto do centro: passa a andar para frente (entrar na cena)
                    const float step = (v.dist - nd);
                    for (int i = 0; i < 3; ++i) v.tgt[i] += F[i] * step;
                    v.dist = minDist;
                } else v.dist = std::min(sr.radius() * 30.f, nd);
            }
            if (lx != 0.f) for (int i = 0; i < 3; ++i) v.tgt[i] += right[i] * lx * v.dist * 0.7f * dt;

            // ---- duas vistas (off-axis: o ponto de foco fica no plano da tela) ----
            const int buf = encTh.acquire();
            if (encTh.failed) return Next::Quit;
            const auto t0 = clk::now();
            const uint16_t capMs = (uint16_t)((nowUs() / 1000) & 0xFFFF);
            const float fx = (W * 0.5f) / std::tan(55.f * 3.14159265f / 360.f);  // campo de visao horizontal de 55 graus
            const float sep = v.dist * 0.04f * (c.maxDisp / 60.f);              // distancia entre os olhos
            const float focus = v.dist * (0.4f + 2.1f * c.conv);                 // distancia que fica no plano da tela
            const bool mono = c.mode2d;
            for (int eye = 0; eye < (mono ? 1 : 2); ++eye) {
                SplatCam cam{};
                for (int i = 0; i < 3; ++i) { cam.R[i] = right[i]; cam.R[3 + i] = down[i]; cam.R[6 + i] = F[i]; }
                const float side = mono ? 0.f : ((eye == 0) != c.swapEyes ? -0.5f : 0.5f);
                for (int i = 0; i < 3; ++i) cam.pos[i] = v.tgt[i] - F[i] * v.dist + right[i] * side * sep;
                cam.fx = cam.fy = fx;
                cam.cx = W * 0.5f - side * sep * fx / focus;
                cam.cy = H * 0.5f;
                cam.w = W;
                cam.h = H;
                sr.render(cam, pipe.out[buf], pipe.pitch, eye * W, stream);
            }
            cudaStreamSynchronize(stream);
            const double procMs = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            renderMs = renderMs * 0.9 + procMs * 0.1;
            if (!encodeAndSend(buf, mono, c.fps, procMs, capMs)) return Next::Quit;
            char extra[64];
            snprintf(extra, sizeof(extra), " | splats %.1f ms", renderMs);
            stats.print(pipe, net, extra);
        }
    };

    Next nx = openPath.empty() ? Next::Desktop : Next::Open;
    while (nx != Next::Quit) {
        if (nx == Next::Open) {
            std::string f = openPath;
            nx = isSplatFile(f) ? runSplat(f) : runPlayer(f);
            clearSubtitle();
        } else {
            nx = runDesktop();
        }
    }

    encTh.stop();
    net.stop();
    cudaGraphicsUnregisterResource(capRes);
    timeEndPeriod(1);
    WSACleanup();
    return restart ? kRestartCode : 0;
}
