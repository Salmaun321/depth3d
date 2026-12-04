// Depth3D Server: captura a tela (ou toca um arquivo de video), converte 2D->3D com IA
// e envia ao Pico 4 em Full SBS (ou 2D), com audio.
#include <winsock2.h>
#include <windows.h>
#include <shlobj.h>
#include <shellapi.h>
#include <timeapi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "audio_loopback.h"
#include "capture.h"
#include "depth_trt.h"
#include "encoder_nvenc.h"
#include "game_source.h"
#include "kernels.h"
#include "net_udp.h"
#include "optical_flow.h"
#include "protocol.h"
#include "subtitles.h"
#include "video_source.h"

using clk = std::chrono::steady_clock;
namespace fs = std::filesystem;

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
    bool flow = false;     // NVIDIA Optical Flow (tambem liga/desliga pelo Pico)
    int aiEvery = 1;
    int preset = 4;              // NVENC P1..P7
    bool intraRefresh = false;   // impede a divisao entre os 2 NVENC: so se pedir
    int input = 0;               // area de trabalho: 0 = IA (2D->3D), 1 = jogo (depth do ReShade)
    int depthReversed = -1;      // jogo: -1 automatico, 0 normal, 1 invertido
    bool depthFlip = false;      // jogo: depth de cabeca para baixo
    float depthCurve = 0.5f;     // jogo: < 1 realca o cenario distante
    std::vector<std::string> media;  // pastas de midia (UTF-8); padrao = Videos do usuario
};

static std::string toUtf8(const std::wstring& w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}
static std::string acpToUtf8(const char* a) {  // argumentos da linha de comando vem na pagina de codigo ANSI
    int n = MultiByteToWideChar(CP_ACP, 0, a, -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_ACP, 0, a, -1, &w[0], n);
    return toUtf8(w);
}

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
        else if (a == "--play") c.play = acpToUtf8(next());
        else if (a == "--layout") c.layout = next();
        else if (a == "--audio-delay") c.audioDelayMs = atoi(next());
        else if (a == "--loop") c.loop = true;
        else if (a == "--flow") c.flow = true;
        else if (a == "--ai-every") c.aiEvery = std::max(1, std::min(4, atoi(next())));
        else if (a == "--media") c.media.push_back(acpToUtf8(next()));
        else if (a == "--preset") c.preset = std::max(1, std::min(7, atoi(next())));
        else if (a == "--intra-refresh") c.intraRefresh = true;
        else if (a == "--input") { std::string m = next(); c.input = (m == "game" || m == "jogo") ? 1 : 0; }
        else if (a == "--depth-reversed") { std::string m = next(); c.depthReversed = m == "1" ? 1 : m == "0" ? 0 : -1; }
        else if (a == "--depth-flip") c.depthFlip = true;
        else if (a == "--depth-curve") c.depthCurve = std::min(2.f, std::max(0.1f, (float)atof(next())));
        else if (a == "--res") {
            int w = 0, h = 0;
            if (sscanf(next(), "%dx%d", &w, &h) == 2) { c.streamW = w; c.streamH = h; }
        } else if (a.size() > 2 && a[0] != '-') {
            c.play = acpToUtf8(argv[i]);  // arquivo arrastado para o .exe/.bat
        }
    }
    return c;
}

// Reinicia o servidor com outra resolucao/fps/bitrate/fonte (pedido pelo Pico): abre o novo processo com os
// mesmos argumentos (trocando so esses) e sai com o codigo 99 (os .bat nao pausam nesse caso).
static void restartServer(const proto::RestartCfg& r) {
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::wstring cmd;
    auto quote = [](const std::wstring& a) {
        return a.find_first_of(L" \t\"") == std::wstring::npos && !a.empty() ? a : L"\"" + a + L"\"";
    };
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    cmd = quote(exe);
    for (int i = 1; argv && i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--res" || a == L"--fps" || a == L"--mbps" || a == L"--input" || a == L"--play") { ++i; continue; }
        if (!a.empty() && a[0] != L'-' && (i == 1 || std::wstring(argv[i - 1]).rfind(L"--", 0) != 0)) continue;  // video arrastado
        cmd += L" " + quote(a);
    }
    if (argv) LocalFree(argv);
    cmd += L" --res " + std::to_wstring(r.w) + L"x" + std::to_wstring(r.h) + L" --fps " + std::to_wstring(r.fps) +
           L" --mbps " + std::to_wstring(r.mbps) + L" --input " + (r.input ? L"game" : L"ai");
    printf("Reiniciando: %dx%d @ %d fps, %d Mbps, fonte %s\n", r.w, r.h, r.fps, r.mbps, r.input ? "jogo" : "IA");
    STARTUPINFOW si{sizeof(si)};
    PROCESS_INFORMATION pi{};
    printf("Novo servidor: %ls\n", cmd.c_str());
    wchar_t comspec[MAX_PATH] = L"cmd.exe";
    GetEnvironmentVariableW(L"ComSpec", comspec, MAX_PATH);
    // cmd /c "..." mantem a janela aberta se o novo servidor falhar (para ver o erro)
    cmd = quote(comspec) + L" /c \"" + cmd + L" & if errorlevel 1 if not errorlevel 99 pause\"";
    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(0);
    if (CreateProcessW(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE, nullptr, nullptr, &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    } else {
        printf("Falha ao reiniciar (erro %lu).\n", GetLastError());
    }
}

static bool keyPressed(int vk) {
    static bool prev[256] = {};
    bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
    bool ctrlAlt = (GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_MENU) & 0x8000);
    bool hit = down && !prev[vk] && ctrlAlt;
    prev[vk] = down;
    return hit;
}

static cudaTextureObject_t makeTexture(cudaArray_t arr, bool normalized8) {
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = normalized8 ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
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

// Conversao 2D -> 3D (IA de profundidade + DIBR).
struct Pipeline {
    int W = 0, H = 0, OW = 0;
    DepthTRT depth;
    float* hist[2] = {};
    int histCur = 0;
    float* depthHi = nullptr;
    unsigned long long* zbuf = nullptr;
    unsigned int* mmDev = nullptr;
    unsigned int* mmHost = nullptr;  // 2 x (min, max), lidos com 1 frame de atraso (sem travar a CPU)
    cudaEvent_t mmEv[2] = {};
    int mmIdx = 0;
    bool reset = true;
    float emaMin = 0.f, emaMax = 1.f;
    uint64_t frame = 0;
    OpticalFlow flow;
    bool flowTried = false;
    CUcontext ctx = nullptr;

    bool init(const Config& c, CUcontext cuCtx) {
        ctx = cuCtx;
        W = c.streamW / 2; H = c.streamH; OW = c.streamW;
        if (!depth.load(c.engine)) return false;
        const int ln = depth.outW() * depth.outH();
        return cudaMalloc(&hist[0], ln * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&hist[1], ln * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&depthHi, (size_t)W * H * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&zbuf, (size_t)OW * H * sizeof(unsigned long long)) == cudaSuccess &&
               cudaMalloc(&mmDev, 2 * sizeof(unsigned int)) == cudaSuccess &&
               cudaMallocHost(&mmHost, 4 * sizeof(unsigned int)) == cudaSuccess &&
               cudaEventCreateWithFlags(&mmEv[0], cudaEventDisableTiming) == cudaSuccess &&
               cudaEventCreateWithFlags(&mmEv[1], cudaEventDisableTiming) == cudaSuccess;
    }

    // min/max do mapa d (n valores) lido sem travar: usa o resultado do frame anterior (no reset, espera).
    void updateMinMax(const float* d, int n, cudaStream_t st) {
        const int k = mmIdx;
        mmIdx ^= 1;
        launchMinMax(d, n, mmDev, st);
        cudaMemcpyAsync(mmHost + 2 * k, mmDev, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost, st);
        cudaEventRecord(mmEv[k], st);
        int rd = k ^ 1;
        if (reset) { cudaEventSynchronize(mmEv[k]); rd = k; }
        if (rd == k || cudaEventQuery(mmEv[rd]) == cudaSuccess) {
            float mn, mx;
            memcpy(&mn, &mmHost[2 * rd], 4);
            memcpy(&mx, &mmHost[2 * rd + 1], 4);
            if (mx > mn) {
                if (reset) { emaMin = mn; emaMax = mx; }
                else { emaMin += 0.1f * (mn - emaMin); emaMax += 0.1f * (mx - emaMax); }
            }
        }
    }

    float* gameStats = nullptr;
    float* gameLo = nullptr;
    // 3D a partir do depth real do jogo (add-on do ReShade): sem IA.
    void convertGame(cudaTextureObject_t color, cudaTextureObject_t depthTex, const Config& c, uint8_t* dst,
                     size_t pitch, cudaStream_t st) {
        if (!gameStats) { cudaMalloc(&gameStats, 4 * sizeof(float)); cudaMemsetAsync(gameStats, 0, 4 * sizeof(float), st); }
        // Mesmo caminho da IA: depth em baixa resolucao + upsample guiado pela imagem (bordas alinhadas e
        // suaves). O depth cru em resolucao cheia tem bordas duras na arma (muito perto) e gerava riscos.
        const int lw = depth.outW(), lh = depth.outH(), ln = lw * lh;
        if (!gameLo) cudaMalloc(&gameLo, (size_t)ln * sizeof(float));
        launchGameDisparity(depthTex, gameLo, lw, lh, c.depthReversed, c.depthFlip, gameStats, st);
        updateMinMax(gameLo, ln, st);
        reset = false;
        launchNormCurve(gameLo, ln, emaMin, emaMax, c.depthCurve, st);
        launchUpsample(gameLo, lw, lh, color, depthHi, W, H, st);
        cudaMemsetAsync(zbuf, 0, (size_t)OW * H * sizeof(unsigned long long), st);
        launchWarp(color, depthHi, W, H, zbuf, c.maxDisp, c.conv, c.swapEyes, st);
        launchFill(color, zbuf, W, H, dst, pitch, (int)c.maxDisp + 4, st);
    }

    bool flowReady(cudaStream_t st) {
        if (!flowTried) {
            flowTried = true;
            flow.init(ctx, depth.outW(), depth.outH(), st);
        }
        return flow.ok();
    }

    // Converte uma imagem 2D em SBS 3D (OW x H) em dst.
    void convert3D(cudaTextureObject_t tex, const Config& c, bool useFlow, int aiEvery, uint8_t* dst, size_t pitch,
                   cudaStream_t st) {
        const int lw = depth.outW(), lh = depth.outH(), ln = lw * lh;
        useFlow = useFlow && flowReady(st);
        if (!useFlow) aiEvery = 1;
        const bool runAI = reset || aiEvery <= 1 || (frame % (uint64_t)aiEvery) == 0;
        ++frame;
        int fslot = -1;
        if (useFlow) {
            if (reset) flow.reset();
            fslot = flow.run(tex, st);
        }
        if (runAI) {
            launchPreprocess(tex, depth.input(), depth.inW(), depth.inH(), st);
            depth.infer(st);
            updateMinMax(depth.output(), ln, st);
        }
        float* cur = hist[histCur];
        if (fslot >= 0 && !reset) {
            // historico compensado pelo movimento: suaviza sem rastro em cenas com movimento
            float* nxt = hist[histCur ^ 1];
            launchTemporalFlow(runAI ? depth.output() : nullptr, cur, nxt, lw, lh, flow.flow(fslot),
                               flow.flowPitch(fslot), flow.flowW(), flow.flowH(), emaMin, emaMax,
                               c.alpha, 0.15f, st);
            histCur ^= 1;
            cur = nxt;
        } else if (runAI) {
            launchTemporal(depth.output(), cur, ln, emaMin, emaMax, c.alpha, 0.15f, reset, st);
        }
        reset = false;
        launchUpsample(cur, lw, lh, tex, depthHi, W, H, st);
        cudaMemsetAsync(zbuf, 0, (size_t)OW * H * sizeof(unsigned long long), st);
        launchWarp(tex, depthHi, W, H, zbuf, c.maxDisp, c.conv, c.swapEyes, st);
        launchFill(tex, zbuf, W, H, dst, pitch, (int)c.maxDisp + 4, st);
    }
};

// ------------------------------------------------------------------ pastas de midia

static const char* kVideoExt[] = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".wmv", ".ts", ".m2ts", ".webm",
                                  ".mpg", ".mpeg", ".flv", ".iso", ".vob", ".3gp", ".ogv"};

static std::wstring lower(std::wstring s) {
    for (auto& ch : s) ch = (wchar_t)towlower(ch);
    return s;
}
static std::wstring fullPath(const std::wstring& p) {
    wchar_t buf[4096];
    DWORD n = GetFullPathNameW(p.c_str(), 4096, buf, nullptr);
    std::wstring r = n && n < 4096 ? std::wstring(buf, n) : p;
    while (r.size() > 3 && (r.back() == L'\\' || r.back() == L'/')) r.pop_back();
    return r;
}

struct Media {
    std::vector<std::wstring> roots;
    void init(const std::vector<std::string>& dirs) {
        for (auto& d : dirs) roots.push_back(fullPath(fs::u8path(d).wstring()));
        if (roots.empty()) {
            PWSTR p = nullptr;
            if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Videos, 0, nullptr, &p))) roots.push_back(p);
            CoTaskMemFree(p);
        }
        for (auto& r : roots) printf("Pasta de midia: %s\n", toUtf8(r).c_str());
    }
    // So permite caminhos dentro das pastas de midia (inclui compartilhamentos \\servidor\pasta).
    bool allowed(const std::wstring& p) const {
        std::wstring f = lower(fullPath(p));
        for (auto& r : roots) {
            std::wstring lr = lower(r);
            if (f == lr || (f.size() > lr.size() && f.compare(0, lr.size(), lr) == 0 &&
                            (f[lr.size()] == L'\\' || lr.back() == L'\\')))
                return true;
        }
        return false;
    }
    // Texto: 1a linha = caminho; depois "D|U|F \t rotulo \t caminho completo [\t MB]".
    std::string list(const std::string& pathUtf8) const {
        std::string out;
        if (pathUtf8.empty()) {
            out = "\n";
            for (auto& r : roots) out += "D\t" + toUtf8(fs::path(r).filename().empty() ? r : fs::path(r).filename().wstring()) +
                                         "\t" + toUtf8(r) + "\n";
            return out;
        }
        std::wstring p = fullPath(fs::u8path(pathUtf8).wstring());
        if (!allowed(p)) return "\n!Pasta fora das pastas de midia\n";
        out = toUtf8(p) + "\n";
        bool isRoot = false;
        for (auto& r : roots) if (lower(r) == lower(p)) isRoot = true;
        out += "U\t..\t" + (isRoot ? std::string() : toUtf8(fs::path(p).parent_path().wstring())) + "\n";
        struct E { bool dir; std::wstring name; uint64_t size; };
        std::vector<E> es;
        std::error_code ec;
        for (auto it = fs::directory_iterator(p, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            const fs::directory_entry& e = *it;
            std::wstring name = e.path().filename().wstring();
            if (name.empty() || name[0] == L'.' || name[0] == L'$') continue;
            std::error_code ec2;
            if (e.is_directory(ec2)) { es.push_back({true, name, 0}); continue; }
            std::wstring ext = lower(e.path().extension().wstring());
            bool vid = false;
            for (const char* v : kVideoExt) if (ext == fs::u8path(v).wstring()) vid = true;
            if (vid) es.push_back({false, name, (uint64_t)e.file_size(ec2)});
        }
        std::sort(es.begin(), es.end(), [](const E& a, const E& b) {
            if (a.dir != b.dir) return a.dir;
            return lower(a.name) < lower(b.name);
        });
        for (auto& e : es) {
            std::string full = toUtf8((fs::path(p) / e.name).wstring());
            if (e.dir) out += "D\t" + toUtf8(e.name) + "\t" + full + "\n";
            else out += "F\t" + toUtf8(e.name) + "\t" + full + "\t" + std::to_string(e.size >> 20) + "\n";
            if (out.size() > 60000) break;
        }
        return out;
    }
};

// ------------------------------------------------------------------ barras pretas

struct BarDetector {
    unsigned int* dev = nullptr;   // linhas + colunas
    unsigned int* host = nullptr;
    cudaEvent_t ev = nullptr;
    bool pending = false;
    float4 rect = make_float4(0, 0, 1, 1);
    float candT = 0, candS = 0;
    int stable = 0;
    bool init() {
        return cudaMalloc(&dev, (kBarRows + kBarCols) * sizeof(unsigned int)) == cudaSuccess &&
               cudaMallocHost(&host, (kBarRows + kBarCols) * sizeof(unsigned int)) == cudaSuccess &&
               cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
    }
    void launch(cudaTextureObject_t tex, cudaStream_t st) {
        if (pending) return;
        launchBarStats(tex, dev, dev + kBarRows, st);
        cudaMemcpyAsync(host, dev, (kBarRows + kBarCols) * sizeof(unsigned int), cudaMemcpyDeviceToHost, st);
        cudaEventRecord(ev, st);
        pending = true;
    }
    void reset() { rect = make_float4(0, 0, 1, 1); stable = 0; }
    // Le o resultado anterior (se pronto) e atualiza o retangulo util, simetrico em cada eixo.
    void poll() {
        if (!pending || cudaEventQuery(ev) != cudaSuccess) return;
        pending = false;
        const unsigned thr = 22;
        const unsigned* rows = host;
        const unsigned* cols = host + kBarRows;
        int t = 0, b = kBarRows - 1, l = 0, r = kBarCols - 1;
        while (t < kBarRows && rows[t] <= thr) ++t;
        if (t >= kBarRows) return;  // quadro escuro: mantem
        while (b > t && rows[b] <= thr) --b;
        while (l < kBarCols && cols[l] <= thr) ++l;
        while (r > l && cols[r] <= thr) --r;
        float vt = std::min((float)t / kBarRows, (float)(kBarRows - 1 - b) / kBarRows);
        float hs = std::min((float)l / kBarCols, (float)(kBarCols - 1 - r) / kBarCols);
        if (vt < 0.03f) vt = 0;
        if (hs < 0.03f) hs = 0;
        vt = std::min(vt, 0.3f);
        hs = std::min(hs, 0.3f);
        const float curT = rect.y, curS = rect.x;
        if (vt <= curT + 0.004f && hs <= curS + 0.004f) {  // imagem cresceu: aplica na hora
            rect = make_float4(hs, vt, 1 - hs, 1 - vt);
            stable = 0;
            return;
        }
        if (fabsf(vt - candT) < 0.006f && fabsf(hs - candS) < 0.006f) ++stable;
        else { candT = vt; candS = hs; stable = 0; }
        if (stable >= 3) { rect = make_float4(hs, vt, 1 - hs, 1 - vt); stable = 0; }
    }
};

// ------------------------------------------------------------------ extensao ambiente

struct Ambient {
    float4* thumb = nullptr;
    float* stats = nullptr;
    uint8_t* dev = nullptr;
    uint8_t* host = nullptr;
    cudaEvent_t ev = nullptr;
    bool pending = false;
    float4 pendingRect{};
    static constexpr int kMaxBytes = proto::kAmbMaxW * proto::kAmbMaxH * 3;
    int pw = 128, ph = 64;
    bool init() {
        if (cudaMalloc(&stats, 4 * sizeof(float)) != cudaSuccess) return false;
        cudaMemset(stats, 0, 4 * sizeof(float));
        return cudaMalloc(&thumb, kThumbW * kThumbH * sizeof(float4)) == cudaSuccess &&
               cudaMalloc(&dev, kMaxBytes) == cudaSuccess && cudaMallocHost(&host, kMaxBytes) == cudaSuccess &&
               cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
    }
    void launch(cudaTextureObject_t tex, float4 rect, const proto::PicCfg& pic, const PostParams& pp, cudaStream_t st) {
        if (pending) return;
        launchAmbThumb(tex, rect, thumb, st);
        pw = proto::ambWidth(pic.ambRes);
        ph = pw / 2;
        launchAmbPano(thumb, dev, pw, ph, pic.halfAngX, pic.halfAngY, pic.ambBlur, pic.ambBright, pp, pic.ambMode,
                      pic.ambLum, stats, st);
        cudaMemcpyAsync(host, dev, (size_t)pw * ph * 3, cudaMemcpyDeviceToHost, st);
        cudaEventRecord(ev, st);
        pending = true;
        pendingRect = rect;
    }
};

static void sendRect(UdpServer& net, float4 r, const uint8_t* rgb, int pw = 0, int ph = 0) {
    const size_t bytes = rgb ? (size_t)pw * ph * 3 : 0;
    std::vector<uint8_t> buf(sizeof(proto::AmbientHdr) + bytes);
    proto::AmbientHdr h{};
    auto q = [](float v) { return (uint16_t)std::max(0.f, std::min(65535.f, v * 65535.f + 0.5f)); };
    h.rect[0] = q(r.x); h.rect[1] = q(r.y); h.rect[2] = q(r.z); h.rect[3] = q(r.w);
    h.w = (uint16_t)(rgb ? pw : 0);
    h.h = (uint16_t)(rgb ? ph : 0);
    memcpy(buf.data(), &h, sizeof(h));
    if (rgb) memcpy(buf.data() + sizeof(h), rgb, bytes);
    net.sendChunked(proto::PKT_AMBIENT, buf.data(), buf.size());
}

static void fmtTime(double s, char* buf) {
    int t = (int)std::max(0.0, s);
    sprintf(buf, "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60);
}

static proto::PicCfg defaultPic() {
    proto::PicCfg p{};
    p.contrast = 1.f; p.sat = 1.f; p.gamma = 1.f;
    p.bars = -1;
    p.ambient = 1;
    p.aiEvery = 1;
    p.ambBlur = 0.6f;
    p.ambBright = 0.7f;
    p.halfAngX = 0.68f;
    p.halfAngY = 0.40f;
    p.subSize = 100;
    p.ambRes = 0;
    return p;
}

int main(int argc, char** argv) {
    Config c = parseArgs(argc, argv);
    printf("=== Depth3D Server ===\n"
           "Atalhos: Ctrl+Alt+Cima/Baixo = forca 3D | Ctrl+Alt+Esq/Dir = convergencia | Ctrl+Alt+S = inverter olhos\n"
           "         Ctrl+Alt+D = alternar 2D/3D     | Ctrl+Alt+Q = sair\n"
           "Player:  Ctrl+Alt+P = play/pause | Ctrl+Alt+PgUp/PgDn = -10 s / +10 s\n"
           "Videos tambem podem ser abertos pelo menu do Pico (pastas de midia).\n\n");

    // Sem isso, com a escala do Windows em 125%, o monitor 3840x2160 aparece como 3072x1728 e a captura sai preta.
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    timeBeginPeriod(1);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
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

    Media media;
    media.init(c.media);

    // CUDA no mesmo adaptador do monitor
    DesktopCapture cap;
    const bool capOk = cap.init(c.monitor);
    int cudaDev = 0;
    if (capOk) CU_CHECK(cudaD3D11GetDevice(&cudaDev, cap.adapter()));
    else printf("Sem captura da area de trabalho: so o player vai funcionar.\n");
    CU_CHECK(cudaSetDevice(cudaDev));
    CU_CHECK(cudaFree(0));
    CUcontext cuCtx = nullptr;
    cuCtxGetCurrent(&cuCtx);
    cudaStream_t stream;
    CU_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    Pipeline pipe;
    if (!pipe.init(c, cuCtx)) return 1;
    const int W = pipe.W, H = pipe.H, OW = pipe.OW;

    UdpServer net;
    if (!net.start(proto::kPort, (double)c.linkMbps)) return 1;
    AsyncEncoder enc;
    if (!enc.start(cuCtx, OW, H, c.mbps, c.tenBit, c.preset, c.intraRefresh, &net)) { printf("Falha ao iniciar o NVENC.\n"); return 1; }

    // buffer intermediario para os ajustes de imagem (so usado quando ha ajuste)
    uint8_t* pre = nullptr;
    size_t prePitch = 0;
    CU_CHECK(cudaMallocPitch(&pre, &prePitch, (size_t)OW * 4, H));

    BarDetector bars;
    Ambient amb;
    if (!bars.init() || !amb.init()) return 1;
    SubtitleOverlay subs;

    proto::PicCfg pic = defaultPic();
    pic.flow = c.flow ? 1 : 0;
    pic.aiEvery = (uint8_t)c.aiEvery;
    bool forceIdr = true;
    uint64_t frameNo = 0;

    // ---------------- captura da area de trabalho
    cudaGraphicsResource* capRes = nullptr;
    unsigned int* cursorDev = nullptr;
    cudaArray_t sdrArr = nullptr;  // HDR: imagem ja convertida para SDR
    cudaSurfaceObject_t sdrSurf = 0;
    cudaTextureObject_t sdrTex = 0;
    if (capOk) {
        CU_CHECK(cudaGraphicsD3D11RegisterResource(&capRes, cap.texture(),
                                                   cap.hdr() ? cudaGraphicsRegisterFlagsNone
                                                             : cudaGraphicsRegisterFlagsSurfaceLoadStore));
        CU_CHECK(cudaMalloc(&cursorDev, 256 * 256 * sizeof(unsigned int)));
        if (cap.hdr()) {
            cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
            CU_CHECK(cudaMallocArray(&sdrArr, &cd, cap.width(), cap.height(), cudaArraySurfaceLoadStore));
            cudaResourceDesc rd{};
            rd.resType = cudaResourceTypeArray;
            rd.res.array.array = sdrArr;
            cudaCreateSurfaceObject(&sdrSurf, &rd);
            sdrTex = makeTexture(sdrArr, true);
        }
    }
    AudioLoopback loopback;
    GameSource game;
    const bool gameOk = capOk && game.init(cap.adapter());
    bool gameLive = false;
    uint32_t lastGameFrame = 0;
    clk::time_point lastGameSend = clk::now(), lastGameFrameT = clk::now();
    double gameFps = 60;
    clk::time_point lastGameMsg = clk::now() - std::chrono::seconds(10);

    // ---------------- player
    enum class Mode { Desktop, Player };
    Mode mode = Mode::Desktop;
    std::unique_ptr<VideoSource> vid;
    std::string vidName;
    double basePts = 0, pausedPos = 0;
    clk::time_point baseWall = clk::now();
    bool paused = false, started = false, ended = false;
    int vfps = 30;
    std::string statusMsg;  // erro para mostrar no Pico
    auto position = [&] {
        if (paused || !started) return pausedPos;
        return basePts + std::chrono::duration<double>(clk::now() - baseWall).count();
    };
    auto pause = [&] { if (!paused) { pausedPos = position(); paused = true; } };
    auto resume = [&] { if (paused) { basePts = pausedPos; baseWall = clk::now(); paused = false; } };
    auto sendSubTracks = [&] {
        std::string t;
        if (vid) for (auto& s : vid->subTracks()) t += s.name + "\n";
        net.sendChunked(proto::PKT_SUBTRACKS, t.data(), t.size());
    };
    auto toDesktop = [&] {
        if (!capOk) { statusMsg = "!Sem captura da area de trabalho"; return; }
        if (mode == Mode::Player) pause();
        mode = Mode::Desktop;
        if (c.audio) loopback.start(&net);
        pipe.reset = true;
        bars.reset();
        forceIdr = true;
        printf("Area de trabalho\n");
    };
    auto toPlayer = [&] {
        if (!vid) return;
        loopback.stop();
        mode = Mode::Player;
        pipe.reset = true;
        bars.reset();
        forceIdr = true;
        if (!ended) resume();
        printf("Player: %s\n", vidName.c_str());
    };
    auto openVideo = [&](const std::string& path) -> bool {
        auto v = std::make_unique<VideoSource>();
        if (!v->open(path, cuCtx, W, H, c.layout)) {
            statusMsg = "!Nao consegui abrir o video";
            return false;
        }
        vid = std::move(v);
        vidName = fs::u8path(path).filename().u8string();
        vfps = std::max(1, std::min(120, (int)lround(vid->fps())));
        paused = false; started = false; ended = false; pausedPos = 0;
        subs.clear();
        statusMsg.clear();
        sendSubTracks();
        toPlayer();
        return true;
    };

    if (!c.play.empty()) {
        if (!openVideo(c.play)) return 1;
        printf("Aguardando o Pico para comecar a reproducao...\n");
    } else {
        if (!capOk) return 1;
        toDesktop();
    }

    // ---------------- estatisticas
    clk::time_point statT = clk::now(), lastStatus = clk::now() - std::chrono::seconds(1);
    clk::time_point lastTracks = clk::now();
    double procSum = 0;
    int procN = 0;
    bool hadClient = false;

    auto postParams = [&] {
        PostParams pp{pic.bright, pic.contrast, pic.sat, pic.gamma, pic.sharp};
        return pp;
    };
    auto picNeutral = [&] {
        return fabsf(pic.bright) < 0.004f && fabsf(pic.contrast - 1) < 0.004f && fabsf(pic.sat - 1) < 0.004f &&
               fabsf(pic.gamma - 1) < 0.004f && pic.sharp < 0.004f;
    };

    // Desenha um frame (2D->3D, copia 2D ou estereo nativo), aplica ajustes/legenda e entrega ao NVENC.
    // fps = taxa do encoder; capMs = carimbo da captura (medicao de latencia).
    auto produce = [&](cudaTextureObject_t texL, cudaTextureObject_t texR, bool mono, int fps, bool player,
                       cudaTextureObject_t gameDepth, double srcFps, uint16_t capMs) -> bool {
        auto t0 = clk::now();
        int slot = enc.acquire(200);
        if (slot < 0) return false;
        uint8_t* out = enc.buffer(slot);
        const size_t pitch = enc.pitch();
        const bool post = !picNeutral();
        uint8_t* tgt = post ? pre : out;
        const size_t tp = post ? prePitch : pitch;
        const int ow = mono ? W : OW;
        if (texR) {
            launchCopyToOut(texL, tgt, tp, W, H, 0, stream);
            if (!mono) launchCopyToOut(texR, tgt, tp, W, H, W, stream);
        } else if (mono) {
            launchCopyToOut(texL, tgt, tp, W, H, 0, stream);
        } else if (gameDepth) {
            pipe.convertGame(texL, gameDepth, c, tgt, tp, stream);
        } else {
            pipe.convert3D(texL, c, pic.flow != 0, pic.aiEvery, tgt, tp, stream);
        }
        if (post) launchPost(pre, prePitch, out, pitch, ow, W, H, postParams(), stream);
        if (player && vid) {
            const VideoSource::SubEvent* ev = vid->subtitleAt(position());
            if (subs.update(ev, vid->videoRect(), W, H, pic.subSize / 100.f, stream)) {
                // legenda um pouco a frente da tela no 3D convertido
                const int shift = (texR || mono) ? 0 : (int)lroundf(0.5f * c.maxDisp * (0.75f - c.conv) *
                                                                    (c.swapEyes ? -1.f : 1.f));
                subs.draw(out, pitch, W, H, !mono, shift, stream);
            }
        }
        // barras pretas e extensao ambiente (pequenos, a cada poucos frames, leitura sem travar)
        bars.poll();
        if (pic.bars < 0 && frameNo % 15 == 0) bars.launch(texL, stream);
        float4 rect = make_float4(0, 0, 1, 1);
        if (pic.bars < 0) rect = bars.rect;
        else if (pic.bars > 0) { float t = std::min(40, (int)pic.bars) / 200.f; rect = make_float4(0, t, 1, 1 - t); }
        if (amb.pending && cudaEventQuery(amb.ev) == cudaSuccess) {
            amb.pending = false;
            sendRect(net, amb.pendingRect, amb.host, amb.pw, amb.ph);
        }
        // ate ~15 por segundo, limitado a ~1,5 MB/s (1024x512 = 1,5 MB: ~1 por segundo)
        const int aw = proto::ambWidth(pic.ambRes);
        // automatico: ate 15/s limitado a ~1,5 MB/s; escolhido no Pico: o valor pedido (ate o fps do stream)
        const double ambHz = pic.ambHz ? std::min<double>(pic.ambHz, fps) : std::min(15.0, 1.5e6 / (aw * (aw / 2) * 3.0));
        const int ambEvery = std::max(1, (int)lround(fps / ambHz));
        if (pic.ambient && frameNo % ambEvery == 0) amb.launch(texL, rect, pic, postParams(), stream);
        else if (!pic.ambient && frameNo % std::max(1, fps / 2) == 0) sendRect(net, rect, nullptr);

        procSum += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        ++procN;
        enc.submit(slot, stream, ow, H, fps, mono, forceIdr, capMs);
        forceIdr = false;
        ++frameNo;
        return true;
    };

    const auto period = std::chrono::nanoseconds(1000000000LL / std::max(1, c.fps));
    auto nextT = clk::now();
    bool quit = false;
    while (!quit) {
        // ---------------- teclado e comandos do Pico
        bool cfgChanged = true;
        if (keyPressed(VK_UP)) c.maxDisp += 5.f;
        else if (keyPressed(VK_DOWN)) c.maxDisp = std::max(0.f, c.maxDisp - 5.f);
        else if (keyPressed(VK_RIGHT)) c.conv = std::min(1.f, c.conv + 0.02f);
        else if (keyPressed(VK_LEFT)) c.conv = std::max(0.f, c.conv - 0.02f);
        else if (keyPressed('S')) c.swapEyes = !c.swapEyes;
        else cfgChanged = false;
        if (cfgChanged) printf("3D: forca=%.0f px  convergencia=%.2f  olhos=%s\n", c.maxDisp, c.conv,
                               c.swapEyes ? "invertidos" : "normais");
        if (keyPressed('Q')) break;
        bool toggle2d = keyPressed('D'), playPause = keyPressed('P');
        if (keyPressed(VK_HOME)) { c.depthCurve = std::min(2.f, c.depthCurve + 0.05f); printf("Jogo: curva %.2f\n", c.depthCurve); }
        if (keyPressed(VK_END)) { c.depthCurve = std::max(0.1f, c.depthCurve - 0.05f); printf("Jogo: curva %.2f\n", c.depthCurve); }
        if (keyPressed('R')) { c.depthReversed = c.depthReversed < 0 ? 1 : (c.depthReversed == 1 ? 0 : -1); pipe.reset = true; }
        if (keyPressed('F')) { c.depthFlip = !c.depthFlip; pipe.reset = true; }
        int seek = (keyPressed(VK_NEXT) ? 10 : 0) - (keyPressed(VK_PRIOR) ? 10 : 0);
        UdpServer::Cmd cmd;
        while (net.popCmd(cmd)) {
            switch (cmd.id) {
                case proto::CMD_TOGGLE_2D: toggle2d = true; break;
                case proto::CMD_PLAY_PAUSE: playPause = true; break;
                case proto::CMD_SEEK: seek += cmd.arg; break;
                case proto::CMD_LIST: {
                    std::string t = media.list(cmd.payload);
                    net.sendChunked(proto::PKT_LIST, t.data(), t.size());
                    break;
                }
                case proto::CMD_OPEN:
                    if (media.allowed(fs::u8path(cmd.payload).wstring())) openVideo(cmd.payload);
                    break;
                case proto::CMD_DESKTOP: toDesktop(); break;
                case proto::CMD_RESUME: toPlayer(); break;
                case proto::CMD_STOP_VIDEO:
                    vid.reset();
                    subs.clear();
                    if (mode == Mode::Player) toDesktop();
                    sendSubTracks();
                    break;
                case proto::CMD_INPUT_MODE:
                    if (cmd.arg != c.input && (cmd.arg == 0 || cmd.arg == 1)) {
                        c.input = cmd.arg;
                        pipe.reset = true;
                        forceIdr = true;
                        printf("Fonte da area de trabalho: %s\n", c.input ? "jogo (depth do ReShade)" : "IA (2D -> 3D)");
                    }
                    break;
                case proto::CMD_GAME_DEPTH:
                    if (cmd.arg == 1) c.depthCurve = std::min(2.f, c.depthCurve + 0.05f);
                    else if (cmd.arg == 2) c.depthCurve = std::max(0.1f, c.depthCurve - 0.05f);
                    else if (cmd.arg == 3) c.depthReversed = c.depthReversed < 0 ? 1 : (c.depthReversed == 1 ? 0 : -1);
                    else if (cmd.arg == 4) c.depthFlip = !c.depthFlip;
                    pipe.reset = true;
                    printf("Jogo: curva %.2f, depth %s%s\n", c.depthCurve,
                           c.depthReversed < 0 ? "automatico" : (c.depthReversed ? "invertido" : "normal"),
                           c.depthFlip ? ", virado" : "");
                    break;
                case proto::CMD_RESTART:
                    if (cmd.payload.size() >= sizeof(proto::RestartCfg)) {
                        proto::RestartCfg r;
                        memcpy(&r, cmd.payload.data(), sizeof(r));
                        r.w &= ~3; r.h &= ~1;
                        if (r.w >= 640 && r.h >= 360 && r.w <= proto::kMaxW && r.h <= proto::kMaxH && r.fps >= 24 &&
                            r.fps <= 120 && r.mbps >= 10 && r.mbps <= 500) {
                            printf("Pico pediu reinicio do servidor.\n");
                            fflush(stdout);
                            // So fecha o socket (libera a porta) e sai na hora: parar encoder/audio/CUDA pode travar
                            // na saida do processo; o Windows libera tudo ao terminar.
                            net.stop();
                            restartServer(r);
                            fflush(stdout);
                            TerminateProcess(GetCurrentProcess(), 99);
                        } else {
                            printf("Reinicio recusado: configuracao invalida (%dx%d @ %d fps, %d Mbps).\n", r.w, r.h, r.fps, r.mbps);
                        }
                    } else {
                        printf("Reinicio recusado: pacote de %d bytes (APK e servidor de versoes diferentes?).\n",
                               (int)cmd.payload.size());
                    }
                    break;
                case proto::CMD_SUB_SET:
                    if (vid) { vid->setSubTrack(cmd.arg); subs.clear(); }
                    break;
                default: break;
            }
        }
        proto::PicCfg np;
        if (net.takePic(np)) {
            np.aiEvery = (uint8_t)std::max(1, std::min(4, (int)np.aiEvery));
            np.subSize = (uint8_t)std::max(50, std::min(200, (int)np.subSize));
            if (np.flow != pic.flow) { pipe.reset = true; printf("Optical flow: %s\n", np.flow ? "ligado" : "desligado"); }
            if (np.bars != pic.bars) bars.reset();
            pic = np;
        }
        if (toggle2d) {
            c.mode2d = !c.mode2d;
            pipe.reset = true;
            forceIdr = true;
            printf("Alternando para %s\n", c.mode2d ? "2D" : "3D");
        }

        // ---------------- sem Pico: espera
        if (!net.hasClient()) {
            if (hadClient) { hadClient = false; if (mode == Mode::Player) pause(); }
            Sleep(50);
            pipe.reset = true;
            forceIdr = true;
            nextT = clk::now();
            continue;
        }
        if (!hadClient) { hadClient = true; sendSubTracks(); }

        // ---------------- status para o Pico (barra de andamento, menu)
        if (clk::now() - lastStatus >= std::chrono::milliseconds(250)) {
            lastStatus = clk::now();
            proto::StatusMsg st{};
            st.mode = mode == Mode::Player ? 1 : 0;
            st.hasVideo = vid ? 1 : 0;
            st.paused = (paused || !started || ended) ? 1 : 0;
            st.pos = vid ? (float)position() : 0.f;
            st.dur = vid ? (float)vid->duration() : 0.f;
            st.subTrack = (int8_t)(vid ? vid->subTrack() : -1);
            st.flowOk = (pipe.flowTried && !pipe.flow.ok()) ? 0 : 1;
            st.input = (uint8_t)c.input;
            st.gameLive = gameLive ? 1 : 0;
            st.cfgW = (uint16_t)OW; st.cfgH = (uint16_t)H; st.cfgFps = (uint8_t)c.fps; st.cfgMbps = (uint16_t)c.mbps;
            const std::string& nm = statusMsg.empty() ? vidName : statusMsg;
            strncpy(st.name, nm.c_str(), sizeof(st.name) - 1);
            net.sendStatus(st);
            if (clk::now() - lastTracks > std::chrono::seconds(3)) { lastTracks = clk::now(); sendSubTracks(); }
        }

        // ---------------- estatisticas
        if (clk::now() - statT >= std::chrono::seconds(1)) {
            int frames = 0;
            double encMs = 0, bytes = 0;
            enc.takeStats(frames, encMs, bytes);
            if (frames) {
                char extra[64] = "";
                if (mode == Mode::Player && vid) {
                    char a[16], b[16];
                    fmtTime(position(), a);
                    fmtTime(vid->duration(), b);
                    snprintf(extra, sizeof(extra), " | %s / %s", a, b);
                }
                const int idr = net.takeIdrCount();
                char idrTxt[48] = "";
                if (idr) snprintf(idrTxt, sizeof(idrTxt), " | PERDAS: %d pedido(s) de keyframe", idr);
                printf("%d fps | preparo %.1f ms | NVENC %.1f ms | %.0f Mbps%s%s%s%s\n", frames, procN ? procSum / procN : 0.0,
                       encMs / frames, bytes * 8 / 1e6, pic.flow && pipe.flow.ok() && !gameLive ? " | flow" : "",
                       gameLive ? (game.hasFence() ? " | jogo (fence)" : " | jogo") : "", extra, idrTxt);
            }
            procSum = 0; procN = 0;
            statT = clk::now();
        }

        // =============================================================== AREA DE TRABALHO
        if (mode == Mode::Desktop) {
            // ---- fonte "jogo": imagem + depth vindos do add-on do ReShade ----
            if (c.input == 1) {
                const bool live = gameOk && game.available();
                if (live != gameLive) {
                    gameLive = live;
                    pipe.reset = true;
                    forceIdr = true;
                    printf(live ? "Jogo: recebendo imagem e depth do ReShade.\n"
                                : "Jogo: sem frames do add-on; usando a captura da area de trabalho (IA).\n");
                }
                if (!live && clk::now() - lastGameMsg > std::chrono::seconds(10)) {
                    printf("Jogo: sem conexao - %s\n", gameOk ? game.reason() : "falha ao iniciar o modo jogo.");
                    lastGameMsg = clk::now();
                }
                if (live) {
                    // Sincronizado com o jogo: cada frame novo do jogo vira exatamente um frame do stream
                    // (sem o relogio proprio, que repetia/pulava frames e dava travadas).
                    const auto t0 = clk::now();
                    while (game.frameCounter() == lastGameFrame && clk::now() - t0 < std::chrono::milliseconds(50))
                        SwitchToThread();
                    if (game.frameCounter() != lastGameFrame) {
                        const auto tn = clk::now();
                        const double dt = std::chrono::duration<double>(tn - lastGameFrameT).count();
                        if (dt > 0.002 && dt < 0.2) gameFps += 0.1 * (1.0 / dt - gameFps);  // fps real do jogo
                        lastGameFrameT = tn;
                    }
                    lastGameFrame = game.frameCounter();
                    const uint16_t gameCap = (uint16_t)nowMs32();
                    // jogo mais rapido que o --fps: nao passa do limite (o encoder foi configurado para --fps)
                    if (clk::now() - lastGameSend < period * 9 / 10) continue;
                    lastGameSend = clk::now();
                    cudaTextureObject_t ctex = 0, dtex = 0;
                    if (game.acquire(stream, ctex, dtex)) {
                        produce(ctex, 0, c.mode2d, c.fps, false, dtex, std::min<double>(c.fps, gameFps), gameCap);
                        cudaStreamSynchronize(stream);  // o add-on reaproveita o slot logo depois
                        game.release(stream);
                    }
                    nextT = clk::now();
                    continue;
                }
            } else if (gameLive) {
                gameLive = false;
            }
            bool newFrame = false;
            if (!cap.acquire(0, newFrame)) break;
            const uint16_t deskCap = (uint16_t)nowMs32();
            CU_CHECK(cudaGraphicsMapResources(1, &capRes, stream));
            cudaArray_t arr;
            CU_CHECK(cudaGraphicsSubResourceGetMappedArray(&arr, capRes, 0, 0));
            cudaArray_t img = arr;
            cudaTextureObject_t hdrTex = 0;
            if (cap.hdr()) {
                hdrTex = makeTexture(arr, false);
                launchHdrToSdr(hdrTex, sdrSurf, cap.width(), cap.height(), cap.sdrWhiteNits(), 1000.f, stream);
                img = sdrArr;
            }
            if (cap.takeCursorShapeDirty())
                cudaMemcpyAsync(cursorDev, cap.cursorPixels().data(), cap.cursorPixels().size() * 4,
                                cudaMemcpyHostToDevice, stream);
            if (cap.cursorVisible()) {
                cudaResourceDesc srd{};
                srd.resType = cudaResourceTypeArray;
                srd.res.array.array = img;
                cudaSurfaceObject_t surf = 0;
                cudaCreateSurfaceObject(&surf, &srd);
                launchCursor(surf, cursorDev, cap.cursorW(), cap.cursorH(), cap.cursorX(), cap.cursorY(),
                             cap.width(), cap.height(), stream);
                cudaDestroySurfaceObject(surf);
            }
            cudaTextureObject_t tex = cap.hdr() ? sdrTex : makeTexture(arr, true);
            const bool ok = produce(tex, 0, c.mode2d, c.fps, false, 0, c.fps, deskCap);
            if (!cap.hdr()) cudaDestroyTextureObject(tex);
            if (hdrTex) cudaDestroyTextureObject(hdrTex);
            cudaGraphicsUnmapResources(1, &capRes, stream);  // D3D espera a GPU terminar de ler
            (void)ok;

            nextT += period;
            auto now = clk::now();
            if (nextT > now) std::this_thread::sleep_until(nextT);
            else nextT = now;
            continue;
        }

        // =============================================================== PLAYER
        const double delay = c.audioDelayMs / 1000.0;
        auto pumpAudio = [&] {
            VideoSource::AudioChunk ch;
            while (vid->popAudio(position() - delay, ch))
                if (c.audio) net.sendAudio(ch.samples.data(), VideoSource::kChunkFrames, 2, VideoSource::kAudioRate);
        };
        if (playPause && started) {
            if (ended) { vid->seek(0); started = false; ended = false; paused = false; pipe.reset = true; forceIdr = true; }
            else if (paused) { resume(); printf("Play\n"); }
            else { pause(); printf("Pausado\n"); }
        } else if (playPause && !started) {
            paused = !paused;
        }
        if (seek) {
            double target = std::max(0.0, position() + seek);
            if (vid->duration() > 0) target = std::min(target, vid->duration() - 1);
            vid->seek(target);
            char b[32];
            fmtTime(target, b);
            printf("Pulando para %s\n", b);
            pausedPos = target;
            started = false;  // o relogio reinicia no proximo frame decodificado
            ended = false;
            pipe.reset = true;
            forceIdr = true;
            subs.clear();
        }
        if (paused && started) { Sleep(10); continue; }
        if (ended) { Sleep(10); continue; }

        double pts = 0;
        VideoSource::Result r = vid->next(pts, stream);
        if (r == VideoSource::End) {
            if (c.loop) { vid->seek(0); started = false; continue; }
            printf("Fim do video.\n");
            pausedPos = position();
            ended = true;
            continue;
        }
        if (r == VideoSource::Error) { printf("Erro ao decodificar o video.\n"); statusMsg = "!Erro ao decodificar"; vid.reset(); toDesktop(); continue; }

        if (!started) {
            if (paused) { pausedPos = pts; }  // pausado antes de comecar: mostra o primeiro frame
            basePts = pts; baseWall = clk::now(); started = true;
        }
        // espera a hora do frame (enviando o audio no tempo certo enquanto isso)
        while (!paused && position() < pts) {
            pumpAudio();
            Sleep(1);
        }
        pumpAudio();
        // frame muito atrasado: descarta (a decodificacao continua)
        if (!paused && position() - pts > 2.0 / vfps) continue;

        const bool stereo = vid->stereo();
        produce(vid->texLeft(), stereo ? vid->texRight() : 0, c.mode2d, vfps, true, 0, vid->fps(), (uint16_t)nowMs32());
    }

    loopback.stop();
    enc.stop();
    net.stop();
    if (capRes) cudaGraphicsUnregisterResource(capRes);
    timeEndPeriod(1);
    WSACleanup();
    return 0;
}
