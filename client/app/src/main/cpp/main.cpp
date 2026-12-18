// Depth3D Client (Pico 4): recebe o Full SBS 7680x2160, decodifica em hardware e exibe
// como uma tela 3D fixa no espaco usando dois quad layers OpenXR (um por olho, 1:1 pixel).
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <android_native_app_glue.h>
#include <media/NdkImageReader.h>
#include <jni.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#include <GLES2/gl2ext.h>

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <cmath>
#include <ctime>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "decoder.h"
#include "net.h"
#include "protocol.h"
#include "ui.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)
#define XR(x)                                                                \
    do {                                                                     \
        XrResult r__ = (x);                                                  \
        if (XR_FAILED(r__)) { LOG("%s falhou: %d", #x, r__); return false; } \
    } while (0)

constexpr bool kFlipVertical = false;  // inverta se a imagem aparecer de cabeca para baixo

// ---- Ajustes da tela virtual (controlados pelos controles e salvos no headset) ----
// Direito: analogico cima/baixo = zoom | esquerda/direita = curvatura | A = fundo / ambiente | B = resetar
//          clique no analogico = navegador de arquivos
// Esquerdo: analogico cima/baixo = distancia | esquerda/direita = -10 s / +10 s (player)
//           X = play/pause (player) | Y = alternar 2D/3D
struct Settings {
    float width = 3.2f;     // largura da tela em metros
    float distance = 2.0f;  // distancia em metros
    float curve = 0.0f;     // 0 = plana, 1 = curvatura maxima (120 graus)
    int bg = 0;             // indice em kBgColors
    float bright = 0.f;     // -0.5 .. 0.5
    float contrast = 1.f;   // 0.5 .. 1.5
    float sat = 1.f;        // 0 .. 2
    float aa = 0.5f;        // anti-aliasing: 0 = desligado ... 1 = maximo
    float gamma = 1.f;      // 0.6 .. 1.6 (> 1 clareia os meios-tons)
    int hud = 0;            // sobreposicao de estatisticas
    float boost = 0.5f;     // intensidade da "luz de contraste" (fundo modo contraste): 0 .. 1
    float cmpColor = 0.5f;  // intensidade da cor oposta na luz de contraste: 0 .. 1
    float barCrop = 0.f;    // barras pretas gravadas na imagem: fracao da altura cortada em cima e embaixo (0 .. 0.25)
    float sharp = 0.25f;    // nitidez (sharpening adaptativo): 0 = desligado .. 1 = maximo
    float feather = 0.f;    // borda suave do video (desfoque + transparencia): 0 = desligada .. 1 = 6% da altura
    int refresh = 0;        // taxa de atualizacao do Pico em Hz (0 = automatica, segue o fps do stream)
};
static const float kBgColors[][3] = {
    {0.00f, 0.00f, 0.00f},  // preto
    {0.50f, 0.50f, 0.50f},  // cinza 50%
};
constexpr int kNumBg = sizeof(kBgColors) / sizeof(kBgColors[0]);
constexpr int kBgAmbient = kNumBg;       // botao A: extensao ambiente das bordas
constexpr int kBgContrast = kNumBg + 1;  // botao A: luz de contraste (compensa o preto do display)
constexpr int kBgAmbCmp = kNumBg + 2;    // botao A: extensao ambiente + luz de contraste
constexpr int kNumBgStates = kNumBg + 5;
static inline bool bgAmbient(int bg) { return bg == kBgAmbient || bg == kBgAmbCmp; }  // extensao plana/cilindrica
static inline bool bgContrast(int bg) { return bg == kBgContrast || bg == kBgAmbCmp; }
// Ciclo do botao A: preto -> cinza 50% -> extensao ambiente -> ambiente + contraste
static const int kBgCycle[] = {0, 1, kBgAmbient, kBgAmbCmp};
constexpr int kBgCycleN = sizeof(kBgCycle) / sizeof(kBgCycle[0]);
static inline bool bgAllowed(int bg) { for (int b : kBgCycle) if (b == bg) return true; return false; }
constexpr float kMaxCurveRad = 2.0944f;  // 120 graus

constexpr int kW = proto::kMaxW, kH = proto::kMaxH;  // tamanho maximo do swapchain

static PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC pGetNativeClientBuffer;
static PFNEGLCREATEIMAGEKHRPROC pCreateImage;
static PFNEGLDESTROYIMAGEKHRPROC pDestroyImage;
static PFNGLEGLIMAGETARGETTEXTURE2DOESPROC pImageTargetTexture;

struct App {
    android_app* app = nullptr;
    bool resumed = false, exitRequested = false, sessionRunning = false;

    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId system = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSpace space = XR_NULL_HANDLE;
    XrSwapchain swapchain = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> images;
    std::vector<GLuint> fbos;
    bool srgbSwapchain = false;
    bool hasContent = false;

    EGLDisplay display = EGL_NO_DISPLAY;
    EGLConfig config = nullptr;
    EGLContext context = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    GLuint program = 0, vao = 0, extTex = 0;
    GLint locLinearize = -1, locFlip = -1, locScale = -1;
    float scaleU = 1.f, scaleV = 1.f;

    // Controles / fundo
    Settings set;
    std::string settingsPath;
    bool settingsDirty = false;
    bool hasCylinder = false;
    bool hasEquirect2 = false;  // camada esferica do compositor (VR180/VR360)
    // Taxa de atualizacao do display (XR_FB_display_refresh_rate)
    bool hasRefresh = false;
    std::vector<float> rates;   // taxas que o Pico aceita (Hz)
    float rateAsked = 0.f;      // ultima taxa pedida
    PFN_xrRequestDisplayRefreshRateFB requestRate = nullptr;
    PFN_xrGetDisplayRefreshRateFB getRate = nullptr;
    float vrYaw = 0.f;          // VR: giro da esfera (analogico direito para os lados)
    // VR sem a camada esferica: a esfera e desenhada aqui numa camada de projecao, a cada frame
    GLuint vrProg = 0;
    GLint locVrRot = -1, locVrTan = -1, locVrSpan = -1, locVrEye = -1, locVrMono = -1, locVrOu = -1, locVrScale = -1,
          locVrFlipV = -1, locVrLin = -1, locVrPic = -1, locVrGamma = -1;
    float recH = 2160.f;
    XrActionSet actionSet = XR_NULL_HANDLE;
    XrAction actStickR = XR_NULL_HANDLE, actStickL = XR_NULL_HANDLE, actA = XR_NULL_HANDLE, actB = XR_NULL_HANDLE;
    XrAction actX = XR_NULL_HANDLE, actY = XR_NULL_HANDLE, actGrip = XR_NULL_HANDLE;
    bool splatSent = false;  // modo splat: ultimo envio dos analogicos foi diferente de zero
    bool prevA = false, prevB = false, prevX = false, prevY = false, seekArmed = true;
    Receiver* rx = nullptr;
    XrSwapchain bgSwapchain = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> bgImages;
    GLuint bgFbo = 0;
    int bgRendered = -1;
    proto::StreamCfg cfg{};
    bool cfgValid = false;
    uint32_t cfgSeq = 0;
    double cfgLocalT = 0;
    float cmpDark = 0.f, cmpChroma[3] = {0, 0, 0}, cmpCur[3] = {0, 0, 0}, cmpShown[3] = {-1, -1, -1};
    double cmpTime = 0;

    // Swapchains auxiliares (ambiente, barra de andamento, navegador)
    struct Sc { XrSwapchain sc = XR_NULL_HANDLE; std::vector<GLuint> fbos; int w = 0, h = 0; };
    Sc ambSc, barSc, uiSc, subSc, hudSc, vrSc;
    // Wi-Fi (Android, via JNI) e sobreposicao de estatisticas
    JNIEnv* env = nullptr;
    jobject wifiMgr = nullptr, wifiLock = nullptr;
    bool lowLatencyWifi = false;
    double lastWifiPoll = 0, lastHud = 0;
    int wifiLink = 0, wifiRssi = 0, wifiFreq = 0;
    // Legenda atual
    struct SubRect { float x, y, w, h; GLuint tex; };
    std::vector<SubRect> subRects;
    std::vector<std::string> subLines;
    bool subVisible = false, subDirty = false;
    Ui ui;
    GLuint ambProg = 0, ambTex = 0;
    GLint locAmbRect = -1, locAmbE = -1, locAmbLin = -1, locAmbAspect = -1, locAmbCmp = -1, locAmbDesat = -1;
    float cmpAmbShown[3] = {-1, -1, -1};
    GLint locAmbCrop = -1;
    float ambCropShown = -1.f;
    std::vector<uint8_t> ambRgb;
    GLint locVidUvMax = -1, locVidGamma = -1;
    GLint locVidPic = -1, locVidK = -1, locVidTexel = -1, locVidEyeClamp = -1, locVidOu = -1, locVidFeather = -1, locVidEyeAspect = -1, locVidSharp1 = -1, locVidFeatherBlur = -1;
    proto::PicCfg picSent{};
    double picSentT = 0;
    GLuint sharpProg = 0, midTex = 0, midFbo = 0;
    int midW = 0, midH = 0;
    GLint locShSharp = -1, locShEyeW = -1, locShMono = -1, locShLin = -1, locShSize = -1;
    float recW = 2160.f, tanSpan = 2.6f;  // pixels do display por unidade de tangente = recW / tanSpan
    int outEyeW = 0, outH = 0;            // tamanho real renderizado (pre-filtrado) por olho
    bool picDirty = false;
    GLint locVidRect = -1, locVidMono = -1, locVidAmb = -1, locAmbScale = -1, locAmbFlip = -1;
    float contentRect[4] = {0, 0, 1, 1};
    bool ambValid = false, ambDirty = false, ambRendered = false;
    float ambEx = 3.f, ambEy = 3.f;
    XrAction actMenu = XR_NULL_HANDLE;
    bool prevMenu = false;
    // Barra de andamento
    uint32_t lastStatusSeq = 0;
    bool lastPaused = false, lastPlayer = false, barVisible = false;
    double barUntil = 0, lastPosS = 0, lastStatusT = 0;
    // Navegador
    struct Entry { char type; std::string label, key; unsigned long long sizeMB; };
    struct Browser {
        bool open = false, loading = false, dirty = true;
        std::string path, error;
        std::vector<std::string> titles;
        std::vector<int> selStack;
        std::vector<Entry> items;
        int sel = 0, scroll = 0;
        uint32_t reqId = 0;
        float repeatT = 0;
        int repeatDir = 0, pendingSel = 0;
        bool pic = false;  // tela de ajustes de imagem
        bool s3d = false;  // tela de ajustes 3D e stream
        int s3dSel = 0;
        bool lamaPage = false;  // subtela do globo com IA (LaMa)
        bool vid = false;       // tela de resolucao e fps
        int vidSel = 0, vidRes = 0, vidFps = 0;
        int lamaSel = 0;
        bool subs = false; // tela de escolha de legenda
        bool needRefresh = false;
        int subCurrent = -1;
        uint32_t subReq = 0;
        int picSel = 0, picRepeatDir = 0;
        float picRepeatT = 0;
        double reqT = 0;
    } br;
    std::string lastName;

    AImageReader* reader = nullptr;
    Decoder* dec = nullptr;
    int vidW = proto::kDefaultW, vidH = proto::kDefaultH;  // resolucao atual do stream
    AImage* curImage = nullptr;
    EGLImageKHR curEglImage = EGL_NO_IMAGE_KHR;
};
static void effRect(const App& s, float r[4]);
// Projecao em uso (o servidor decide; o Pico escolhe no menu): 0 = tela plana, 1 = VR180, 2 = VR360.
static float currentRate(const App& s);
static int vrMode(const App& s) { return (s.cfgValid && s.cfg.projOn <= 2) ? s.cfg.projOn : 0; }

// ---------------------------------------------------------------- EGL / GL

static bool initEgl(App& s) {
    s.display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(s.display, nullptr, nullptr);
    const EGLint cfgAttr[] = {EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                              EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                              EGL_NONE};
    EGLint n = 0;
    if (!eglChooseConfig(s.display, cfgAttr, &s.config, 1, &n) || n == 0) return false;
    const EGLint ctxAttr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    s.context = eglCreateContext(s.display, s.config, EGL_NO_CONTEXT, ctxAttr);
    const EGLint pbAttr[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
    s.surface = eglCreatePbufferSurface(s.display, s.config, pbAttr);
    if (!eglMakeCurrent(s.display, s.surface, s.surface, s.context)) return false;

    pGetNativeClientBuffer = (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC)eglGetProcAddress("eglGetNativeClientBufferANDROID");
    pCreateImage = (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
    pDestroyImage = (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");
    pImageTargetTexture = (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");
    return pGetNativeClientBuffer && pCreateImage && pDestroyImage && pImageTargetTexture;
}

static GLuint compile(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        LOG("Erro de shader: %s", log);
    }
    return sh;
}

static bool initGl(App& s) {
    const char* vs = R"(#version 320 es
        uniform bool uFlip;
        uniform vec2 uScale;  // recorte: o decodificador pode alocar linhas extras (ex. 2176)
        out vec2 vUv;
        out vec2 vEye;
        void main() {
            vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
            vEye = vec2(p.x, 1.0 - p.y);
            vUv = vec2(p.x, uFlip ? p.y : 1.0 - p.y) * uScale;
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
        })";
    const char* fs = R"(#version 320 es
        #extension GL_OES_EGL_image_external_essl3 : require
        precision highp float;
        uniform samplerExternalOES uTex;
        uniform bool uLinearize;
        uniform vec4 uRect;   // area util (sem barras pretas) no olho
        uniform bool uMono;
        uniform bool uAmbient;
        uniform vec3 uPic;    // brilho, contraste, saturacao
        uniform float uGamma;
        uniform float uK;     // reducao (texels da fonte por pixel de saida); > 1 = pre-filtro anti-aliasing
        uniform vec2 uTexel;  // tamanho de 1 texel da fonte em coordenadas de textura
        uniform bool uSbs;
        uniform bool uOu;     // olhos em cima/embaixo (video original de arquivo OU)
        uniform bool uFlip;
        uniform vec2 uScale;
        uniform vec2 uUvMax;  // area valida da textura (recorte)
        uniform float uFeather;    // borda suave: largura em alturas do olho (0 = desligada)
        uniform float uSharp1;     // nitidez na mesma passada (sem ampliacao): 0 = desligada
        uniform bool uFeatherBlur; // desfoque da borda aqui (so no video original; no stream do PC ele ja vem feito)
        uniform float uEyeAspect;  // largura/altura de exibicao do olho
        // Catmull-Rom com 9 leituras bilineares (ampliacao mais nitida que o bilinear)
        vec3 bicubic(vec2 uv, vec2 lo, vec2 hi) {
            vec2 sp = uv / uTexel;
            vec2 t1 = floor(sp - 0.5) + 0.5;
            vec2 f = sp - t1;
            vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
            vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
            vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
            vec2 w3 = f * f * (-0.5 + 0.5 * f);
            vec2 w12 = w1 + w2;
            vec2 p0 = clamp((t1 - 1.0) * uTexel, lo, hi);
            vec2 p3 = clamp((t1 + 2.0) * uTexel, lo, hi);
            vec2 p12 = clamp((t1 + w2 / w12) * uTexel, lo, hi);
            vec3 r = vec3(0.0);
            r += texture(uTex, vec2(p0.x, p0.y)).rgb * w0.x * w0.y;
            r += texture(uTex, vec2(p12.x, p0.y)).rgb * w12.x * w0.y;
            r += texture(uTex, vec2(p3.x, p0.y)).rgb * w3.x * w0.y;
            r += texture(uTex, vec2(p0.x, p12.y)).rgb * w0.x * w12.y;
            r += texture(uTex, vec2(p12.x, p12.y)).rgb * w12.x * w12.y;
            r += texture(uTex, vec2(p3.x, p12.y)).rgb * w3.x * w12.y;
            r += texture(uTex, vec2(p0.x, p3.y)).rgb * w0.x * w3.y;
            r += texture(uTex, vec2(p12.x, p3.y)).rgb * w12.x * w3.y;
            r += texture(uTex, vec2(p3.x, p3.y)).rgb * w3.x * w3.y;
            return max(r, vec3(0.0));
        }
        vec3 fetchAA(vec2 uv, float eye) {
            if (uK >= 0.99) return texture(uTex, uv).rgb;  // sem ampliacao: leitura direta
            // limita as amostras ao olho atual (nao mistura esquerdo/direito)
            vec2 lo, hi;
            if (uOu) {
                float y0 = uFlip ? 0.5 - eye * 0.5 : eye * 0.5;
                lo = vec2(0.0, y0 * uUvMax.y) + uTexel * 0.5;
                hi = vec2(uUvMax.x, (y0 + 0.5) * uUvMax.y) - uTexel * 0.5;
            } else {
                lo = vec2(uSbs ? eye * 0.5 * uUvMax.x : 0.0, 0.0) + uTexel * 0.5;
                hi = vec2(uSbs ? (eye + 1.0) * 0.5 * uUvMax.x : uUvMax.x, uUvMax.y) - uTexel * 0.5;
            }
            if (uK < 0.99) return bicubic(uv, lo, hi);
            return texture(uTex, uv).rgb;
        }
        in vec2 vUv;
        in vec2 vEye;
        out vec4 oColor;
        vec3 srgbToLinear(vec3 c) {
            return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
        }
        void main() {
            vec2 e = vec2(uMono ? vEye.x : fract(vEye.x * 2.0), vEye.y);
            if (uAmbient && (e.x < uRect.x || e.y < uRect.y || e.x > uRect.z || e.y > uRect.w)) {
                oColor = vec4(0.0);  // barras pretas ficam transparentes: o ambiente aparece por tras
                return;
            }
            if (e.y < uRect.y || e.y > uRect.w) {  // barras cortadas pelo slider: preto puro
                oColor = vec4(0.0, 0.0, 0.0, 1.0);
                return;
            }
            float eye = (uSbs && vEye.x >= 0.5) ? 1.0 : 0.0;
            vec2 uv = vUv;
            if (uOu) {  // a saida e sempre lado a lado: busca o olho na metade de cima/baixo
                float iy = (vEye.y + eye) * 0.5;
                uv = vec2(e.x, uFlip ? 1.0 - iy : iy) * uScale;
            }
            vec3 c = fetchAA(uv, eye);
            if (uSharp1 > 0.0) {
                // Nitidez adaptativa (estilo AMD CAS) na mesma passada: vizinhos a 1 texel, limitados ao olho atual.
                vec2 lo, hi;
                if (uOu) {
                    float y0 = uFlip ? 0.5 - eye * 0.5 : eye * 0.5;
                    lo = vec2(0.0, y0 * uUvMax.y); hi = vec2(uUvMax.x, (y0 + 0.5) * uUvMax.y);
                } else {
                    lo = vec2(uSbs ? eye * 0.5 * uUvMax.x : 0.0, 0.0);
                    hi = vec2(uSbs ? (eye + 1.0) * 0.5 * uUvMax.x : uUvMax.x, uUvMax.y);
                }
                lo += uTexel * 0.5; hi -= uTexel * 0.5;
                vec3 nb = texture(uTex, clamp(uv + vec2(0.0, uTexel.y), lo, hi)).rgb;
                vec3 nh = texture(uTex, clamp(uv - vec2(0.0, uTexel.y), lo, hi)).rgb;
                vec3 nd = texture(uTex, clamp(uv - vec2(uTexel.x, 0.0), lo, hi)).rgb;
                vec3 nf = texture(uTex, clamp(uv + vec2(uTexel.x, 0.0), lo, hi)).rgb;
                vec3 mn = min(min(min(nd, c), min(nf, nb)), nh);
                vec3 mx = max(max(max(nd, c), max(nf, nb)), nh);
                vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
                vec3 w = amp * (-1.0 / mix(8.0, 4.0, uSharp1));
                c = clamp((c + (nb + nd + nf + nh) * w) / (1.0 + 4.0 * w), 0.0, 1.0);
            }
            float alpha = 1.0;
            if (uFeather > 0.0) {
                // Borda suave: perto da borda da area util a imagem e desfocada (mais quanto mais perto)
                // e fica transparente aos poucos, misturando com o fundo/globo.
                float dx = min(e.x - uRect.x, uRect.z - e.x) * uEyeAspect;
                float dy = min(e.y - uRect.y, uRect.w - e.y);
                float t = clamp(min(dx, dy) / uFeather, 0.0, 1.0);
                if (t < 1.0 && uFeatherBlur) {
                    vec2 lo, hi;
                    if (uOu) {
                        float y0 = uFlip ? 0.5 - eye * 0.5 : eye * 0.5;
                        lo = vec2(0.0, y0 * uUvMax.y); hi = vec2(uUvMax.x, (y0 + 0.5) * uUvMax.y);
                    } else {
                        lo = vec2(uSbs ? eye * 0.5 * uUvMax.x : 0.0, 0.0);
                        hi = vec2(uSbs ? (eye + 1.0) * 0.5 * uUvMax.x : uUvMax.x, uUvMax.y);
                    }
                    lo += uTexel * 0.5; hi -= uTexel * 0.5;
                    vec2 span = vec2((uSbs && !uOu ? 0.5 : 1.0) * uUvMax.x / uEyeAspect, (uOu ? 0.5 : 1.0) * uUvMax.y);
                    float rad = (1.0 - t) * uFeather * 0.5;
                    vec3 acc = c;
                    float ws = 1.0;
                    for (int k = 0; k < 8; ++k) {
                        float a = float(k) * 0.785398 + 0.39;
                        vec2 d = vec2(cos(a), sin(a)) * span * rad;
                        acc += texture(uTex, clamp(uv + d, lo, hi)).rgb;
                        acc += texture(uTex, clamp(uv + d * 0.45, lo, hi)).rgb;
                        ws += 2.0;
                    }
                    c = acc / ws;
                }
                alpha = t * t * (3.0 - 2.0 * t);
            }
            c = (c - 0.5) * uPic.y + 0.5 + uPic.x;
            c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, uPic.z);
            c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / uGamma));
            oColor = vec4((uLinearize ? srgbToLinear(c) : c) * alpha, alpha);
        })";
    s.program = glCreateProgram();
    glAttachShader(s.program, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(s.program, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(s.program);
    s.locLinearize = glGetUniformLocation(s.program, "uLinearize");
    s.locFlip = glGetUniformLocation(s.program, "uFlip");
    s.locScale = glGetUniformLocation(s.program, "uScale");
    s.locVidRect = glGetUniformLocation(s.program, "uRect");
    s.locVidMono = glGetUniformLocation(s.program, "uMono");
    s.locVidAmb = glGetUniformLocation(s.program, "uAmbient");
    s.locVidPic = glGetUniformLocation(s.program, "uPic");
    s.locVidK = glGetUniformLocation(s.program, "uK");
    s.locVidGamma = glGetUniformLocation(s.program, "uGamma");
    s.locVidTexel = glGetUniformLocation(s.program, "uTexel");
    s.locVidEyeClamp = glGetUniformLocation(s.program, "uSbs");
    s.locVidOu = glGetUniformLocation(s.program, "uOu");
    s.locVidFeather = glGetUniformLocation(s.program, "uFeather");
    s.locVidSharp1 = glGetUniformLocation(s.program, "uSharp1");
    s.locVidFeatherBlur = glGetUniformLocation(s.program, "uFeatherBlur");
    s.locVidEyeAspect = glGetUniformLocation(s.program, "uEyeAspect");

    // Nitidez adaptativa (no estilo do AMD CAS): realca detalhes de baixo contraste e quase nao mexe
    // em bordas que ja sao fortes (sem halos). Segunda passada, no tamanho final, por olho.
    const char* sfs = R"(#version 320 es
        precision highp float;
        uniform sampler2D uMid;
        uniform float uSharp;
        uniform int uEyeW;
        uniform bool uMono;
        uniform bool uLin;
        uniform ivec2 uSize;
        out vec4 o;
        vec3 srgbToLinear(vec3 c) {
            return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
        }
        void main() {
            ivec2 p = ivec2(gl_FragCoord.xy);
            int x0 = (uMono || p.x < uEyeW) ? 0 : uEyeW;
            int x1 = (uMono || p.x >= uEyeW) ? uSize.x - 1 : uEyeW - 1;
            vec4 ce = texelFetch(uMid, p, 0);
            vec3 e = ce.rgb;
            vec3 b = texelFetch(uMid, ivec2(p.x, min(p.y + 1, uSize.y - 1)), 0).rgb;
            vec3 h = texelFetch(uMid, ivec2(p.x, max(p.y - 1, 0)), 0).rgb;
            vec3 d = texelFetch(uMid, ivec2(max(p.x - 1, x0), p.y), 0).rgb;
            vec3 f = texelFetch(uMid, ivec2(min(p.x + 1, x1), p.y), 0).rgb;
            vec3 mn = min(min(min(d, e), min(f, b)), h);
            vec3 mx = max(max(max(d, e), max(f, b)), h);
            vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
            vec3 w = amp * (-1.0 / mix(8.0, 4.0, uSharp));
            vec3 c = clamp((e + (b + d + f + h) * w) / (1.0 + 4.0 * w), 0.0, 1.0);
            vec3 cu = ce.a > 0.001 ? min(c / ce.a, vec3(1.0)) : c;  // borda suave: cor pre-multiplicada pelo alfa
            o = vec4((uLin ? srgbToLinear(cu) : cu) * ce.a, ce.a);
        })";
    s.sharpProg = glCreateProgram();
    glAttachShader(s.sharpProg, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(s.sharpProg, compile(GL_FRAGMENT_SHADER, sfs));
    glLinkProgram(s.sharpProg);
    s.locShSharp = glGetUniformLocation(s.sharpProg, "uSharp");
    s.locShEyeW = glGetUniformLocation(s.sharpProg, "uEyeW");
    s.locShMono = glGetUniformLocation(s.sharpProg, "uMono");
    s.locShLin = glGetUniformLocation(s.sharpProg, "uLin");
    s.locShSize = glGetUniformLocation(s.sharpProg, "uSize");
    s.locVidUvMax = glGetUniformLocation(s.program, "uUvMax");

    // Shader da extensao ambiente: estica e desfoca as cores das bordas para fora do conteudo.
    const char* afs = R"(#version 320 es
        precision highp float;
        uniform sampler2D uAmb;
        uniform vec4 uRect;     // conteudo dentro da tela (0..1)
        uniform vec2 uE;        // tamanho da camada ambiente em "telas"
        uniform float uAspect;  // largura/altura da tela
        uniform bool uLin;
        uniform vec3 uCmp;      // luz de contraste (sRGB), 0 = desligada
        uniform float uDesat;   // quanto tirar da cor propria da imagem na extensao
        uniform float uCrop;    // barras gravadas na imagem: fracao cortada em cima e embaixo do mapa
        in vec2 vUv;
        out vec4 o;
        void main() {
            vec2 p = (vUv - 0.5) * uE + 0.5;                  // coordenadas da tela
            vec2 q = (p - uRect.xy) / (uRect.zw - uRect.xy);  // coordenadas do conteudo
            vec2 outside = max(max(-q, q - 1.0), 0.0) * (uRect.zw - uRect.xy);
            float d = length(outside * vec2(uAspect, 1.0));   // distancia fora do conteudo (em alturas de tela)
            float r = 0.03 + d * 0.35;                         // desfoque cresce com a distancia
            vec3 c = vec3(0.0);
            for (int j = -2; j <= 2; ++j)
                for (int i = -2; i <= 2; ++i)
                {
                    vec2 m = clamp(q + vec2(float(i), float(j)) * r * 0.5, 0.0, 1.0);
                    m.y = uCrop + m.y * (1.0 - 2.0 * uCrop);  // pula as barras pretas do mapa
                    c += texture(uAmb, m).rgb;
                }
            c /= 25.0;
            // Ambiente + contraste: mantem as formas/variacoes da borda, mas tira parte da cor
            // da propria imagem e soma a luz de cor oposta (mais forte quanto mais escura a cena).
            float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
            c = clamp(mix(c, vec3(y), uDesat) + uCmp, 0.0, 1.0);
            if (uLin) c = pow(c, vec3(2.2));
            float a = exp(-d * 1.4) * 0.85;                    // some aos poucos na periferia
            o = vec4(c * a, a);
        })";
    s.ambProg = glCreateProgram();
    glAttachShader(s.ambProg, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(s.ambProg, compile(GL_FRAGMENT_SHADER, afs));
    glLinkProgram(s.ambProg);
    s.locAmbRect = glGetUniformLocation(s.ambProg, "uRect");
    s.locAmbE = glGetUniformLocation(s.ambProg, "uE");
    s.locAmbAspect = glGetUniformLocation(s.ambProg, "uAspect");
    s.locAmbLin = glGetUniformLocation(s.ambProg, "uLin");
    s.locAmbScale = glGetUniformLocation(s.ambProg, "uScale");
    s.locAmbFlip = glGetUniformLocation(s.ambProg, "uFlip");
    s.locAmbCmp = glGetUniformLocation(s.ambProg, "uCmp");
    s.locAmbDesat = glGetUniformLocation(s.ambProg, "uDesat");
    s.locAmbCrop = glGetUniformLocation(s.ambProg, "uCrop");

    // VR sem a camada esferica do compositor: para cada pixel do olho, a direcao do olhar vira longitude/latitude
    // e le direto do video (equiretangular). VR180 = 180 graus na horizontal; fora disso fica preto.
    const char* vfs = R"(#version 320 es
        #extension GL_OES_EGL_image_external_essl3 : require
        precision highp float;
        uniform samplerExternalOES uTex;
        uniform mat3 uRot;     // olhar -> esfera (cabeca e giro)
        uniform vec4 uTan;     // tangentes do campo de visao: esquerda, direita, baixo, cima
        uniform float uSpan;   // largura horizontal da esfera em radianos (pi ou 2 pi)
        uniform float uEyeIdx; // 0 = esquerdo, 1 = direito
        uniform bool uMono;
        uniform bool uOu;
        uniform vec2 uScale;
        uniform bool uFlipV;
        uniform bool uLin;
        uniform vec3 uPic;
        uniform float uGamma;
        in vec2 vEye;
        out vec4 o;
        void main() {
            vec2 t = vec2(mix(uTan.x, uTan.y, vEye.x), mix(uTan.w, uTan.z, vEye.y));
            vec3 d = normalize(uRot * vec3(t, -1.0));
            float lon = atan(d.x, -d.z);
            float lat = asin(clamp(d.y, -1.0, 1.0));
            float u = 0.5 + lon / uSpan;
            if (u < 0.0 || u > 1.0) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }
            vec2 e = vec2(u, clamp(0.5 - lat / 3.14159265, 0.0, 1.0));
            vec2 uv = uMono ? e : (uOu ? vec2(e.x, (e.y + uEyeIdx) * 0.5) : vec2((e.x + uEyeIdx) * 0.5, e.y));
            if (uFlipV) uv.y = 1.0 - uv.y;
            vec3 c = texture(uTex, uv * uScale).rgb;
            c = (c - 0.5) * uPic.y + 0.5 + uPic.x;
            c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, uPic.z);
            c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / uGamma));
            if (uLin) c = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), vec3(greaterThan(c, vec3(0.04045))));
            o = vec4(c, 1.0);
        })";
    s.vrProg = glCreateProgram();
    glAttachShader(s.vrProg, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(s.vrProg, compile(GL_FRAGMENT_SHADER, vfs));
    glLinkProgram(s.vrProg);
    s.locVrRot = glGetUniformLocation(s.vrProg, "uRot");
    s.locVrTan = glGetUniformLocation(s.vrProg, "uTan");
    s.locVrSpan = glGetUniformLocation(s.vrProg, "uSpan");
    s.locVrEye = glGetUniformLocation(s.vrProg, "uEyeIdx");
    s.locVrMono = glGetUniformLocation(s.vrProg, "uMono");
    s.locVrOu = glGetUniformLocation(s.vrProg, "uOu");
    s.locVrScale = glGetUniformLocation(s.vrProg, "uScale");
    s.locVrFlipV = glGetUniformLocation(s.vrProg, "uFlipV");
    s.locVrLin = glGetUniformLocation(s.vrProg, "uLin");
    s.locVrPic = glGetUniformLocation(s.vrProg, "uPic");
    s.locVrGamma = glGetUniformLocation(s.vrProg, "uGamma");

    glGenTextures(1, &s.ambTex);
    glBindTexture(GL_TEXTURE_2D, s.ambTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    s.ui.init();
    glGenVertexArrays(1, &s.vao);

    glGenTextures(1, &s.extTex);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, s.extTex);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return true;
}

// ---------------------------------------------------------------- OpenXR

static bool initXr(App& s) {
    PFN_xrInitializeLoaderKHR initLoader = nullptr;
    xrGetInstanceProcAddr(XR_NULL_HANDLE, "xrInitializeLoaderKHR", (PFN_xrVoidFunction*)&initLoader);
    if (initLoader) {
        XrLoaderInitInfoAndroidKHR li{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
        li.applicationVM = s.app->activity->vm;
        li.applicationContext = s.app->activity->clazz;
        initLoader((XrLoaderInitInfoBaseHeaderKHR*)&li);
    }

    uint32_t nExt = 0;
    xrEnumerateInstanceExtensionProperties(nullptr, 0, &nExt, nullptr);
    std::vector<XrExtensionProperties> props(nExt, {XR_TYPE_EXTENSION_PROPERTIES});
    xrEnumerateInstanceExtensionProperties(nullptr, nExt, &nExt, props.data());
    std::vector<const char*> exts = {XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME, XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME};
    bool hasBdController = false;
    for (auto& p : props) {
        if (!strcmp(p.extensionName, XR_KHR_COMPOSITION_LAYER_CYLINDER_EXTENSION_NAME)) s.hasCylinder = true;
        if (!strcmp(p.extensionName, "XR_BD_controller_interaction")) hasBdController = true;
        if (!strcmp(p.extensionName, XR_KHR_COMPOSITION_LAYER_EQUIRECT2_EXTENSION_NAME)) s.hasEquirect2 = true;
        if (!strcmp(p.extensionName, XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME)) s.hasRefresh = true;
    }
    if (s.hasRefresh) exts.push_back(XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
    if (s.hasCylinder) exts.push_back(XR_KHR_COMPOSITION_LAYER_CYLINDER_EXTENSION_NAME);
    if (s.hasEquirect2) exts.push_back(XR_KHR_COMPOSITION_LAYER_EQUIRECT2_EXTENSION_NAME);
    if (hasBdController) exts.push_back("XR_BD_controller_interaction");
    LOG("Cilindro: %s, esfera (equirect2): %s, controle Pico: %s", s.hasCylinder ? "sim" : "nao", s.hasEquirect2 ? "sim" : "nao",
        hasBdController ? "sim" : "nao");
    XrInstanceCreateInfoAndroidKHR ia{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
    ia.applicationVM = s.app->activity->vm;
    ia.applicationActivity = s.app->activity->clazz;
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    ci.next = &ia;
    strcpy(ci.applicationInfo.applicationName, "Depth3D");
    ci.applicationInfo.apiVersion = XR_MAKE_VERSION(1, 0, 0);
    ci.enabledExtensionCount = (uint32_t)exts.size();
    ci.enabledExtensionNames = exts.data();
    XR(xrCreateInstance(&ci, &s.instance));

    XrSystemGetInfo sg{XR_TYPE_SYSTEM_GET_INFO};
    sg.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    XR(xrGetSystem(s.instance, &sg, &s.system));
    {
        uint32_t nvc = 0;
        xrEnumerateViewConfigurationViews(s.instance, s.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &nvc, nullptr);
        std::vector<XrViewConfigurationView> vcv(nvc, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
        xrEnumerateViewConfigurationViews(s.instance, s.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, nvc, &nvc, vcv.data());
        if (nvc > 0 && vcv[0].recommendedImageRectWidth > 0) s.recW = (float)vcv[0].recommendedImageRectWidth;
        if (nvc > 0 && vcv[0].recommendedImageRectHeight > 0) s.recH = (float)vcv[0].recommendedImageRectHeight;
        LOG("Display: %.0f px por olho (recomendado)", s.recW);
    }

    if (s.hasRefresh) {
        xrGetInstanceProcAddr(s.instance, "xrRequestDisplayRefreshRateFB", (PFN_xrVoidFunction*)&s.requestRate);
        xrGetInstanceProcAddr(s.instance, "xrGetDisplayRefreshRateFB", (PFN_xrVoidFunction*)&s.getRate);
    }
    PFN_xrGetOpenGLESGraphicsRequirementsKHR getReq = nullptr;
    XR(xrGetInstanceProcAddr(s.instance, "xrGetOpenGLESGraphicsRequirementsKHR", (PFN_xrVoidFunction*)&getReq));
    XrGraphicsRequirementsOpenGLESKHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
    XR(getReq(s.instance, s.system, &req));

    if (!initEgl(s) || !initGl(s)) { LOG("Falha ao iniciar EGL/GL"); return false; }

    XrGraphicsBindingOpenGLESAndroidKHR gb{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
    gb.display = s.display;
    gb.config = s.config;
    gb.context = s.context;
    XrSessionCreateInfo sc{XR_TYPE_SESSION_CREATE_INFO};
    sc.next = &gb;
    sc.systemId = s.system;
    XR(xrCreateSession(s.instance, &sc, &s.session));
    if (s.hasRefresh) {
        PFN_xrEnumerateDisplayRefreshRatesFB enumRates = nullptr;
        xrGetInstanceProcAddr(s.instance, "xrEnumerateDisplayRefreshRatesFB", (PFN_xrVoidFunction*)&enumRates);
        uint32_t nr = 0;
        if (enumRates && XR_SUCCEEDED(enumRates(s.session, 0, &nr, nullptr)) && nr > 0) {
            s.rates.resize(nr);
            enumRates(s.session, nr, &nr, s.rates.data());
            s.rates.resize(nr);
        }
        std::string rl;
        for (float r : s.rates) { char t[16]; snprintf(t, sizeof(t), " %.0f", r); rl += t; }
        LOG("Taxas de atualizacao do display:%s", rl.c_str());
    }

    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;  // recentralize com o botao Pico
    rs.poseInReferenceSpace.orientation.w = 1.f;
    XR(xrCreateReferenceSpace(s.session, &rs, &s.space));

    // Swapchain unico 7680x2160: metade esquerda = olho esquerdo, metade direita = olho direito.
    uint32_t nf = 0;
    xrEnumerateSwapchainFormats(s.session, 0, &nf, nullptr);
    std::vector<int64_t> formats(nf);
    xrEnumerateSwapchainFormats(s.session, nf, &nf, formats.data());
    int64_t fmt = GL_RGBA8;
    for (int64_t f : formats)
        if (f == GL_SRGB8_ALPHA8) { fmt = f; s.srgbSwapchain = true; break; }

    XrSwapchainCreateInfo swc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    swc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
    swc.format = fmt;
    swc.sampleCount = 1;
    swc.width = kW;
    swc.height = kH;
    swc.faceCount = 1;
    swc.arraySize = 1;
    swc.mipCount = 1;
    XR(xrCreateSwapchain(s.session, &swc, &s.swapchain));

    uint32_t ni = 0;
    xrEnumerateSwapchainImages(s.swapchain, 0, &ni, nullptr);
    s.images.assign(ni, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    XR(xrEnumerateSwapchainImages(s.swapchain, ni, &ni, (XrSwapchainImageBaseHeader*)s.images.data()));
    s.fbos.resize(ni);
    glGenFramebuffers(ni, s.fbos.data());
    for (uint32_t i = 0; i < ni; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, s.fbos[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.images[i].image, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // Fundo: swapchain minusculo (64x64 por olho) preenchido com a cor escolhida.
    XrSwapchainCreateInfo bgc = swc;
    bgc.width = 128;
    bgc.height = 64;
    XR(xrCreateSwapchain(s.session, &bgc, &s.bgSwapchain));
    uint32_t nb = 0;
    xrEnumerateSwapchainImages(s.bgSwapchain, 0, &nb, nullptr);
    s.bgImages.assign(nb, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(s.bgSwapchain, nb, &nb, (XrSwapchainImageBaseHeader*)s.bgImages.data());
    glGenFramebuffers(1, &s.bgFbo);

    auto makeSc = [&](App::Sc& sc, int w, int h) {
        XrSwapchainCreateInfo ci2 = swc;
        ci2.width = w;
        ci2.height = h;
        if (XR_FAILED(xrCreateSwapchain(s.session, &ci2, &sc.sc))) return false;
        uint32_t n = 0;
        xrEnumerateSwapchainImages(sc.sc, 0, &n, nullptr);
        std::vector<XrSwapchainImageOpenGLESKHR> imgs(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
        xrEnumerateSwapchainImages(sc.sc, n, &n, (XrSwapchainImageBaseHeader*)imgs.data());
        sc.fbos.resize(n);
        glGenFramebuffers(n, sc.fbos.data());
        for (uint32_t i = 0; i < n; ++i) {
            glBindFramebuffer(GL_FRAMEBUFFER, sc.fbos[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, imgs[i].image, 0);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        sc.w = w;
        sc.h = h;
        return true;
    };
    makeSc(s.ambSc, 512, 288);
    makeSc(s.barSc, 1600, 160);
    makeSc(s.uiSc, 1600, 1000);
    makeSc(s.subSc, 1920, 1080);
    makeSc(s.hudSc, 1400, 300);
    if (!s.hasEquirect2) makeSc(s.vrSc, 2 * (int)s.recW, (int)s.recH);  // VR desenhado aqui (sem a camada esferica)

    // Acoes dos controles.
    XrActionSetCreateInfo asci{XR_TYPE_ACTION_SET_CREATE_INFO};
    strcpy(asci.actionSetName, "tela");
    strcpy(asci.localizedActionSetName, "Tela");
    XR(xrCreateActionSet(s.instance, &asci, &s.actionSet));
    auto mkAction = [&](const char* name, XrActionType type, XrAction* out) {
        XrActionCreateInfo ac{XR_TYPE_ACTION_CREATE_INFO};
        ac.actionType = type;
        strcpy(ac.actionName, name);
        strcpy(ac.localizedActionName, name);
        return xrCreateAction(s.actionSet, &ac, out);
    };
    mkAction("stick_r", XR_ACTION_TYPE_VECTOR2F_INPUT, &s.actStickR);
    mkAction("stick_l", XR_ACTION_TYPE_VECTOR2F_INPUT, &s.actStickL);
    mkAction("botao_a", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actA);
    mkAction("botao_b", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actB);
    mkAction("botao_x", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actX);
    mkAction("botao_y", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actY);
    mkAction("menu", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actMenu);
    mkAction("grip", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actGrip);
    auto path = [&](const char* str) { XrPath p = XR_NULL_PATH; xrStringToPath(s.instance, str, &p); return p; };
    const XrActionSuggestedBinding binds[] = {
        {s.actStickR, path("/user/hand/right/input/thumbstick")},
        {s.actStickL, path("/user/hand/left/input/thumbstick")},
        {s.actA, path("/user/hand/right/input/a/click")},
        {s.actB, path("/user/hand/right/input/b/click")},
        {s.actX, path("/user/hand/left/input/x/click")},
        {s.actY, path("/user/hand/left/input/y/click")},
        {s.actMenu, path("/user/hand/right/input/thumbstick/click")},
        {s.actMenu, path("/user/hand/left/input/thumbstick/click")},
        {s.actGrip, path("/user/hand/right/input/squeeze/value")},
        {s.actGrip, path("/user/hand/left/input/squeeze/value")},
    };
    const uint32_t nBinds = sizeof(binds) / sizeof(binds[0]);
    for (const char* prof : {"/interaction_profiles/bytedance/pico4_controller",
                             "/interaction_profiles/oculus/touch_controller"}) {
        XrInteractionProfileSuggestedBinding sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        sb.interactionProfile = path(prof);
        sb.suggestedBindings = binds;
        sb.countSuggestedBindings = nBinds;
        XrResult r = xrSuggestInteractionProfileBindings(s.instance, &sb);
        if (XR_FAILED(r)) {  // runtime sem o grip nesse perfil: segue sem ele (os outros botoes continuam)
            sb.countSuggestedBindings = nBinds - 2;
            r = xrSuggestInteractionProfileBindings(s.instance, &sb);
        }
        LOG("Bindings %s: %d", prof, r);
    }
    XrSessionActionSetsAttachInfo at{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    at.countActionSets = 1;
    at.actionSets = &s.actionSet;
    XR(xrAttachSessionActionSets(s.session, &at));

    LOG("OpenXR pronto, swapchain %dx%d %s", kW, kH, s.srgbSwapchain ? "sRGB" : "RGBA8");
    return true;
}

static void pollXrEvents(App& s) {
    XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
    while (xrPollEvent(s.instance, &ev) == XR_SUCCESS) {
        if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
            auto* e = (XrEventDataSessionStateChanged*)&ev;
            switch (e->state) {
                case XR_SESSION_STATE_READY: {
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    if (XR_SUCCEEDED(xrBeginSession(s.session, &bi))) s.sessionRunning = true;
                    break;
                }
                case XR_SESSION_STATE_STOPPING:
                    xrEndSession(s.session);
                    s.sessionRunning = false;
                    break;
                case XR_SESSION_STATE_EXITING:
                case XR_SESSION_STATE_LOSS_PENDING:
                    s.exitRequested = true;
                    break;
                default:
                    break;
            }
        } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
            s.exitRequested = true;
        }
        ev = {XR_TYPE_EVENT_DATA_BUFFER};
    }
}

// Pega o frame decodificado mais recente e liga a textura externa (zero copia).
static bool updateVideoTexture(App& s) {
    s.reader = s.dec->reader();
    if (!s.reader) return false;
    AImage* img = nullptr;
    if (AImageReader_acquireLatestImage(s.reader, &img) != AMEDIA_OK || !img) return false;
    AHardwareBuffer* hb = nullptr;
    AImage_getHardwareBuffer(img, &hb);
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(hb, &desc);
    const int vw = s.dec->width(), vh = s.dec->height();
    AImageCropRect crop{0, 0, vw, vh};
    AImage_getCropRect(img, &crop);
    int cw = crop.right > 0 ? crop.right : vw, ch = crop.bottom > 0 ? crop.bottom : vh;
    cw = cw < vw ? cw : vw;
    ch = ch < vh ? ch : vh;
    if (vw != s.vidW || vh != s.vidH) LOG("Stream agora em %dx%d", vw, vh);
    s.vidW = vw;
    s.vidH = vh;
    s.scaleU = desc.width > 0 ? (float)cw / desc.width : 1.f;
    s.scaleV = desc.height > 0 ? (float)ch / desc.height : 1.f;
    static bool logged = false;
    if (!logged) { LOG("Buffer decodificado %ux%u, area util %dx%d", desc.width, desc.height, cw, ch); logged = true; }
    EGLClientBuffer cb = pGetNativeClientBuffer(hb);
    const EGLint attr[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    EGLImageKHR ei = pCreateImage(s.display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, cb, attr);
    if (ei == EGL_NO_IMAGE_KHR) { AImage_delete(img); return false; }
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, s.extTex);
    pImageTargetTexture(GL_TEXTURE_EXTERNAL_OES, (GLeglImageOES)ei);
    if (s.curEglImage != EGL_NO_IMAGE_KHR) pDestroyImage(s.display, s.curEglImage);
    if (s.curImage) AImage_delete(s.curImage);
    s.curImage = img;
    s.curEglImage = ei;
    return true;
}

// Quantos pixels do display a tela ocupa; renderiza nesse tamanho (pre-filtrado) para o compositor
// do Pico nao precisar reduzir muito a imagem (que e o que gera o serrilhado em textos e linhas).
// Geometria de cada olho no stream: pixels reais (pw x ph) e proporcao de exibicao. O stream do NVENC e
// sempre lado a lado (ou 2D); o video original de um arquivo pode vir em cima/embaixo e/ou comprimido (Half).
struct EyeGeo { int pw = 1, ph = 1; float dw = 1, dh = 1; bool mono = false, ou = false; float aspect() const { return dw / dh; } };
static EyeGeo eyeGeo(const App& s) {
    EyeGeo g;
    const uint8_t f = (s.dec && s.dec->format() != 0xff) ? s.dec->format() : 0;
    g.mono = s.dec && s.dec->mono();
    g.ou = !g.mono && (f & proto::FLAG_OU);
    g.pw = std::max(1, (g.mono || g.ou) ? s.vidW : s.vidW / 2);
    g.ph = std::max(1, g.ou ? s.vidH / 2 : s.vidH);
    g.dw = (float)g.pw;
    g.dh = (float)g.ph;
    if (f & proto::FLAG_HALF) { if (g.ou) g.dh *= 2.f; else if (!g.mono) g.dw *= 2.f; }
    return g;
}

static void aaTarget(App& s, int& ow, int& oh) {
    const EyeGeo g = eyeGeo(s);
    const int maxW = g.mono ? kW : kW / 2;
    const int eyeW = std::min(maxW, (int)g.dw) & ~1;
    ow = eyeW;
    oh = std::min(kH, (int)lrintf(eyeW / g.aspect())) & ~1;
    if (vrMode(s)) {  // VR: os pixels do olho como vieram (a esfera estica sozinha), sem ampliacao
        ow = std::min(maxW, g.pw) & ~1;
        oh = std::min(kH, g.ph) & ~1;
        return;
    }
    if (eyeW <= 0) return;
    const float ppt = s.recW / std::max(s.tanSpan, 0.5f);
    const int need = (int)(ppt * s.set.width / std::max(s.set.distance, 0.3f));  // pixels do display que a tela ocupa
    int w = eyeW;
    // so para streams abaixo de 5120x1440 (olho com menos de 1440 linhas): em 5120x1440 e acima nao vale o custo
    if (s.set.sharp > 0.01f && g.dh < 1440.f && need > eyeW + eyeW / 10) {
        // Upscaling (so com a Nitidez ligada): o stream tem bem menos pixels que o display mostra -> amplia aqui
        // com bicubico (Catmull-Rom), mais nitido que o bilinear do compositor, e a nitidez atua no tamanho final.
        // Limitado a 1,5x para nao pesar na GPU do Pico.
        w = std::min(maxW, std::min(need, eyeW * 3 / 2));
    }
    w &= ~1;
    ow = w;
    oh = std::min(kH, std::max(2, (int)lrintf((float)w / g.aspect()))) & ~1;
}

static void renderToSwapchain(App& s) {
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(s.swapchain, &ai, &idx))) return;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(s.swapchain, &wi);

    int ow, oh;
    aaTarget(s, ow, oh);
    const bool monoNow = s.dec->mono();
    const EyeGeo g = eyeGeo(s);
    s.outEyeW = ow;
    s.outH = oh;
    const int fullW = monoNow ? ow : ow * 2;
    // Nitidez: sem ampliacao vai na mesma passada (barato); so com ampliacao usa a 2a passada no tamanho final.
    const float kRed = std::max((float)g.pw / std::max(1, ow), (float)g.ph / std::max(1, oh));
    const bool upscaling = kRed < 0.99f;
    const bool sharpOn = s.set.sharp > 0.01f && s.sharpProg && upscaling;
    if (sharpOn && (fullW > s.midW || oh > s.midH)) {
        if (!s.midTex) { glGenTextures(1, &s.midTex); glGenFramebuffers(1, &s.midFbo); }
        s.midW = std::max(s.midW, fullW);
        s.midH = std::max(s.midH, oh);
        glBindTexture(GL_TEXTURE_2D, s.midTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, s.midW, s.midH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, s.midFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.midTex, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, sharpOn ? s.midFbo : s.fbos[idx]);
    glViewport(0, 0, fullW, oh);  // usa so o canto do swapchain do tamanho necessario
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(s.program);
    glUniform1i(s.locLinearize, (s.srgbSwapchain && !sharpOn) ? 1 : 0);
    glUniform1i(s.locFlip, kFlipVertical ? 1 : 0);
    glUniform2f(s.locScale, s.scaleU, s.scaleV);
    const bool vr = vrMode(s) != 0;
    float er[4] = {0.f, 0.f, 1.f, 1.f};  // VR: a imagem inteira (sem barras nem borda suave)
    if (!vr) effRect(s, er);
    glUniform4f(s.locVidRect, er[0], er[1], er[2], er[3]);
    glUniform1i(s.locVidMono, s.dec->mono() ? 1 : 0);
    glUniform1i(s.locVidAmb, (!vr && bgAmbient(s.set.bg) && s.ambValid) ? 1 : 0);
    // Stream do NVENC: brilho/contraste/saturacao/gama/nitidez/desfoque da borda ja vem aplicados pelo PC.
    // Video original do arquivo (passthrough): o PC nao toca no video, entao aplica aqui.
    const bool fileStream = s.dec->format() != 0xff && (s.dec->format() & proto::FLAG_FILE);
    if (fileStream) glUniform3f(s.locVidPic, s.set.bright, s.set.contrast, s.set.sat);
    else glUniform3f(s.locVidPic, 0.f, 1.f, 1.f);
    glUniform1i(s.locVidFeatherBlur, fileStream ? 1 : 0);
    glUniform1f(s.locVidGamma, fileStream ? s.set.gamma : 1.f);
    glUniform1f(s.locVidK, std::max((float)g.pw / std::max(1, ow), (float)g.ph / std::max(1, oh)));
    glUniform1i(s.locVidOu, g.ou ? 1 : 0);
    glUniform1f(s.locVidFeather, vr ? 0.f : s.set.feather * 0.06f);
    glUniform1f(s.locVidSharp1, (fileStream && !upscaling && s.set.sharp > 0.01f) ? s.set.sharp : 0.f);
    glUniform1f(s.locVidEyeAspect, g.aspect());
    glUniform2f(s.locVidTexel, s.scaleU / std::max(1, s.vidW), s.scaleV / std::max(1, s.vidH));
    glUniform1i(s.locVidEyeClamp, monoNow ? 0 : 1);
    glUniform2f(s.locVidUvMax, s.scaleU, s.scaleV);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, s.extTex);
    glBindVertexArray(s.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    if (sharpOn) {
        glBindFramebuffer(GL_FRAMEBUFFER, s.fbos[idx]);
        glViewport(0, 0, fullW, oh);
        glUseProgram(s.sharpProg);
        glUniform1f(s.locShSharp, s.set.sharp);
        glUniform1i(s.locShEyeW, ow);
        glUniform1i(s.locShMono, monoNow ? 1 : 0);
        glUniform1i(s.locShLin, s.srgbSwapchain ? 1 : 0);
        glUniform2i(s.locShSize, fullW, oh);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, s.midTex);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(s.swapchain, &ri);
    s.hasContent = true;
}

static float clampf(float v, float a, float b);
static void loadSettings(App& s) {
    FILE* f = fopen(s.settingsPath.c_str(), "r");
    if (!f) return;
    Settings t;
    int n = fscanf(f, "%f %f %f %d %f %f %f %f %f %d %f %f %f %f %f %d", &t.width, &t.distance, &t.curve, &t.bg, &t.bright, &t.contrast,
                   &t.sat, &t.aa, &t.gamma, &t.hud, &t.boost, &t.cmpColor, &t.barCrop, &t.sharp, &t.feather, &t.refresh);
    if (n < 16 || t.refresh < 0 || t.refresh > 240) t.refresh = 0;
    if (n < 10) t.hud = 0;
    if (n < 11) t.boost = 0.5f;
    if (n < 12) t.cmpColor = 0.5f;
    if (n < 13) t.barCrop = 0.f;
    if (n < 14) t.sharp = 0.25f;
    if (n < 15) t.feather = 0.f;
    t.feather = clampf(t.feather, 0.f, 1.f);
    t.sharp = clampf(t.sharp, 0.f, 1.f);
    t.barCrop = clampf(t.barCrop, 0.f, 0.25f);
    t.boost = clampf(t.boost, 0.f, 1.f);
    t.cmpColor = clampf(t.cmpColor, 0.f, 1.f);
    if (n == 8) t.aa = t.aa <= 0.f ? 0.f : (t.aa < 1.5f ? 0.5f : 1.f);  // formato antigo (0/1/2)
    if (n < 8) t.aa = 0.5f;
    if (n < 9) t.gamma = 1.f;
    t.aa = clampf(t.aa, 0.f, 1.f);
    t.gamma = clampf(t.gamma, 0.6f, 1.6f);
    if (n >= 4 && (t.bg == 5 || t.bg == 10)) t.bg = kBgAmbient;  // globo (versoes anteriores) -> extensao ambiente
    if (n >= 4 && (t.bg == 6 || t.bg == 11)) t.bg = kBgAmbCmp;
    if (n >= 4 && !bgAllowed(t.bg)) t.bg = 0;
    if (n >= 4) {
        if (n < 7) { t.bright = 0.f; t.contrast = 1.f; t.sat = 1.f; }
        s.set = t;
    }
    fclose(f);
}

static void saveSettings(App& s) {
    FILE* f = fopen(s.settingsPath.c_str(), "w");
    if (!f) return;
    fprintf(f, "%f %f %f %d %f %f %f %f %f %d %f %f %f %f %f %d\n", s.set.width, s.set.distance, s.set.curve, s.set.bg, s.set.bright,
            s.set.contrast, s.set.sat, s.set.aa, s.set.gamma, s.set.hud, s.set.boost, s.set.cmpColor, s.set.barCrop, s.set.sharp, s.set.feather,
            s.set.refresh);
    fclose(f);
}

static float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }

static double nowS() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static GLuint acquireSc(App::Sc& sc) {
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(sc.sc, &ai, &idx))) return 0;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(sc.sc, &wi);
    return sc.fbos[idx];
}

static void releaseSc(App::Sc& sc) {
    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(sc.sc, &ri);
}

// ---------------------------------------------------------------- Wi-Fi (JNI)

static bool jniOk(JNIEnv* env) {
    if (env->ExceptionCheck()) { env->ExceptionClear(); return false; }
    return true;
}

// Liga o modo de baixa latencia do Wi-Fi (Android 10+): o radio nao entra em economia de energia
// entre pacotes, o que evita picos de atraso de 10-100 ms.
static void wifiInit(App& s) {
    JNIEnv* env = s.env;
    jobject act = s.app->activity->clazz;
    jclass actCls = env->GetObjectClass(act);
    jmethodID gss = env->GetMethodID(actCls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;");
    jstring name = env->NewStringUTF("wifi");
    jobject wm = env->CallObjectMethod(act, gss, name);
    env->DeleteLocalRef(name);
    if (!jniOk(env) || !wm) { LOG("Wi-Fi: WifiManager indisponivel"); return; }
    s.wifiMgr = env->NewGlobalRef(wm);
    jclass wmCls = env->GetObjectClass(wm);
    jmethodID cwl = env->GetMethodID(wmCls, "createWifiLock", "(ILjava/lang/String;)Landroid/net/wifi/WifiManager$WifiLock;");
    jstring tag = env->NewStringUTF("Depth3D");
    jobject lock = nullptr;
    if (jniOk(env) && cwl) {
        lock = env->CallObjectMethod(wm, cwl, 4 /* WIFI_MODE_FULL_LOW_LATENCY */, tag);
        if (!jniOk(env) || !lock) lock = env->CallObjectMethod(wm, cwl, 3 /* WIFI_MODE_FULL_HIGH_PERF */, tag);
        else s.lowLatencyWifi = true;
        if (!jniOk(env)) lock = nullptr;
    }
    env->DeleteLocalRef(tag);
    if (lock) {
        jclass lc = env->GetObjectClass(lock);
        jmethodID acq = env->GetMethodID(lc, "acquire", "()V");
        env->CallVoidMethod(lock, acq);
        if (jniOk(env)) s.wifiLock = env->NewGlobalRef(lock);
        else s.lowLatencyWifi = false;
    }
    LOG("Wi-Fi: modo %s", s.wifiLock ? (s.lowLatencyWifi ? "baixa latencia" : "alto desempenho") : "normal");
}

static void wifiPoll(App& s) {
    if (!s.wifiMgr) return;
    JNIEnv* env = s.env;
    jclass wmCls = env->GetObjectClass(s.wifiMgr);
    jmethodID gci = env->GetMethodID(wmCls, "getConnectionInfo", "()Landroid/net/wifi/WifiInfo;");
    jobject info = jniOk(env) && gci ? env->CallObjectMethod(s.wifiMgr, gci) : nullptr;
    if (!jniOk(env) || !info) return;
    jclass ic = env->GetObjectClass(info);
    auto geti = [&](const char* m) {
        jmethodID id = env->GetMethodID(ic, m, "()I");
        int v = (jniOk(env) && id) ? env->CallIntMethod(info, id) : 0;
        return jniOk(env) ? v : 0;
    };
    s.wifiLink = geti("getLinkSpeed");
    s.wifiRssi = geti("getRssi");
    s.wifiFreq = geti("getFrequency");
    env->DeleteLocalRef(info);
    if (s.rx) s.rx->setWifi(s.wifiLink, s.wifiRssi, s.wifiFreq);
}

static void wifiRelease(App& s) {
    JNIEnv* env = s.env;
    if (s.wifiLock) {
        jclass lc = env->GetObjectClass(s.wifiLock);
        jmethodID rel = env->GetMethodID(lc, "release", "()V");
        env->CallVoidMethod(s.wifiLock, rel);
        jniOk(env);
        env->DeleteGlobalRef(s.wifiLock);
        s.wifiLock = nullptr;
    }
    if (s.wifiMgr) { env->DeleteGlobalRef(s.wifiMgr); s.wifiMgr = nullptr; }
}

// ---------------------------------------------------------------- sobreposicao de estatisticas

static void renderHud(App& s) {
    if (!s.set.hud || !s.rx) return;
    const double now = nowS();
    if (now - s.lastHud < 1.0) return;
    s.lastHud = now;
    const proto::ClientStats st = s.rx->lastStats();
    GLuint fbo = acquireSc(s.hudSc);
    if (!fbo) return;
    Ui& ui = s.ui;
    const int W = s.hudSc.w, H = s.hudSc.h;
    ui.begin(fbo, W, H, s.srgbSwapchain);
    ui.rect(0, 0, W, H, 0x0B0D11C8);
    const float mbps = st.rxBytes * 8.f / 0.5f / 1e6f;
    const uint32_t total = st.rxPackets + st.lostPackets;
    const float loss = total ? 100.f * st.lostPackets / total : 0.f;
    char l[4][200];
    snprintf(l[0], sizeof(l[0]), "Rede  %.0f Mbps  ·  perda %.2f%%  ·  FEC %u  ·  reenvios %u  ·  RTT %.1f ms  ·  jitter %.1f ms",
             mbps, loss, st.fecRecovered, st.retransRecv, st.rttMs, st.jitterMs);
    snprintf(l[1], sizeof(l[1]), "Latência %.0f ms (decodificação %.1f ms)  ·  frames perdidos %u  ·  congelado %u ms",
             st.latencyMs, st.decodeMs, st.framesLost, st.freezeMs);
    snprintf(l[2], sizeof(l[2]), "Wi-Fi %d Mbps  ·  %d dBm  ·  %.1f GHz  ·  modo %s", s.wifiLink, s.wifiRssi, s.wifiFreq / 1000.f,
             s.wifiLock ? (s.lowLatencyWifi ? "baixa latência" : "alto desempenho") : "normal");
    std::string srv = s.rx->serverStats();
    snprintf(l[3], sizeof(l[3]), "PC  %s", srv.empty() ? "aguardando..." : srv.c_str());
    const uint32_t colors[4] = {loss > 1.f ? 0xFF9A6AFFu : 0xFFFFFFFFu, st.framesLost ? 0xFF9A6AFFu : 0xFFFFFFFFu,
                                (s.wifiRssi < -70 && s.wifiRssi != 0) ? 0xFF9A6AFFu : 0xFFFFFFFFu, 0xC8CCD6FFu};
    for (int i = 0; i < 4; ++i) ui.text(28, 60 + i * 66, l[i], 34, colors[i], W - 56);
    ui.end();
    releaseSc(s.hudSc);
}

// ---------------------------------------------------------------- legendas

static void freeSubRects(App& s) {
    for (auto& r : s.subRects) glDeleteTextures(1, &r.tex);
    s.subRects.clear();
}

static void pollSubtitle(App& s) {
    uint32_t id;
    std::string blob;
    if (!s.rx || !s.rx->takeSubtitle(id, blob) || blob.size() < sizeof(proto::SubHeader)) return;
    proto::SubHeader h;
    memcpy(&h, blob.data(), sizeof(h));
    freeSubRects(s);
    s.subLines.clear();
    if (h.type == proto::SUB_TEXT) {
        std::string t = blob.substr(sizeof(h));
        size_t st = 0;
        for (;;) {
            size_t k = t.find('\n', st);
            std::string line = t.substr(st, k == std::string::npos ? std::string::npos : k - st);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) s.subLines.push_back(line);
            if (k == std::string::npos) break;
            st = k + 1;
        }
    } else if (h.type == proto::SUB_BITMAP) {
        size_t off = sizeof(h);
        for (int r = 0; r < h.rects; ++r) {
            if (off + 12 + 1024 > blob.size()) break;
            uint16_t v[6];
            memcpy(v, blob.data() + off, 12);
            off += 12;
            const uint8_t* pal = (const uint8_t*)blob.data() + off;
            off += 1024;
            const int pw = v[4], ph = v[5];
            if (off + (size_t)pw * ph > blob.size()) break;
            std::vector<uint8_t> rgba((size_t)pw * ph * 4);
            const uint8_t* idx = (const uint8_t*)blob.data() + off;
            for (size_t i = 0; i < (size_t)pw * ph; ++i) memcpy(&rgba[i * 4], pal + idx[i] * 4, 4);
            off += (size_t)pw * ph;
            GLuint tex;
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, pw, ph, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            s.subRects.push_back({v[0] / 65535.f, v[1] / 65535.f, v[2] / 65535.f, v[3] / 65535.f, tex});
        }
    }
    s.subDirty = true;
}

// Desenha a legenda em um quadro do tamanho da tela (1920x1080), alinhado a area util do video.
static void renderSubtitle(App& s) {
    if (!s.subDirty) return;
    s.subDirty = false;
    s.subVisible = !s.subRects.empty() || !s.subLines.empty();
    if (!s.subVisible) return;
    GLuint fbo = acquireSc(s.subSc);
    if (!fbo) return;
    Ui& ui = s.ui;
    const float W = (float)s.subSc.w, H = (float)s.subSc.h;
    ui.begin(fbo, (int)W, (int)H, s.srgbSwapchain);
    const float cx0 = s.contentRect[0] * W, cy0 = s.contentRect[1] * H;
    const float cw = (s.contentRect[2] - s.contentRect[0]) * W, ch = (s.contentRect[3] - s.contentRect[1]) * H;
    for (auto& r : s.subRects) ui.image(r.tex, cx0 + r.x * cw, cy0 + r.y * ch, r.w * cw, r.h * ch);
    if (!s.subLines.empty()) {
        // quebra linhas longas e desenha com contorno preto
        const float size = 54, maxW = W * 0.86f, lh = size * 1.25f;
        std::vector<std::string> lines;
        for (auto& l : s.subLines) {
            if (ui.textWidth(l, size) <= maxW) { lines.push_back(l); continue; }
            std::string cur, word;
            std::stringstream ws(l);
            while (ws >> word) {
                std::string tryLine = cur.empty() ? word : cur + " " + word;
                if (!cur.empty() && ui.textWidth(tryLine, size) > maxW) { lines.push_back(cur); cur = word; }
                else cur = tryLine;
            }
            if (!cur.empty()) lines.push_back(cur);
        }
        const float bottom = std::min(cy0 + ch, H) - H * 0.07f;
        for (size_t i = 0; i < lines.size(); ++i) {
            const float y = bottom - (lines.size() - 1 - i) * lh;
            const float x = (W - ui.textWidth(lines[i], size)) * 0.5f;
            for (int dy = -3; dy <= 3; dy += 3)
                for (int dx = -3; dx <= 3; dx += 3)
                    if (dx || dy) ui.text(x + dx, y + dy, lines[i], size, 0x000000E0);
            ui.text(x, y, lines[i], size, 0xFFFFFFFF);
        }
    }
    ui.end();
    releaseSc(s.subSc);
}

// ---------------------------------------------------------------- navegador de arquivos

static int inputMode(App& s) {
    if (!s.rx) return 0;
    const auto st = s.rx->status();
    if (st.flags & proto::ST_INPUT_SBS) return (st.flags & proto::ST_INPUT_FULL) ? 4 : 1;
    return (st.flags & proto::ST_INPUT_OU) ? 2 : (st.flags & proto::ST_INPUT_GAME) ? 3 : 0;
}

static const char* kInputNames[5] = {"Fonte: 2D (a IA converte para 3D)", "Fonte: Half SBS (lado a lado comprimido)",
                                     "Fonte: já em 3D em cima/embaixo", "Fonte: jogo (depth do ReShade)",
                                     "Fonte: Full SBS (lado a lado completo)"};
// Ordem no menu: 2D -> Full SBS -> Half SBS -> cima/embaixo -> jogo
static int nextInputMode(int m) { static const int nx[5] = {4, 2, 3, 0, 1}; return nx[m < 0 || m > 4 ? 0 : m]; }

static std::string inputLabel(App& s) {
    const int m = inputMode(s);
    std::string l = kInputNames[m];
    if (m == 3) l += (s.rx && (s.rx->status().flags & proto::ST_GAME_LIVE)) ? "  ·  conectado" : "  ·  aguardando o jogo";
    return l;
}

static void requestList(App& s, const std::string& path, int restoreSel) {
    auto& b = s.br;
    b.path = path;
    b.loading = true;
    b.error.clear();
    b.items.clear();
    b.pendingSel = restoreSel;
    b.reqId++;
    b.reqT = nowS();
    b.dirty = true;
    if (s.rx) s.rx->sendCommand(proto::CMD_LIST, (int32_t)b.reqId, path);
}

static void pollBrowser(App& s) {
    auto& b = s.br;
    uint32_t id;
    std::string text;
    if (s.rx && s.rx->takeListing(id, text) && id == b.reqId) {
        b.items.clear();
        std::stringstream ss(text);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.size() < 2 || line[1] != '|') continue;
            std::vector<std::string> f;
            size_t st = 2;
            for (;;) {
                size_t k = line.find('|', st);
                f.push_back(line.substr(st, k == std::string::npos ? std::string::npos : k - st));
                if (k == std::string::npos) break;
                st = k + 1;
            }
            const char t = line[0];
            if (t == 'A') b.items.push_back({'A', f[0], "", 0});
            else if (t == 'R') b.items.push_back({'R', f[0], "", 0});
            else if (t == 'D' && f.size() >= 2) b.items.push_back({'D', f[0], f[1], 0});
            else if (t == 'F' && f.size() >= 2) b.items.push_back({'F', f[0], f[0], strtoull(f[1].c_str(), nullptr, 10)});
            else if (t == 'E') b.error = f[0];
        }
        if (b.path.empty()) {
            b.items.insert(b.items.begin() + std::min<size_t>(1, b.items.size()), {'S', "Ajustes de imagem", "", 0});
            if (s.lastPlayer) b.items.insert(b.items.begin() + std::min<size_t>(2, b.items.size()), {'L', "Legendas", "", 0});
            b.items.insert(b.items.begin() + std::min<size_t>(s.lastPlayer ? 3 : 2, b.items.size()),
                           {'H', s.set.hud ? "Estatísticas: ligadas" : "Estatísticas: desligadas", "", 0});
            if (!s.lastPlayer) b.items.insert(b.items.begin() + std::min<size_t>(3, b.items.size()), {'I', inputLabel(s), "", 0});
            for (size_t i = 0; i < b.items.size(); ++i)
                if (b.items[i].type == 'S') {
                    b.items.insert(b.items.begin() + i + 1, {'G', "Ajustes 3D e stream", "", 0});
                    b.items.insert(b.items.begin() + i + 2, {'V', "Resolução e fps", "", 0});
                    break;
                }
        }
        b.loading = false;
        b.sel = b.items.empty() ? 0 : std::min(std::max(b.pendingSel, 0), (int)b.items.size() - 1);
        b.dirty = true;
    }
    // Lista de faixas de legenda
    if (s.rx && b.subs && s.rx->takeSubTracks(id, text) && id == b.subReq) {
        b.items.clear();
        std::stringstream ss(text);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.rfind("C|", 0) == 0) b.subCurrent = atoi(line.c_str() + 2);
            else if (line.rfind("T|", 0) == 0) {
                size_t k = line.find('|', 2);
                if (k == std::string::npos) continue;
                b.items.push_back({'T', line.substr(k + 1), line.substr(2, k - 2), 0});
            }
        }
        b.loading = false;
        b.sel = 0;
        for (size_t i = 0; i < b.items.size(); ++i)
            if (atoi(b.items[i].key.c_str()) == b.subCurrent) b.sel = (int)i;
        b.dirty = true;
    }
    if (b.open && b.subs && b.loading && nowS() - b.reqT > 1.5 && s.rx) {
        b.reqT = nowS();
        s.rx->sendCommand(proto::CMD_SUB_LIST, (int32_t)b.subReq);
    }
    if (b.open && !b.subs && b.loading && nowS() - b.reqT > 1.5 && s.rx) {  // UDP perdido: pede de novo
        b.reqT = nowS();
        s.rx->sendCommand(proto::CMD_LIST, (int32_t)b.reqId, b.path);
    }
}

// ---------------------------------------------------------------- ajustes 3D e stream (no servidor)

static void sendCfg(App& s) {
    if (!s.rx || !s.cfgValid) return;
    s.rx->sendCommand(proto::CMD_SET_CFG, 0, std::string((const char*)&s.cfg, sizeof(s.cfg)));
    s.cfgLocalT = nowS();
}

// Valores atuais do servidor. Logo depois de uma mudanca feita aqui, ignora o eco antigo por 1,5 s.
static void pollCfg(App& s) {
    proto::StreamCfg c;
    uint32_t seq;
    if (!s.rx || !s.rx->cfg(c, seq) || seq == s.cfgSeq) return;
    s.cfgSeq = seq;
    const int oldProj = s.cfgValid ? s.cfg.projOn : 0;
    if (!s.cfgValid || nowS() - s.cfgLocalT > 1.5) s.cfg = c;
    s.cfg.curMbps = c.curMbps;  // estes so o servidor sabe: sempre atualizados
    s.cfg.projOn = c.projOn;
    s.cfg.layoutOn = c.layoutOn;
    if (oldProj != c.projOn) s.picDirty = true;  // tela plana <-> VR: redesenha no novo formato
    s.cfgValid = true;
    if (s.br.open && s.br.s3d) s.br.dirty = true;
}

static constexpr int kS3dRows = 10;  // 9 ajustes + restaurar
static const char* kProjNames[4] = {"Automática", "Tela plana", "VR180", "VR360"};
static const char* kProjOnNames[3] = {"tela plana", "VR180", "VR360"};
static const char* kLayoutNames[6] = {"Automático", "2D", "Full SBS", "Half SBS", "Cima/embaixo", "Cima/embaixo comprimido"};
static void s3dInput(App& s, float rx, float ry, bool aEdge, bool bEdge, float dt) {
    auto& b = s.br;
    if (bEdge) { b.s3d = false; b.dirty = true; return; }
    if (!s.cfgValid) return;
    auto rep = [&](int dir, int& lastDir, float& t) {
        int m = 0;
        if (dir != lastDir) { m = dir; t = 0.35f; lastDir = dir; }
        else if (dir != 0 && (t -= dt) <= 0) { m = dir; t = 0.07f; }
        return m;
    };
    const int v = rep(ry > 0.5f ? -1 : (ry < -0.5f ? 1 : 0), b.repeatDir, b.repeatT);
    if (v) { b.s3dSel = std::min(std::max(b.s3dSel + v, 0), kS3dRows - 1); b.dirty = true; }
    const int h = rep(rx > 0.5f ? 1 : (rx < -0.5f ? -1 : 0), b.picRepeatDir, b.picRepeatT);
    auto& c = s.cfg;
    bool changed = false;
    // chaves: A ou um toque para o lado (segurar o analogico nao fica alternando)
    const bool flip = aEdge || (h != 0 && b.picRepeatT > 0.3f);
    switch (b.s3dSel) {
        case 0: if (h) { c.disp = clampf(c.disp + h * 5.f, 0.f, 150.f); changed = true; } break;
        case 1: if (h) { c.conv = clampf(c.conv + h * 0.02f, 0.f, 1.f); changed = true; } break;
        case 2: if (h) { c.curve = clampf(c.curve + h * 0.05f, 0.1f, 2.f); changed = true; } break;
        case 3: if (flip) { c.swap = !c.swap; changed = true; } break;
        case 4: if (flip) { c.autoRate = !c.autoRate; changed = true; } break;
        case 5: if (h) { c.mbps = (uint16_t)std::min(300, std::max(30, (int)c.mbps + h * 10)); changed = true; } break;
        case 6: if (flip) { c.passthrough = !c.passthrough; changed = true; } break;
        case 7:  // projecao: lados escolhem, A avanca
            if (h || aEdge) { c.proj = (uint8_t)((c.proj + (h ? h : 1) + 4) % 4); changed = true; }
            break;
        case 8:  // formato do arquivo no player
            if (h || aEdge) { c.layout = (uint8_t)((c.layout + (h ? h : 1) + 6) % 6); changed = true; }
            break;
        case 9: if (aEdge) { c.disp = 60.f; c.conv = 0.35f; c.curve = 0.5f; c.swap = 0; changed = true; } break;
    }
    if (changed) { sendCfg(s); b.dirty = true; }
}

static void renderS3d(App& s, Ui& ui, int W, int H) {
    auto& b = s.br;
    ui.text(40, 60, "Ajustes 3D e stream", 42, 0xFFFFFFFF);
    if (!s.cfgValid) {
        ui.text(60, 180, "Aguardando os valores do servidor...", 36, 0xC8CCD6FF);
        return;
    }
    const auto& c = s.cfg;
    char cur[48];
    if (c.curMbps == 0) snprintf(cur, sizeof(cur), "%d Mbps  ·  agora: vídeo original", c.mbps);
    else if (c.autoRate) snprintf(cur, sizeof(cur), "%d Mbps  ·  agora %d", c.mbps, c.curMbps);
    else snprintf(cur, sizeof(cur), "%d Mbps", c.mbps);
    struct Row { const char* name; int kind; float val, def; std::string txt; };  // kind 0 = slider, 1 = chave, 2 = botao
    char t0[16], t1[16], t2[16];
    std::string projTxt = std::string("<  ") + kProjNames[c.proj <= 3 ? c.proj : 0] + "  >";
    if (c.proj == 0) projTxt += std::string("   agora: ") + kProjOnNames[c.projOn <= 2 ? c.projOn : 0];
    std::string layTxt = std::string("<  ") + kLayoutNames[c.layout <= 5 ? c.layout : 0] + "  >";
    if (c.layout == 0 && c.layoutOn >= 1 && c.layoutOn <= 5) layTxt += std::string("   agora: ") + kLayoutNames[c.layoutOn];
    else if (c.layoutOn == 0) layTxt += "   (próximo vídeo)";
    snprintf(t0, sizeof(t0), "%.0f px", c.disp);
    snprintf(t1, sizeof(t1), "%.2f", c.conv);
    snprintf(t2, sizeof(t2), "%.2f", c.curve);
    const Row rows[kS3dRows] = {
        {"Força 3D", 0, c.disp / 150.f, 60.f / 150.f, t0},
        {"Convergência (plano da tela)", 0, c.conv, 0.35f, t1},
        {"Curva de profundidade (modo jogo)", 0, (c.curve - 0.1f) / 1.9f, 0.4f / 1.9f, t2},
        {"Inverter olhos", 1, (float)c.swap, 0, c.swap ? "Sim" : "Não"},
        {"Bitrate automático", 1, (float)c.autoRate, 0, c.autoRate ? "Ligado" : "Desligado"},
        {c.autoRate ? "Bitrate máximo" : "Bitrate", 0, (c.mbps - 30) / 270.f, (150 - 30) / 270.f, cur},
        {"Player: vídeo original (sem recodificar)", 1, (float)c.passthrough, 0, c.passthrough ? "Ligado" : "Desligado"},
        {"Projeção", 3, 0, 0, projTxt},
        {"Formato do vídeo (player)", 3, 0, 0, layTxt},
        {"Restaurar 3D padrão (A)", 2, 0, 0, ""},
    };
    for (int i = 0; i < kS3dRows; ++i) {
        const Row& r = rows[i];
        float y = 110 + i * 82;
        if (i == b.s3dSel) ui.rect(20, y - 14, W - 40, 78, 0x3D6DE0FF);
        if (r.kind == 2) { ui.text(60, y + 36, r.name, 34, 0xFFFFFFFF); continue; }
        if (r.kind == 3) {  // abre uma subtela; mostra o estado a direita
            ui.text(60, y + 36, r.name, 34, 0xFFFFFFFF);
            const float tw = ui.textWidth(r.txt, 32);
            ui.text(W - 60 - tw, y + 36, r.txt, 32, 0xC8CCD6FF);
            continue;
        }
        if (r.kind == 1) {
            ui.text(60, y + 36, r.name, 34, 0xFFFFFFFF);
            const bool on = r.val > 0.5f;
            const float tw = ui.textWidth(r.txt, 32);
            ui.rect(W - 160, y + 10, 90, 40, on ? 0x55C27AFF : 0x5A5F6BFF);
            ui.rect(on ? W - 110 : W - 156, y + 14, 36, 32, 0xFFFFFFFF);
            ui.text(W - 180 - tw, y + 40, r.txt, 32, 0xFFFFFFFF);
            continue;
        }
        y -= 10;
        ui.text(60, y + 34, r.name, 34, 0xFFFFFFFF);
        const float pw = ui.textWidth(r.txt, 32);
        ui.text(W - 60 - pw, y + 34, r.txt, 32, 0xFFFFFFFF);
        const float x0 = 60, tw = W - 120;
        ui.rect(x0, y + 58, tw, 8, 0xFFFFFF40);
        ui.rect(x0 + tw * r.def - 2, y + 51, 4, 22, 0xFFFFFF80);
        ui.rect(x0 + tw * clampf(r.val, 0.f, 1.f) - 8, y + 48, 16, 28, 0xFFFFFFFF);
    }
    ui.rect(0, H - 70, W, 70, 0x23262EFF);
    ui.text(40, H - 24, "Analógico cima/baixo escolhe  ·  esquerda/direita ajusta  ·  A liga/desliga  ·  B volta", 28, 0xAEB4C0FF, W - 80);
}

// ---- Resolucao e fps ----
struct ResOpt { int w, h; const char* name; };
static const ResOpt kResOpts[3] = {{3840, 1080, "3840x1080 (1920x1080 por olho)"},
                                   {5120, 1440, "5120x1440 (2560x1440 por olho)"},
                                   {7680, 2160, "7680x2160 (3840x2160 por olho)"}};
static const int kFpsOpts[3] = {60, 72, 90};
static constexpr int kVidRows = 4;

static void openVid(App& s) {
    auto& b = s.br;
    b.vid = true;
    b.vidSel = 0;
    b.vidRes = 2;
    b.vidFps = 0;
    if (s.cfgValid) {
        for (int i = 0; i < 3; ++i) if (kResOpts[i].w == s.cfg.streamW && kResOpts[i].h == s.cfg.streamH) b.vidRes = i;
        for (int i = 0; i < 3; ++i) if (kFpsOpts[i] == s.cfg.fps) b.vidFps = i;
    }
}

static bool vidPending(const App& s) {
    const auto& b = s.br;
    return s.cfgValid && (kResOpts[b.vidRes].w != s.cfg.streamW || kResOpts[b.vidRes].h != s.cfg.streamH ||
                          kFpsOpts[b.vidFps] != s.cfg.fps);
}

static void vidInput(App& s, float rx, float ry, bool aEdge, bool bEdge, float dt) {
    auto& b = s.br;
    if (bEdge) { b.vid = false; b.dirty = true; return; }
    auto rep = [&](int dir, int& lastDir, float& t) {
        int m = 0;
        if (dir != lastDir) { m = dir; t = 0.35f; lastDir = dir; }
        else if (dir != 0 && (t -= dt) <= 0) { m = dir; t = 0.25f; }
        return m;
    };
    const int v = rep(ry > 0.5f ? -1 : (ry < -0.5f ? 1 : 0), b.repeatDir, b.repeatT);
    if (v) { b.vidSel = std::min(std::max(b.vidSel + v, 0), kVidRows - 1); b.dirty = true; }
    const int h = rep(rx > 0.5f ? 1 : (rx < -0.5f ? -1 : 0), b.picRepeatDir, b.picRepeatT);
    const int step = h ? h : (aEdge ? 1 : 0);
    switch (b.vidSel) {
        case 0: if (step) { b.vidRes = (b.vidRes + step + 3) % 3; b.dirty = true; } break;
        case 1: if (step) { b.vidFps = (b.vidFps + step + 3) % 3; b.dirty = true; } break;
        case 2:
            if (aEdge && vidPending(s) && s.rx) {
                proto::VideoMode vm{(uint16_t)kResOpts[b.vidRes].w, (uint16_t)kResOpts[b.vidRes].h, (uint16_t)kFpsOpts[b.vidFps], 0};
                s.rx->sendCommand(proto::CMD_SET_VIDEO, 0, std::string((const char*)&vm, sizeof(vm)));
                b.vid = false;
                b.open = false;  // fecha o menu: a imagem volta em alguns segundos
                b.dirty = true;
            }
            break;
        case 3: {
            if (!step || s.rates.empty()) break;
            // 0 = automatica, depois cada taxa disponivel
            std::vector<int> opts{0};
            for (float r : s.rates) opts.push_back((int)lrintf(r));
            int cur = 0;
            for (size_t i = 0; i < opts.size(); ++i) if (opts[i] == s.set.refresh) cur = (int)i;
            cur = (cur + step + (int)opts.size()) % (int)opts.size();
            s.set.refresh = opts[cur];
            saveSettings(s);
            b.dirty = true;
            break;
        }
    }
}

static void renderVid(App& s, Ui& ui, int W, int H) {
    auto& b = s.br;
    ui.text(40, 60, "Resolução e fps", 42, 0xFFFFFFFF);
    if (!s.cfgValid) {
        ui.text(60, 180, "Aguardando os valores do servidor...", 36, 0xC8CCD6FF);
        return;
    }
    char cur[96], rate[96];
    snprintf(cur, sizeof(cur), "Agora: %dx%d a %d fps", s.cfg.streamW, s.cfg.streamH, s.cfg.fps);
    const float now = currentRate(s);
    if (s.rates.empty()) snprintf(rate, sizeof(rate), "Não disponível neste Pico");
    else if (s.set.refresh == 0) snprintf(rate, sizeof(rate), "<  Automática  >   agora %.0f Hz", now > 0 ? now : s.rateAsked);
    else snprintf(rate, sizeof(rate), "<  %d Hz  >", s.set.refresh);
    const std::string resTxt = std::string("<  ") + kResOpts[b.vidRes].name + "  >";
    const std::string fpsTxt = std::string("<  ") + std::to_string(kFpsOpts[b.vidFps]) + " fps  >";
    const bool pend = vidPending(s);
    const char* names[kVidRows] = {"Resolução do stream", "Fps do stream", pend ? "Aplicar (A): o servidor reinicia em ~5 s" : "Aplicar (sem mudanças)",
                                   "Taxa de atualização do Pico"};
    const std::string vals[kVidRows] = {resTxt, fpsTxt, "", rate};
    ui.text(60, 150, cur, 32, 0xC8CCD6FF);
    for (int i = 0; i < kVidRows; ++i) {
        const float y = 200 + i * 90;
        if (i == b.vidSel) ui.rect(20, y - 14, W - 40, 78, 0x3D6DE0FF);
        ui.text(60, y + 36, names[i], 34, (i == 2 && !pend) ? 0x8A90A0FF : 0xFFFFFFFF);
        if (!vals[i].empty()) {
            const float tw = ui.textWidth(vals[i], 32);
            ui.text(W - 60 - tw, y + 36, vals[i], 32, 0xC8CCD6FF);
        }
    }
    ui.text(60, 620, "Jogos: 5120x1440 a 90 fps  ·  desktop e filmes: 7680x2160 a 60 fps", 30, 0xAEB4C0FF, W - 120);
    ui.text(60, 670, "Taxa automática: acompanha o fps do stream (72 -> 72 Hz, 90 -> 90 Hz)", 30, 0xAEB4C0FF, W - 120);
    ui.text(40, H - 24, "Analógico cima/baixo escolhe  ·  esquerda/direita muda  ·  A aplica  ·  B volta", 28, 0xAEB4C0FF, W - 80);
}

static void toggleBrowser(App& s) {
    s.br.open = !s.br.open;
    s.br.dirty = true;
    s.br.pic = false;
    s.br.s3d = false;
    s.br.vid = false;
    s.br.lamaPage = false;
    s.br.subs = false;
    // a raiz muda conforme o modo (Legendas / Continuar): recarrega ao abrir
    if (s.br.open && (s.br.items.empty() || s.br.path.empty() || s.br.needRefresh) && !s.br.loading) {
        requestList(s, s.br.path, s.br.sel);
        s.br.needRefresh = false;
    }
}

static void picInput(App& s, float rx, float ry, bool aEdge, bool bEdge, float dt) {
    auto& b = s.br;
    auto rep = [&](int dir, int& lastDir, float& t) {
        int m = 0;
        if (dir != lastDir) { m = dir; t = 0.35f; lastDir = dir; }
        else if (dir != 0 && (t -= dt) <= 0) { m = dir; t = 0.07f; }
        return m;
    };
    const int v = rep(ry > 0.5f ? -1 : (ry < -0.5f ? 1 : 0), b.repeatDir, b.repeatT);
    if (v) { b.picSel = std::min(std::max(b.picSel + v, 0), 9); b.dirty = true; }
    const int hdir = rx > 0.5f ? 1 : (rx < -0.5f ? -1 : 0);
    const int h = rep(hdir, b.picRepeatDir, b.picRepeatT);
    bool changed = false;
    if (h) {
        if (b.picSel == 0) s.set.bright = clampf(s.set.bright + h * 0.02f, -0.5f, 0.5f);
        else if (b.picSel == 1) s.set.contrast = clampf(s.set.contrast + h * 0.02f, 0.5f, 1.5f);
        else if (b.picSel == 2) s.set.sat = clampf(s.set.sat + h * 0.04f, 0.f, 2.f);
        else if (b.picSel == 3) s.set.gamma = clampf(s.set.gamma + h * 0.02f, 0.6f, 1.6f);
        else if (b.picSel == 4) s.set.sharp = clampf(s.set.sharp + h * 0.05f, 0.f, 1.f);
        else if (b.picSel == 5) s.set.feather = clampf(s.set.feather + h * 0.05f, 0.f, 1.f);
        else if (b.picSel == 6) s.set.boost = clampf(s.set.boost + h * 0.05f, 0.f, 1.f);
        else if (b.picSel == 7) s.set.cmpColor = clampf(s.set.cmpColor + h * 0.05f, 0.f, 1.f);
        else if (b.picSel == 8) s.set.barCrop = clampf(s.set.barCrop + h * 0.005f, 0.f, 0.25f);
        changed = b.picSel <= 8;
    }
    if (aEdge && b.picSel == 9) {
        s.set.bright = 0.f; s.set.contrast = 1.f; s.set.sat = 1.f; s.set.gamma = 1.f; s.set.aa = 0.5f; s.set.boost = 0.5f; s.set.cmpColor = 0.5f; s.set.barCrop = 0.f;
        s.set.sharp = 0.25f;
        s.set.feather = 0.f;
        changed = true;
    }
    if (changed) { s.picDirty = true; b.dirty = true; saveSettings(s); }
    if (bEdge) { b.pic = false; b.dirty = true; }
}

static void browserInput(App& s, float rx, float ry, bool aEdge, bool bEdge, float dt) {
    auto& b = s.br;
    if (b.pic) { picInput(s, rx, ry, aEdge, bEdge, dt); return; }
    if (b.s3d) { s3dInput(s, rx, ry, aEdge, bEdge, dt); return; }
    if (b.vid) { vidInput(s, rx, ry, aEdge, bEdge, dt); return; }
    if (b.subs) {
        const int dir = ry > 0.5f ? -1 : (ry < -0.5f ? 1 : 0);
        int move = 0;
        if (dir != b.repeatDir) { move = dir; b.repeatT = 0.35f; b.repeatDir = dir; }
        else if (dir != 0 && (b.repeatT -= dt) <= 0) { move = dir; b.repeatT = 0.08f; }
        if (move && !b.items.empty()) { b.sel = std::min(std::max(b.sel + move, 0), (int)b.items.size() - 1); b.dirty = true; }
        if (aEdge && !b.items.empty() && !b.loading) {
            b.subCurrent = atoi(b.items[b.sel].key.c_str());
            s.rx->sendCommand(proto::CMD_SUB_SET, b.subCurrent);
            b.dirty = true;
        }
        if (bEdge) {  // volta para a lista de midia
            b.subs = false;
            requestList(s, "", 2);
        }
        return;
    }
    const int dir = ry > 0.5f ? -1 : (ry < -0.5f ? 1 : 0);  // analogico para cima = item anterior
    int move = 0;
    if (dir != b.repeatDir) { move = dir; b.repeatT = 0.35f; b.repeatDir = dir; }
    else if (dir != 0 && (b.repeatT -= dt) <= 0) { move = dir; b.repeatT = 0.08f; }
    if (move && !b.items.empty()) {
        b.sel = std::min(std::max(b.sel + move, 0), (int)b.items.size() - 1);
        b.dirty = true;
    }
    if (aEdge && !b.items.empty() && !b.loading) {
        const auto e = b.items[b.sel];
        if (e.type == 'A') {
            s.rx->sendCommand(proto::CMD_DESKTOP);
            b.items.clear();  // a lista passa a ter "Continuar"
            b.open = false;
        } else if (e.type == 'R') {
            s.rx->sendCommand(proto::CMD_RESUME);
            b.items.clear();
            b.open = false;
        } else if (e.type == 'S') {
            b.pic = true;
            b.picSel = 0;
        } else if (e.type == 'G') {
            b.s3d = true;
            b.s3dSel = 0;
        } else if (e.type == 'V') {
            openVid(s);
        } else if (e.type == 'I') {
            const int next = nextInputMode(inputMode(s));
            s.rx->sendCommand(proto::CMD_INPUT_MODE, next);
            b.items[b.sel].label = kInputNames[next];  // o servidor confirma no proximo status
        } else if (e.type == 'H') {
            s.set.hud = !s.set.hud;
            s.lastHud = 0;
            saveSettings(s);
            b.items[b.sel].label = s.set.hud ? "Estatísticas: ligadas" : "Estatísticas: desligadas";
        } else if (e.type == 'L') {
            b.subs = true;
            b.items.clear();
            b.loading = true;
            b.subReq++;
            b.reqT = nowS();
            s.rx->sendCommand(proto::CMD_SUB_LIST, (int32_t)b.subReq);
        } else if (e.type == 'D') {
            b.titles.push_back(e.label);
            b.selStack.push_back(b.sel);
            requestList(s, b.path.empty() ? e.key : b.path + "/" + e.key, 0);
        } else if (e.type == 'F') {
            s.rx->sendCommand(proto::CMD_OPEN, 0, b.path + "/" + e.key);
            b.open = false;
            b.needRefresh = true;
        }
        b.dirty = true;
    }
    if (bEdge) {
        if (b.path.empty()) { b.open = false; return; }
        size_t k = b.path.find_last_of('/');
        std::string parent = k == std::string::npos ? "" : b.path.substr(0, k);
        if (!b.titles.empty()) b.titles.pop_back();
        int sel = 0;
        if (!b.selStack.empty()) { sel = b.selStack.back(); b.selStack.pop_back(); }
        requestList(s, parent, sel);
    }
}

static void renderBrowser(App& s) {
    auto& b = s.br;
    if (!b.dirty) return;
    GLuint fbo = acquireSc(s.uiSc);
    if (!fbo) return;
    Ui& ui = s.ui;
    const int W = s.uiSc.w, H = s.uiSc.h;
    ui.begin(fbo, W, H, s.srgbSwapchain);
    ui.rect(0, 0, W, H, 0x16181DF2);
    ui.rect(0, 0, W, 90, 0x23262EFF);
    if (b.vid) {
        renderVid(s, ui, W, H);
        ui.end();
        releaseSc(s.uiSc);
        b.dirty = false;
        return;
    }
    if (b.s3d) {
        renderS3d(s, ui, W, H);
        ui.end();
        releaseSc(s.uiSc);
        b.dirty = false;
        return;
    }
    if (b.pic) {
        ui.text(40, 60, "Ajustes de imagem", 42, 0xFFFFFFFF);
        const bool cmpOn = bgContrast(s.set.bg);
        const char* names[9] = {"Brilho", "Contraste", "Saturação", "Gama", "Nitidez (e upscaling)",
                                 "Borda suave (mistura com o fundo)",
                                 cmpOn ? "Luz de contraste" : "Luz de contraste (fundo: botão A)",
                                 cmpOn ? "Cor de contraste" : "Cor de contraste (fundo: botão A)",
                                 "Barras pretas (corte em cima/embaixo)"};
        const float vals[9] = {s.set.bright + 0.5f, s.set.contrast - 0.5f, s.set.sat / 2.f, s.set.gamma - 0.6f,
                               s.set.sharp, s.set.feather, s.set.boost, s.set.cmpColor, s.set.barCrop / 0.25f};
        const float defs[9] = {0.5f, 0.5f, 0.5f, 0.4f, 0.25f, 0.f, 0.5f, 0.5f, 0.f};
        for (int i = 0; i < 10; ++i) {
            float y = 108 + i * 80;
            if (i == b.picSel) ui.rect(20, y - 12, W - 40, 74, 0x3D6DE0FF);
            if (i == 9) { ui.text(60, y + 34, "Restaurar padrão (A)", 32, 0xFFFFFFFF); continue; }
            y -= 10;
            ui.text(60, y + 34, names[i], 30, 0xFFFFFFFF);
            char val[24];
            if (i == 3) snprintf(val, sizeof(val), "%.2f", s.set.gamma);
            else if (i == 8) {
                if (s.set.barCrop < 0.001f) snprintf(val, sizeof(val), "Desligado");
                else snprintf(val, sizeof(val), "%.1f%% cada lado", s.set.barCrop * 100.f);
            } else if (i == 4 || i == 5) {
                if (vals[i] < 0.01f) snprintf(val, sizeof(val), "Desligado");
                else snprintf(val, sizeof(val), "%d%%", (int)lrintf(vals[i] * 100.f));
            } else if (i == 6 || i == 7) snprintf(val, sizeof(val), "%d%%", (int)lrintf(vals[i] * 100.f));
            else snprintf(val, sizeof(val), "%+d", (int)lrintf((vals[i] - defs[i]) * 200.f));
            const float pw = ui.textWidth(val, 34);
            ui.text(W - 60 - pw, y + 34, val, 32, 0xFFFFFFFF);
            const float x0 = 60, tw = W - 120;
            ui.rect(x0, y + 54, tw, 6, 0xFFFFFF40);
            ui.rect(x0 + tw * defs[i] - 2, y + 48, 4, 18, 0xFFFFFF80);
            ui.rect(x0 + tw * vals[i] - 7, y + 46, 14, 22, 0xFFFFFFFF);
        }
        ui.rect(0, H - 70, W, 70, 0x23262EFF);
        ui.text(40, H - 24, "Analógico cima/baixo escolhe  ·  esquerda/direita ajusta  ·  B volta", 28, 0xAEB4C0FF, W - 80);
        ui.end();
        releaseSc(s.uiSc);
        b.dirty = false;
        return;
    }
    std::string title = "Mídia";
    for (auto& t : b.titles) title += "  /  " + t;
    if (b.subs) title = "Legendas";
    ui.text(40, 60, title, 42, 0xFFFFFFFF, W - 80);

    const float top = 110, rowH = 62;
    const int vis = 13, n = (int)b.items.size();
    if (b.sel < b.scroll) b.scroll = b.sel;
    if (b.sel >= b.scroll + vis) b.scroll = b.sel - vis + 1;
    for (int i = b.scroll; i < n && i < b.scroll + vis; ++i) {
        const auto& e = b.items[i];
        const float y = top + (i - b.scroll) * rowH;
        if (i == b.sel) ui.rect(20, y, W - 40, rowH - 6, 0x3D6DE0FF);
        if (e.type == 'D') {
            ui.rect(44, y + 12, 18, 8, 0xE8B84AFF);
            ui.rect(44, y + 18, 38, 26, 0xE8B84AFF);
        } else if (e.type == 'F') {
            ui.rect(44, y + 10, 34, 36, 0x4F8FE8FF);
            ui.tri(55, y + 18, 55, y + 38, 70, y + 28, 0xFFFFFFFF);
        } else if (e.type == 'I') {
            ui.rect(44, y + 14, 17, 30, 0x4FC3E8FF);
            ui.rect(65, y + 14, 17, 30, 0xE85A9AFF);
        } else if (e.type == 'H') {
            ui.rect(44, y + 34, 8, 12, s.set.hud ? 0x55C27AFF : 0x5A5F6BFF);
            ui.rect(58, y + 24, 8, 22, s.set.hud ? 0x55C27AFF : 0x5A5F6BFF);
            ui.rect(72, y + 12, 8, 34, s.set.hud ? 0x55C27AFF : 0x5A5F6BFF);
        } else if (e.type == 'R') {
            ui.rect(44, y + 10, 38, 38, 0x55C27AFF);
            ui.tri(56, y + 18, 56, y + 40, 74, y + 29, 0xFFFFFFFF);
        } else if (e.type == 'L' || e.type == 'T') {
            const bool on = e.type == 'T' && atoi(e.key.c_str()) == b.subCurrent;
            ui.rect(44, y + 12, 40, 32, e.type == 'L' ? 0xF0C04AFF : (on ? 0x55C27AFF : 0x5A5F6BFF));
            ui.rect(50, y + 30, 28, 5, 0x16181DFF);
            ui.rect(50, y + 20, 18, 5, 0x16181DFF);
        } else if (e.type == 'V') {
            ui.rect(44, y + 12, 38, 26, 0x4FC3E8FF);
            ui.rect(48, y + 16, 30, 18, 0x16181DFF);
            ui.rect(56, y + 40, 14, 6, 0x4FC3E8FF);
        } else if (e.type == 'G') {
            ui.rect(44, y + 16, 22, 26, 0x4FC3E8C0);
            ui.rect(60, y + 16, 22, 26, 0xE85A9AC0);
        } else if (e.type == 'S') {
            ui.rect(44, y + 14, 38, 6, 0xB98CF0FF);
            ui.rect(44, y + 26, 38, 6, 0xB98CF0FF);
            ui.rect(44, y + 38, 38, 6, 0xB98CF0FF);
            ui.rect(52, y + 10, 8, 14, 0xFFFFFFFF);
            ui.rect(68, y + 34, 8, 14, 0xFFFFFFFF);
        } else {
            ui.rect(44, y + 12, 38, 28, 0x55C27AFF);
            ui.rect(56, y + 40, 14, 6, 0x55C27AFF);
        }
        float maxLabel = W - 160;
        if (e.type == 'F' && e.sizeMB > 0) {
            char sz[32];
            if (e.sizeMB >= 1024) snprintf(sz, sizeof(sz), "%.1f GB", e.sizeMB / 1024.0);
            else snprintf(sz, sizeof(sz), "%llu MB", e.sizeMB);
            const float w = ui.textWidth(sz, 30);
            ui.text(W - 50 - w, y + 40, sz, 30, 0xC8CCD6FF);
            maxLabel -= w + 40;
        }
        ui.text(104, y + 42, e.label, 36, 0xFFFFFFFF, maxLabel);
    }
    if (b.loading) ui.text(60, top + 50, "Carregando...", 36, 0xC8CCD6FF);
    else if (!b.error.empty()) ui.text(60, top + 50, b.error, 36, 0xFF7A7AFF);
    else if (n == 0) ui.text(60, top + 50, b.subs ? "Sem legendas" : "Nenhum vídeo nesta pasta", 36, 0xC8CCD6FF);
    if (n > vis) {  // barra de rolagem
        const float trackH = vis * rowH, h = trackH * vis / n;
        ui.rect(W - 14, top, 6, trackH, 0xFFFFFF20);
        ui.rect(W - 14, top + (trackH - h) * b.scroll / (n - vis), 6, h, 0xFFFFFF90);
    }
    ui.rect(0, H - 70, W, 70, 0x23262EFF);
    ui.text(40, H - 24, "A abrir  ·  B voltar  ·  Analógico cima/baixo navegar  ·  Clique no analógico fecha", 28, 0xAEB4C0FF, W - 80);
    ui.end();
    releaseSc(s.uiSc);
    b.dirty = false;
}

// ---------------------------------------------------------------- barra de andamento

static void fmtTime(double sec, char* out, size_t n) {
    int t = (int)(sec < 0 ? 0 : sec);
    if (t >= 3600) snprintf(out, n, "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60);
    else snprintf(out, n, "%d:%02d", t / 60, t % 60);
}

static void updateBar(App& s) {
    if (!s.rx) return;
    const Receiver::Status st = s.rx->status();
    const double now = nowS();
    if (!st.valid || !(st.flags & proto::ST_PLAYER)) { s.barVisible = false; s.lastPlayer = false; return; }
    bool render = false;
    if (st.seq != s.lastStatusSeq) {
        const double pos = st.posMs / 1000.0;
        const bool paused = (st.flags & proto::ST_PAUSED) != 0;
        const double expected = s.lastPosS + (s.lastPaused ? 0.0 : now - s.lastStatusT);
        if (!s.lastPlayer || paused != s.lastPaused || fabs(pos - expected) > 2.5 || st.name != s.lastName)
            s.barUntil = now + 4.0;  // inicio, pausa/play, pulo ou outro arquivo
        s.lastPosS = pos;
        s.lastStatusT = now;
        s.lastPaused = paused;
        s.lastPlayer = true;
        s.lastName = st.name;
        s.lastStatusSeq = st.seq;
        render = true;
    }
    const bool visible = s.lastPaused || now < s.barUntil;
    if (visible && (render || !s.barVisible)) {
        GLuint fbo = acquireSc(s.barSc);
        if (fbo) {
            Ui& ui = s.ui;
            const int W = s.barSc.w, H = s.barSc.h;
            ui.begin(fbo, W, H, s.srgbSwapchain);
            ui.rect(0, 0, W, H, 0x101216D9);
            if (s.lastPaused) {
                ui.rect(44, 36, 18, 58, 0xFFFFFFFF);
                ui.rect(76, 36, 18, 58, 0xFFFFFFFF);
            } else {
                ui.tri(44, 34, 44, 96, 98, 65, 0xFFFFFFFF);
            }
            const double dur = st.durMs / 1000.0;
            char a[16], b[16], t[48];
            fmtTime(s.lastPosS, a, sizeof(a));
            fmtTime(dur, b, sizeof(b));
            snprintf(t, sizeof(t), "%s / %s", a, b);
            const float tw = ui.textWidth(t, 36);
            ui.text(W - 40 - tw, 72, t, 36, 0xFFFFFFFF);
            ui.text(130, 72, s.lastName, 36, 0xFFFFFFFF, W - 130 - tw - 80);
            const float x0 = 130, tw2 = W - 170, frac = dur > 0 ? (float)std::min(1.0, s.lastPosS / dur) : 0.f;
            ui.rect(x0, 108, tw2, 12, 0xFFFFFF40);
            ui.rect(x0, 108, tw2 * frac, 12, 0x3D8BFFFF);
            ui.rect(x0 + tw2 * frac - 7, 100, 14, 28, 0xFFFFFFFF);
            ui.end();
            releaseSc(s.barSc);
        }
    }
    s.barVisible = visible;
}

// ---------------------------------------------------------------- extensao ambiente

// Luz de contraste: o preto do display do Pico nao e preto de verdade, mas o olho julga
// claro/escuro e cor por comparacao. A partir da imagem reduzida (64x36) que ja chega para o
// ambiente: quanto mais escuro o ponto mais escuro da imagem, mais clara fica a luz em volta;
// a cor vai no sentido oposto da cor media da imagem. Resultado: pretos e cores parecem mais fortes.
static void contrastTarget(App& s, const std::vector<uint8_t>& rgb) {
    const int n = proto::kAmbW * proto::kAmbH;
    if ((int)rgb.size() < n * 3) return;
    auto lum = [](float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; };
    float minY = 1.f, avg[3] = {0, 0, 0};
    int cnt = 0;  // o mapa ja vem so da area util da imagem (sem as barras pretas)
    for (int y = 0; y < proto::kAmbH; ++y) {
        const float v = (y + 0.5f) / proto::kAmbH;
        if (v < s.set.barCrop || v > 1.f - s.set.barCrop) continue;  // barras pretas gravadas na imagem
        for (int x = 0; x < proto::kAmbW; ++x) {
            const uint8_t* p = &rgb[(y * proto::kAmbW + x) * 3];
            const float r = p[0] / 255.f, g = p[1] / 255.f, b = p[2] / 255.f;
            minY = std::min(minY, lum(r, g, b));
            avg[0] += r; avg[1] += g; avg[2] += b;
            ++cnt;
        }
    }
    if (!cnt) return;
    for (float& a : avg) a /= cnt;
    const float yAvg = lum(avg[0], avg[1], avg[2]);
    // 1 com preto real na imagem, 0 quando o ponto mais escuro ja e cinza claro
    float t = clampf(minY / 0.35f, 0.f, 1.f);
    const float dark = 1.f - t * t * (3.f - 2.f * t);
    s.cmpDark = dark;
    for (int i = 0; i < 3; ++i) s.cmpChroma[i] = avg[i] - yAvg;  // cor propria da imagem (sem o brilho)
}

// Cor final da luz de contraste com os sliders: Luz (brilho) e Cor (forca da cor oposta).
static void contrastColor(const App& s, float out[3]) {
    auto lum = [](const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; };
    // curvas quadraticas: 50% fica igual a versao anterior, 100% vai bem alem
    const float level = 0.65f * s.set.boost * s.set.boost * s.cmpDark;  // 100%: cinza ~0,65 (antes 0,30)
    const float gain = 12.f * s.set.cmpColor * s.set.cmpColor;          // 100%: 12x a cor da imagem invertida (antes 3x)
    float comp[3];
    for (int i = 0; i < 3; ++i) comp[i] = clampf(1.f - s.cmpChroma[i] * gain, 0.f, 3.f);
    const float cy = std::max(0.05f, lum(comp));
    for (int i = 0; i < 3; ++i) out[i] = clampf(comp[i] / cy * level, 0.f, 1.f);
}

// Area util final: o retangulo do servidor (barras que o player criou) menos as barras gravadas
// na propria imagem, cortadas pelo slider "Barras pretas".
static void effRect(const App& s, float r[4]) {
    for (int i = 0; i < 4; ++i) r[i] = s.contentRect[i];
    const float h = r[3] - r[1];
    r[1] += h * s.set.barCrop;
    r[3] -= h * s.set.barCrop;
}

static void updateAmbient(App& s, float angle) {
    std::vector<uint8_t> rgb;
    uint16_t r[4];
    if (s.rx && s.rx->takeAmbient(rgb, r)) {
        glBindTexture(GL_TEXTURE_2D, s.ambTex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, proto::kAmbW, proto::kAmbH, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
        for (int i = 0; i < 4; ++i) s.contentRect[i] = r[i] / 65535.f;
        s.ambRgb = rgb;
        contrastTarget(s, rgb);
        s.ambValid = true;
        s.ambDirty = true;
    }
    const float ex = angle > 0.01f ? std::min(3.f, 6.0f / angle) : 3.f;  // cilindro: no maximo ~340 graus
    if (ex != s.ambEx) { s.ambEx = ex; s.ambDirty = true; }
    if (s.ambCropShown != s.set.barCrop) {  // slider mudou: recalcula a luz e redesenha a extensao
        s.ambCropShown = s.set.barCrop;
        if (s.ambValid) contrastTarget(s, s.ambRgb);
        s.ambDirty = true;
    }
    if (!bgAmbient(s.set.bg) || !s.ambValid) return;
    const bool withCmp = s.set.bg == kBgAmbCmp;
    float cmpDiff = 0.f;
    for (int i = 0; i < 3; ++i) cmpDiff = std::max(cmpDiff, fabsf((withCmp ? s.cmpCur[i] : 0.f) - s.cmpAmbShown[i]));
    if (!s.ambDirty && s.ambRendered && cmpDiff < 0.002f) return;
    GLuint fbo = acquireSc(s.ambSc);
    if (!fbo) return;
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, s.ambSc.w, s.ambSc.h);
    glDisable(GL_BLEND);
    glUseProgram(s.ambProg);
    glUniform2f(s.locAmbScale, 1.f, 1.f);
    glUniform1i(s.locAmbFlip, 0);
    float er[4];
    effRect(s, er);
    glUniform4f(s.locAmbRect, er[0], er[1], er[2], er[3]);
    glUniform1f(s.locAmbCrop, s.set.barCrop);
    glUniform2f(s.locAmbE, s.ambEx, s.ambEy);
    glUniform1f(s.locAmbAspect, eyeGeo(s).aspect());
    glUniform1i(s.locAmbLin, s.srgbSwapchain ? 1 : 0);
    for (int i = 0; i < 3; ++i) s.cmpAmbShown[i] = withCmp ? s.cmpCur[i] : 0.f;
    glUniform3f(s.locAmbCmp, s.cmpAmbShown[0], s.cmpAmbShown[1], s.cmpAmbShown[2]);
    glUniform1f(s.locAmbDesat, withCmp ? std::min(1.f, 1.2f * s.set.cmpColor * s.set.cmpColor) : 0.f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s.ambTex);
    glBindVertexArray(s.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    releaseSc(s.ambSc);
    s.ambDirty = false;
    s.ambRendered = true;
}

static void handleInput(App& s, float dt) {
    XrActiveActionSet aas{s.actionSet, XR_NULL_PATH};
    XrActionsSyncInfo si{XR_TYPE_ACTIONS_SYNC_INFO};
    si.countActiveActionSets = 1;
    si.activeActionSets = &aas;
    if (XR_FAILED(xrSyncActions(s.session, &si))) return;

    auto vec = [&](XrAction a) {
        XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
        gi.action = a;
        XrActionStateVector2f st{XR_TYPE_ACTION_STATE_VECTOR2F};
        xrGetActionStateVector2f(s.session, &gi, &st);
        XrVector2f v = st.isActive ? st.currentState : XrVector2f{0, 0};
        if (fabsf(v.x) < 0.2f) v.x = 0;  // zona morta
        if (fabsf(v.y) < 0.2f) v.y = 0;
        return v;
    };
    auto btn = [&](XrAction a) {
        XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
        gi.action = a;
        XrActionStateBoolean st{XR_TYPE_ACTION_STATE_BOOLEAN};
        xrGetActionStateBoolean(s.session, &gi, &st);
        return st.isActive && st.currentState;
    };

    const XrVector2f r = vec(s.actStickR), l = vec(s.actStickL);
    const bool a = btn(s.actA), b = btn(s.actB), x = btn(s.actX), y = btn(s.actY);
    const bool grip = btn(s.actGrip);
    // Modo splat: os analogicos movem a camera da cena no PC (com o grip apertado, voltam a ajustar a tela)
    const bool splat = s.rx && s.rx->status().valid && (s.rx->status().flags & proto::ST_SPLAT);
    const bool splatCam = splat && !grip && !s.br.open;
    if (y && !s.prevY && s.rx) s.rx->sendCommand(proto::CMD_TOGGLE_2D);
    if (x && !s.prevX && s.rx && !s.br.open) {
        if (splat) s.rx->sendCommand(proto::CMD_SPLAT_INPUT, (int32_t)proto::SPLAT_BTN_UP);
        else s.rx->sendCommand(proto::CMD_PLAY_PAUSE);
    }
    s.prevX = x;
    s.prevY = y;
    if (s.rx && splat) {
        const float st[4] = {splatCam ? l.x : 0.f, splatCam ? l.y : 0.f, splatCam ? r.x : 0.f, splatCam ? r.y : 0.f};
        const bool any = st[0] != 0 || st[1] != 0 || st[2] != 0 || st[3] != 0;
        int32_t bt = 0;
        if (splatCam && b && !s.prevB) bt |= proto::SPLAT_BTN_RESET;
        if (any || s.splatSent || bt) s.rx->sendCommand(proto::CMD_SPLAT_INPUT, bt, std::string((const char*)st, sizeof(st)));
        s.splatSent = any;
        if (splatCam) {  // a camera usa os analogicos; A ainda troca o fundo
            if (a && !s.prevA) {
                int pos = 0;
                for (int i = 0; i < kBgCycleN; ++i) if (kBgCycle[i] == s.set.bg) pos = i;
                s.set.bg = kBgCycle[(pos + 1) % kBgCycleN];
                s.ambRendered = false;
                saveSettings(s);
            }
            const bool menu = btn(s.actMenu);
            if (menu && !s.prevMenu) toggleBrowser(s);
            s.prevMenu = menu;
            s.prevA = a;
            s.prevB = b;
            return;
        }
    }
    // analogico esquerdo para os lados: pula 10 s (um pulo por empurrao)
    if (!splat && fabsf(l.x) > 0.7f && s.seekArmed && s.rx) { s.rx->sendCommand(proto::CMD_SEEK, l.x > 0 ? 10 : -10); s.seekArmed = false; }
    if (fabsf(l.x) < 0.3f) s.seekArmed = true;
    const bool menu = btn(s.actMenu);
    if (menu && !s.prevMenu) toggleBrowser(s);
    s.prevMenu = menu;
    if (s.br.open) {  // navegador aberto: analogico e A/B controlam a lista
        browserInput(s, r.x, r.y, a && !s.prevA, b && !s.prevB, dt);
        s.prevA = a;
        s.prevB = b;
        return;
    }
    bool moving = false;
    const bool vr = vrMode(s) != 0;
    if (vr) {  // VR: analogico direito para os lados gira a esfera (a tela plana nao existe)
        if (r.x != 0) s.vrYaw = remainderf(s.vrYaw - r.x * dt * 1.2f, 6.2831853f);
    } else {
        if (r.y != 0) { s.set.width = clampf(s.set.width * expf(r.y * dt * 0.9f), 0.8f, 12.f); moving = true; }
        if (r.x != 0 && s.hasCylinder) { s.set.curve = clampf(s.set.curve + r.x * dt * 0.5f, 0.f, 1.f); moving = true; }
        if (l.y != 0) { s.set.distance = clampf(s.set.distance - l.y * dt * 1.2f, 0.6f, 8.f); moving = true; }
    }
    if (a && !s.prevA) {
        int pos = 0;
        for (int i = 0; i < kBgCycleN; ++i) if (kBgCycle[i] == s.set.bg) pos = i;
        s.set.bg = kBgCycle[(pos + 1) % kBgCycleN];
        s.settingsDirty = true;
        s.ambRendered = false;
        s.br.dirty = true;
        LOG("Fundo: %s", s.set.bg == kBgAmbient ? "ambiente" : s.set.bg == kBgContrast ? "luz de contraste"
                         : s.set.bg == kBgAmbCmp ? "ambiente + contraste" : "cor");
    }
    if (b && !s.prevB && vr) s.vrYaw = 0.f;  // VR: volta a esfera para a frente
    else if (b && !s.prevB) {  // reseta a tela (os ajustes de imagem ficam)
        Settings d;
        d.bright = s.set.bright; d.contrast = s.set.contrast; d.sat = s.set.sat; d.bg = s.set.bg; d.aa = s.set.aa; d.gamma = s.set.gamma; d.hud = s.set.hud;
        s.set = d;
        s.settingsDirty = true;
    }
    s.prevA = a;
    s.prevB = b;
    if (moving) s.settingsDirty = true;
    else if (s.settingsDirty) { saveSettings(s); s.settingsDirty = false; }  // salva ao soltar
}

static void renderBackground(App& s) {
    float cmp[3] = {0, 0, 0};
    if (bgContrast(s.set.bg)) {
        // transicao suave (~0,4 s) para cortes de cena nao piscarem o fundo
        const double now = nowS();
        const float dt = s.cmpTime > 0 ? (float)std::min(0.2, now - s.cmpTime) : 1.f;
        s.cmpTime = now;
        const float a = 1.f - expf(-dt / 0.4f);
        float diff = 0.f, tg[3] = {0, 0, 0};
        if (s.ambValid) contrastColor(s, tg);
        for (int i = 0; i < 3; ++i) {
            const float tgt = tg[i];
            s.cmpCur[i] += (tgt - s.cmpCur[i]) * a;
            cmp[i] = s.cmpCur[i];
            diff = std::max(diff, fabsf(cmp[i] - s.cmpShown[i]));
        }
        if (s.bgRendered == s.set.bg && diff < 0.002f) return;
        for (int i = 0; i < 3; ++i) s.cmpShown[i] = cmp[i];
    } else {
        s.cmpTime = 0;
        if (s.bgRendered == s.set.bg) return;
    }
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(s.bgSwapchain, &ai, &idx))) return;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(s.bgSwapchain, &wi);
    glBindFramebuffer(GL_FRAMEBUFFER, s.bgFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.bgImages[idx].image, 0);
    glViewport(0, 0, 128, 64);
    const float* c = bgContrast(s.set.bg) ? cmp : kBgColors[s.set.bg >= kNumBg ? 0 : s.set.bg];
    auto lin = [&](float v) { return s.srgbSwapchain ? powf(v, 2.2f) : v; };
    glClearColor(lin(c[0]), lin(c[1]), lin(c[2]), 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(s.bgSwapchain, &ri);
    s.bgRendered = s.set.bg;
}

// Ajustes de imagem -> PC (aplicados la antes do NVENC). Envia ao mudar e a cada 2 s.
static void syncPic(App& s) {
    if (!s.rx) return;
    proto::PicCfg p{};
    p.bright = s.set.bright;
    p.contrast = s.set.contrast;
    p.sat = s.set.sat;
    p.gamma = s.set.gamma;
    p.sharp = s.set.sharp;
    const bool vr = vrMode(s) != 0;
    p.feather = vr ? 0.f : s.set.feather * 0.06f;  // VR: sem borda suave nem corte de barras
    p.crop = vr ? 0.f : s.set.barCrop;
    if (memcmp(&p, &s.picSent, sizeof(p)) == 0 && nowS() - s.picSentT < 2.0) return;
    s.rx->sendCommand(proto::CMD_PIC, 0, std::string((const char*)&p, sizeof(p)));
    s.picSent = p;
    s.picSentT = nowS();
}

// Taxa de atualizacao do Pico. Automatica: um multiplo exato do fps do stream (ex.: 72 fps -> 72 Hz,
// 60 fps -> 120 Hz se existir), senao a maior taxa disponivel.
static float wantedRate(const App& s) {
    if (s.rates.empty()) return 0.f;
    if (s.set.refresh > 0) {
        float best = s.rates[0];
        for (float r : s.rates) if (fabsf(r - s.set.refresh) < fabsf(best - s.set.refresh)) best = r;
        return best;
    }
    const int fps = s.cfgValid ? s.cfg.fps : 0;
    float best = 0.f, maxR = 0.f;
    for (float r : s.rates) {
        maxR = std::max(maxR, r);
        if (fps > 0 && r >= fps - 0.5f) {
            const float k = r / fps;
            if (fabsf(k - roundf(k)) < 0.02f && (best == 0.f || r < best)) best = r;
        }
    }
    return best > 0.f ? best : maxR;
}

static void applyRefresh(App& s) {
    if (!s.requestRate || !s.sessionRunning) return;
    const float r = wantedRate(s);
    if (r <= 0.f || fabsf(r - s.rateAsked) < 0.5f) return;
    if (XR_SUCCEEDED(s.requestRate(s.session, r))) LOG("Taxa de atualizacao: %.0f Hz", r);
    s.rateAsked = r;
}

static float currentRate(const App& s) {
    float r = 0.f;
    if (s.getRate && s.session != XR_NULL_HANDLE) s.getRate(s.session, &r);
    return r;
}

// Quaternions (x, y, z, w)
static XrQuaternionf qMul(const XrQuaternionf& a, const XrQuaternionf& b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
static XrQuaternionf yawQuat(float yaw) { return {0.f, sinf(yaw * 0.5f), 0.f, cosf(yaw * 0.5f)}; }

// VR sem a camada esferica do compositor: desenha a esfera para cada olho (chamado a cada frame, segue a cabeca).
static bool renderVrFallback(App& s, const XrView views[2], int vr) {
    if (!s.vrSc.sc || !s.vrProg || !s.hasContent) return false;
    GLuint fbo = acquireSc(s.vrSc);
    if (!fbo) return false;
    const EyeGeo g = eyeGeo(s);
    const bool fileStream = s.dec->format() != 0xff && (s.dec->format() & proto::FLAG_FILE);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(s.vrProg);
    glUniform1f(s.locVrSpan, vr == 1 ? 3.14159265f : 6.2831853f);
    glUniform1i(s.locVrMono, g.mono ? 1 : 0);
    glUniform1i(s.locVrOu, g.ou ? 1 : 0);
    glUniform2f(s.locVrScale, s.scaleU, s.scaleV);
    glUniform1i(s.locVrFlipV, kFlipVertical ? 1 : 0);
    glUniform1i(s.locVrLin, s.srgbSwapchain ? 1 : 0);
    if (fileStream) glUniform3f(s.locVrPic, s.set.bright, s.set.contrast, s.set.sat);
    else glUniform3f(s.locVrPic, 0.f, 1.f, 1.f);
    glUniform1f(s.locVrGamma, fileStream ? s.set.gamma : 1.f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, s.extTex);
    glBindVertexArray(s.vao);
    const XrQuaternionf inv = yawQuat(-s.vrYaw);
    const int w = s.vrSc.w / 2, h = s.vrSc.h;
    for (int e = 0; e < 2; ++e) {
        const XrQuaternionf q = qMul(inv, views[e].pose.orientation);
        const float x = q.x, y = q.y, z = q.z, ww = q.w;
        // matriz de rotacao em colunas (GL)
        const float m[9] = {1 - 2 * (y * y + z * z), 2 * (x * y + z * ww), 2 * (x * z - y * ww),
                            2 * (x * y - z * ww), 1 - 2 * (x * x + z * z), 2 * (y * z + x * ww),
                            2 * (x * z + y * ww), 2 * (y * z - x * ww), 1 - 2 * (x * x + y * y)};
        glUniformMatrix3fv(s.locVrRot, 1, GL_FALSE, m);
        const XrFovf& f = views[e].fov;
        glUniform4f(s.locVrTan, tanf(f.angleLeft), tanf(f.angleRight), tanf(f.angleDown), tanf(f.angleUp));
        glUniform1f(s.locVrEye, g.mono ? 0.f : (float)e);
        glViewport(e * w, 0, w, h);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    releaseSc(s.vrSc);
    return true;
}

static void renderFrame(App& s) {
    XrFrameWaitInfo fwi{XR_TYPE_FRAME_WAIT_INFO};
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    if (XR_FAILED(xrWaitFrame(s.session, &fwi, &fs))) return;
    XrFrameBeginInfo fbi{XR_TYPE_FRAME_BEGIN_INFO};
    xrBeginFrame(s.session, &fbi);

    handleInput(s, fs.predictedDisplayPeriod * 1e-9f);
    pollBrowser(s);
    pollCfg(s);
    syncPic(s);
    renderBackground(s);
    const bool curvedNow = s.hasCylinder && s.set.curve > 0.01f;
    updateAmbient(s, curvedNow ? s.set.curve * kMaxCurveRad : 0.f);
    int needW = 0, needH = 0;
    aaTarget(s, needW, needH);
    const bool sizeChanged = needW != s.outEyeW || needH != s.outH;
    if (updateVideoTexture(s) || ((s.picDirty || sizeChanged) && s.curImage)) renderToSwapchain(s);
    s.picDirty = false;
    updateBar(s);
    pollSubtitle(s);
    if (nowS() - s.lastWifiPoll > 2.0) { s.lastWifiPoll = nowS(); wifiPoll(s); }
    renderHud(s);
    if (!s.lastPlayer && s.subVisible) { freeSubRects(s); s.subLines.clear(); s.subDirty = true; }
    renderSubtitle(s);
    if (s.br.open) renderBrowser(s);

    XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView pviews[2];
    XrCompositionLayerQuad quads[2];
    XrCompositionLayerCylinderKHR cyls[2];
    XrCompositionLayerQuad ambQ, barQ, uiQ, subQ;
    XrCompositionLayerCylinderKHR ambC;
    XrCompositionLayerEquirect2KHR eqs[2];
    XrCompositionLayerProjection vrProj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView vrViews[2];
    const XrCompositionLayerBaseHeader* layers[14];
    uint32_t layerCount = 0;
    if (fs.shouldRender) {
        // Fundo colorido (camada de projecao que cobre toda a visao).
        XrViewLocateInfo vli{XR_TYPE_VIEW_LOCATE_INFO};
        vli.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        vli.displayTime = fs.predictedDisplayTime;
        vli.space = s.space;
        XrViewState vs{XR_TYPE_VIEW_STATE};
        XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
        uint32_t nv = 0;
        const bool viewsOk = XR_SUCCEEDED(xrLocateViews(s.session, &vli, &vs, 2, &nv, views)) && nv == 2;
        if (s.bgRendered >= 0 && viewsOk) {
            for (int e = 0; e < 2; ++e) {
                pviews[e] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
                pviews[e].pose = views[e].pose;
                pviews[e].fov = views[e].fov;
                if (e == 0) s.tanSpan = tanf(views[0].fov.angleRight) - tanf(views[0].fov.angleLeft);
                pviews[e].subImage.swapchain = s.bgSwapchain;
                pviews[e].subImage.imageRect = {{e * 64, 0}, {64, 64}};
            }
            proj.space = s.space;
            proj.viewCount = 2;
            proj.views = pviews;
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&proj;
        }

        if (s.hasContent) {
            const bool mono = s.dec->mono();  // 2D: a imagem inteira vai para os dois olhos
            const EyeGeo geo = eyeGeo(s);
            const int eyeW = (int)geo.dw;
            const int vr = vrMode(s);
            // VR: legenda e barra de andamento usam uma tela 16:9 virtual na distancia escolhida
            const float height = vr ? s.set.width * 9.f / 16.f : s.set.width / geo.aspect();
            const bool curved = s.hasCylinder && s.set.curve > 0.01f;
            const int rw = s.outEyeW > 0 ? s.outEyeW : eyeW, rh = s.outH > 0 ? s.outH : (int)geo.dh;

            if (vr && s.hasEquirect2) {
                // VR180/VR360: o compositor do Pico mapeia cada olho numa esfera em volta da cabeca
                for (int eye = 0; eye < 2; ++eye) {
                    XrCompositionLayerEquirect2KHR& q = eqs[eye];
                    q = {XR_TYPE_COMPOSITION_LAYER_EQUIRECT2_KHR};
                    q.layerFlags = 0;
                    q.space = s.space;
                    q.eyeVisibility = eye == 0 ? XR_EYE_VISIBILITY_LEFT : XR_EYE_VISIBILITY_RIGHT;
                    q.subImage.swapchain = s.swapchain;
                    q.subImage.imageRect.offset = {mono ? 0 : eye * rw, 0};
                    q.subImage.imageRect.extent = {rw, rh};
                    q.pose.orientation = yawQuat(s.vrYaw);
                    q.pose.position = {0.f, 0.f, 0.f};
                    q.radius = 20.f;  // longe o bastante para o olho nao notar; a profundidade ja vem no video 3D
                    q.centralHorizontalAngle = vr == 1 ? 3.14159265f : 6.2831853f;
                    q.upperVerticalAngle = 1.5707963f;
                    q.lowerVerticalAngle = -1.5707963f;
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&q;
                }
            } else if (vr && viewsOk && renderVrFallback(s, views, vr)) {
                for (int e = 0; e < 2; ++e) {
                    vrViews[e] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
                    vrViews[e].pose = views[e].pose;
                    vrViews[e].fov = views[e].fov;
                    vrViews[e].subImage.swapchain = s.vrSc.sc;
                    vrViews[e].subImage.imageRect = {{e * (s.vrSc.w / 2), 0}, {s.vrSc.w / 2, s.vrSc.h}};
                }
                vrProj.space = s.space;
                vrProj.viewCount = 2;
                vrProj.views = vrViews;
                layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&vrProj;
            }

            // Extensao ambiente: camada grande atras da tela, 0,4 m mais longe.
            if (!vr && bgAmbient(s.set.bg) && s.ambValid && s.ambRendered) {
                XrSwapchainSubImage asub{};
                asub.swapchain = s.ambSc.sc;
                asub.imageRect = {{0, 0}, {s.ambSc.w, s.ambSc.h}};
                if (curved) {
                    const float angle = s.set.curve * kMaxCurveRad, radius = s.set.width / angle;
                    const float ra = radius + 0.4f, aa = angle * s.ambEx;
                    const float ha = height * s.ambEy * ra / radius;
                    ambC = {XR_TYPE_COMPOSITION_LAYER_CYLINDER_KHR};
                    ambC.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                    ambC.space = s.space;
                    ambC.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                    ambC.subImage = asub;
                    ambC.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    ambC.pose.position = {0.f, 0.f, radius - s.set.distance};
                    ambC.radius = ra;
                    ambC.centralAngle = aa;
                    ambC.aspectRatio = ra * aa / ha;
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&ambC;
                } else {
                    const float k = (s.set.distance + 0.4f) / s.set.distance;
                    ambQ = {XR_TYPE_COMPOSITION_LAYER_QUAD};
                    ambQ.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                    ambQ.space = s.space;
                    ambQ.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                    ambQ.subImage = asub;
                    ambQ.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    ambQ.pose.position = {0.f, 0.f, -(s.set.distance + 0.4f)};
                    ambQ.size = {s.set.width * s.ambEx * k, height * s.ambEy * k};
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&ambQ;
                }
            }
            for (int eye = 0; eye < 2 && !vr; ++eye) {
                XrSwapchainSubImage sub{};
                sub.swapchain = s.swapchain;
                sub.imageRect.offset = {mono ? 0 : eye * rw, 0};
                sub.imageRect.extent = {rw, rh};
                const XrEyeVisibility vis = eye == 0 ? XR_EYE_VISIBILITY_LEFT : XR_EYE_VISIBILITY_RIGHT;
                if (curved) {
                    // Arco de comprimento = largura; o ponto central fica na distancia escolhida.
                    const float angle = s.set.curve * kMaxCurveRad;
                    const float radius = s.set.width / angle;
                    XrCompositionLayerCylinderKHR& c = cyls[eye];
                    c = {XR_TYPE_COMPOSITION_LAYER_CYLINDER_KHR};
                    c.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                    c.space = s.space;
                    c.eyeVisibility = vis;
                    c.subImage = sub;
                    c.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    c.pose.position = {0.f, 0.f, radius - s.set.distance};
                    c.radius = radius;
                    c.centralAngle = angle;
                    c.aspectRatio = s.set.width / height;
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&c;
                } else {
                    XrCompositionLayerQuad& q = quads[eye];
                    q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
                    q.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                    q.space = s.space;
                    q.eyeVisibility = vis;
                    q.subImage = sub;
                    q.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    q.pose.position = {0.f, 0.f, -s.set.distance};
                    q.size = {s.set.width, height};
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&q;
                }
            }

            // Legenda: quadro do tamanho da tela, 15 cm a frente (fica a frente do 3D convertido).
            if (s.subVisible && s.lastPlayer) {
                const float z = std::max(0.5f, s.set.distance - 0.15f), k = z / s.set.distance;
                subQ = {XR_TYPE_COMPOSITION_LAYER_QUAD};
                subQ.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                subQ.space = s.space;
                subQ.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                subQ.subImage.swapchain = s.subSc.sc;
                subQ.subImage.imageRect = {{0, 0}, {s.subSc.w, s.subSc.h}};
                subQ.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                subQ.pose.position = {0.f, 0.f, -z};
                subQ.size = {s.set.width * k, height * k};
                layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&subQ;
            }

            // Barra de andamento: na parte de baixo da tela, um pouco a frente.
            if (s.barVisible) {
                const float bw = std::min(s.set.width * 0.75f, 2.6f), bh = bw * s.barSc.h / s.barSc.w;
                barQ = {XR_TYPE_COMPOSITION_LAYER_QUAD};
                barQ.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                barQ.space = s.space;
                barQ.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                barQ.subImage.swapchain = s.barSc.sc;
                barQ.subImage.imageRect = {{0, 0}, {s.barSc.w, s.barSc.h}};
                barQ.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                barQ.pose.position = {0.f, -height * 0.5f + bh * 0.5f + height * 0.04f, -(s.set.distance - 0.08f)};
                barQ.size = {bw, bh};
                layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&barQ;
            }
        }

        // Estatisticas: canto superior esquerdo, a frente da tela.
        XrCompositionLayerQuad hudQ;
        if (s.set.hud && s.lastHud > 0) {
            const float qw = std::max(1.0f, s.set.width * 0.45f), qh = qw * s.hudSc.h / s.hudSc.w;
            const float sh = s.set.width * 9.f / 16.f;
            hudQ = {XR_TYPE_COMPOSITION_LAYER_QUAD};
            hudQ.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            hudQ.space = s.space;
            hudQ.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            hudQ.subImage.swapchain = s.hudSc.sc;
            hudQ.subImage.imageRect = {{0, 0}, {s.hudSc.w, s.hudSc.h}};
            hudQ.pose.orientation = {0.f, 0.f, 0.f, 1.f};
            hudQ.pose.position = {-s.set.width * 0.5f + qw * 0.5f + 0.05f, sh * 0.5f - qh * 0.5f - 0.05f, -(s.set.distance - 0.06f)};
            hudQ.size = {qw, qh};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&hudQ;
        }

        // Navegador de arquivos: painel a frente de tudo.
        if (s.br.open) {
            const float z = std::max(0.6f, std::min(s.set.distance - 0.15f, 1.6f));
            const float w = 1.5f * z / 1.6f;
            uiQ = {XR_TYPE_COMPOSITION_LAYER_QUAD};
            uiQ.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            uiQ.space = s.space;
            uiQ.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            uiQ.subImage.swapchain = s.uiSc.sc;
            uiQ.subImage.imageRect = {{0, 0}, {s.uiSc.w, s.uiSc.h}};
            uiQ.pose.orientation = {0.f, 0.f, 0.f, 1.f};
            uiQ.pose.position = {0.f, 0.f, -z};
            uiQ.size = {w, w * s.uiSc.h / s.uiSc.w};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&uiQ;
        }
    }
    XrFrameEndInfo fei{XR_TYPE_FRAME_END_INFO};
    fei.displayTime = fs.predictedDisplayTime;
    fei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    fei.layerCount = layerCount;
    fei.layers = layers;
    xrEndFrame(s.session, &fei);
}

// ---------------------------------------------------------------- main

static void onAppCmd(android_app* app, int32_t cmd) {
    auto* s = (App*)app->userData;
    switch (cmd) {
        case APP_CMD_RESUME: s->resumed = true; break;
        case APP_CMD_PAUSE: s->resumed = false; break;
        case APP_CMD_DESTROY: s->exitRequested = true; break;
        default: break;
    }
}

void android_main(android_app* app) {
    App s;
    s.app = app;
    app->userData = &s;
    app->onAppCmd = onAppCmd;
    JNIEnv* env = nullptr;
    app->activity->vm->AttachCurrentThread(&env, nullptr);
    s.env = env;

    s.settingsPath = std::string(app->activity->internalDataPath) + "/settings.txt";
    loadSettings(s);
    if (!initXr(s)) {
        LOG("Falha ao iniciar OpenXR");
        ANativeActivity_finish(app->activity);
        app->activity->vm->DetachCurrentThread();
        return;
    }

    Receiver rx;
    rx.start();
    s.rx = &rx;
    wifiInit(s);
    Decoder dec;
    s.dec = &dec;
    dec.start(&rx);

    while (!app->destroyRequested && !s.exitRequested) {
        int timeout = (s.resumed || s.sessionRunning) ? 0 : 100;
        int events;
        android_poll_source* src;
        while (ALooper_pollOnce(timeout, nullptr, &events, (void**)&src) >= 0) {
            if (src) src->process(app, src);
            if (app->destroyRequested) break;
            timeout = 0;
        }
        pollXrEvents(s);
        if (s.sessionRunning) { applyRefresh(s); renderFrame(s); }
    }

    dec.stop();
    rx.stop();
    wifiRelease(s);
    if (s.curEglImage != EGL_NO_IMAGE_KHR) pDestroyImage(s.display, s.curEglImage);
    if (s.curImage) AImage_delete(s.curImage);
    if (s.settingsDirty) saveSettings(s);
    if (s.bgSwapchain) xrDestroySwapchain(s.bgSwapchain);
    if (s.swapchain) xrDestroySwapchain(s.swapchain);
    if (s.space) xrDestroySpace(s.space);
    if (s.session) xrDestroySession(s.session);
    if (s.instance) xrDestroyInstance(s.instance);
    app->activity->vm->DetachCurrentThread();
}
