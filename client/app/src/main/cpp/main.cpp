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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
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

// ---- Controles ----
// Direito: analogico cima/baixo = tamanho | esquerda/direita = curvatura | A = fundo | B = resetar a tela
//          clique do analogico = menu
// Esquerdo: analogico cima/baixo = distancia | esquerda/direita = -10 s / +10 s (player)
//           X = play/pause | Y = 2D/3D | clique do analogico = area de trabalho <-> video
struct Settings {
    float width = 3.2f;     // largura da tela em metros
    float distance = 2.0f;  // distancia em metros
    float curve = 0.0f;     // 0 = plana, 1 = curvatura maxima (120 graus)
    int bg = 2;             // 0 = preto, 1 = cinza, 2 = extensao ambiente
    // ajustes de imagem (aplicados pela GPU do PC)
    float bright = 0.f, contrast = 1.f, sat = 1.f, gamma = 1.f, sharp = 0.f;
    int bars = -1;          // -1 = automatico, 0 = desligado, 1..40 = %
    float ambBlur = 0.6f, ambBright = 0.7f;
    int flow = 0, aiEvery = 1, subSize = 100, wifiLL = 1;
    int ambRes = 1;         // 0 = 128x64 ... 3 = 1024x512
    int hud = 0;            // mostrar latencia
    int ambHz = 0;          // atualizacoes do ambiente por segundo (0 = automatico)
    int ambMode = 0, ambLum = 0;  // cores: 0 da borda, 1 invertidas; brilho: 0 normal, 1 inverso do mais escuro, 2 media
    // modo do servidor (aplicado reiniciando o servidor)
    int srvRes = 0, srvFps = 60, srvMbps = 150, srvInput = 0;
};
static const float kBgColors[][3] = {
    {0.00f, 0.00f, 0.00f},  // preto
    {0.12f, 0.12f, 0.13f},  // cinza
};
constexpr int kNumBg = 3;
static const char* kBgNames[] = {"Preto", "Cinza", "Extensão ambiente"};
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
    XrActionSet actionSet = XR_NULL_HANDLE;
    XrAction actStickR = XR_NULL_HANDLE, actStickL = XR_NULL_HANDLE, actA = XR_NULL_HANDLE, actB = XR_NULL_HANDLE;
    XrAction actX = XR_NULL_HANDLE, actY = XR_NULL_HANDLE;
    bool prevA = false, prevB = false, prevX = false, prevY = false, seekArmed = true;
    Receiver* rx = nullptr;
    XrSwapchain bgSwapchain = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> bgImages;
    GLuint bgFbo = 0;
    int bgRendered = -1;
    static constexpr int kBgEye = 512;  // resolucao por olho da esfera ambiente (imagem desfocada)

    // Interface: menu e barra de andamento (camadas quad com transparencia)
    JNIEnv* env = nullptr;
    Ui ui;
    XrSwapchain menuSc = XR_NULL_HANDLE, barSc = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> menuImgs, barImgs;
    GLuint uiFbo = 0;
    static constexpr int kMenuW = 1024, kMenuH = 1024, kBarW = 1280, kBarH = 120;
    XrAction actClickR = XR_NULL_HANDLE, actClickL = XR_NULL_HANDLE;
    bool prevClickR = false, prevClickL = false;

    // Extensao ambiente
    GLuint ambProg = 0, ambTex = 0;
    GLint locAmbTan = -1, locAmbQ = -1;
    bool ambValid = false;
    int ambW = 0;
    uint32_t ambSeq = 0;
    float contentRect[4] = {0, 0, 1, 1};

    // Estado do servidor
    proto::StatusMsg st{};
    uint32_t stSeq = 0;
    double stTime = 0;
    std::vector<std::string> subNames;
    uint32_t subSeq = 0;

    // Barra de andamento
    double barUntil = 0, lastPos = -1, lastPosT = 0;
    int lastMode = -1, lastPaused = -1;
    std::string toast;
    double toastUntil = 0;

    // Menu
    bool menuOpen = false;
    int page = 0, sel = 0, scroll = 0;
    std::vector<int> pageStack, selStack;
    double navT = 0, adjT = 0;
    int navDir = 0, adjDir = 0;
    bool prevMA = false, prevMB = false;
    // Navegador de arquivos
    struct Entry { char type; std::string label, path, info; };
    std::vector<Entry> entries;
    std::string browsePath;
    uint32_t listSeq = 0, listWait = 0;
    bool browseLoading = false;

    // Ajustes enviados ao PC
    proto::PicCfg picSent{};
    double picSentT = 0;

    // Latencia (captura no PC -> frame pronto para exibir no Pico)
    double latSum = 0;
    int latN = 0, latShown = -1, fpsShown = 0, frames = 0;
    double latT = 0, displayMs = 11.1;
    XrSwapchain hudSc = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> hudImgs;
    static constexpr int kHudW = 900, kHudH = 72;
    bool hudDirty = true;

    // Wi-Fi
    jobject wifiMgr = nullptr, wifiLock = nullptr;
    bool wifiLowLatency = false;

    AImageReader* reader = nullptr;
    Decoder* dec = nullptr;
    int vidW = proto::kDefaultW, vidH = proto::kDefaultH;  // resolucao atual do stream
    AImage* curImage = nullptr;
    EGLImageKHR curEglImage = EGL_NO_IMAGE_KHR;
};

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
        void main() {
            vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
            vUv = vec2(p.x, uFlip ? p.y : 1.0 - p.y) * uScale;
            gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
        })";
    const char* fs = R"(#version 320 es
        #extension GL_OES_EGL_image_external_essl3 : require
        precision highp float;
        uniform samplerExternalOES uTex;
        uniform bool uLinearize;
        in vec2 vUv;
        out vec4 oColor;
        vec3 srgbToLinear(vec3 c) {
            return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
        }
        void main() {
            vec3 c = texture(uTex, vUv).rgb;
            oColor = vec4(uLinearize ? srgbToLinear(c) : c, 1.0);
        })";
    s.program = glCreateProgram();
    glAttachShader(s.program, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(s.program, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(s.program);
    s.locLinearize = glGetUniformLocation(s.program, "uLinearize");
    s.locFlip = glGetUniformLocation(s.program, "uFlip");
    s.locScale = glGetUniformLocation(s.program, "uScale");
    glGenVertexArrays(1, &s.vao);

    // Esfera ambiente: para cada pixel do olho, direcao no mundo -> coordenada do panorama equiretangular.
    const char* avs = R"(#version 320 es
        out vec2 vNdc;
        void main() {
            vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
            vNdc = p * 2.0 - 1.0;
            gl_Position = vec4(vNdc, 0.0, 1.0);
        })";
    const char* afs = R"(#version 320 es
        precision highp float;
        uniform sampler2D uPano;
        uniform vec4 uTan;  // tan esquerda, direita, baixo, cima
        uniform vec4 uQ;    // orientacao do olho (quaternion x,y,z,w)
        in vec2 vNdc;
        out vec4 oColor;
        vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
        void main() {
            vec2 t = vec2(mix(uTan.x, uTan.y, vNdc.x * 0.5 + 0.5), mix(uTan.z, uTan.w, vNdc.y * 0.5 + 0.5));
            vec3 d = normalize(qrot(uQ, vec3(t, -1.0)));
            float lon = atan(d.x, -d.z);
            float lat = asin(clamp(d.y, -1.0, 1.0));
            vec2 uv = vec2(lon * 0.15915494 + 0.5, 0.5 - lat * 0.31830989);
            oColor = vec4(texture(uPano, uv).rgb, 1.0);
        })";
    s.ambProg = glCreateProgram();
    glAttachShader(s.ambProg, compile(GL_VERTEX_SHADER, avs));
    glAttachShader(s.ambProg, compile(GL_FRAGMENT_SHADER, afs));
    glLinkProgram(s.ambProg);
    s.locAmbTan = glGetUniformLocation(s.ambProg, "uTan");
    s.locAmbQ = glGetUniformLocation(s.ambProg, "uQ");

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
    }
    if (s.hasCylinder) exts.push_back(XR_KHR_COMPOSITION_LAYER_CYLINDER_EXTENSION_NAME);
    if (hasBdController) exts.push_back("XR_BD_controller_interaction");
    LOG("Cilindro: %s, controle Pico: %s", s.hasCylinder ? "sim" : "nao", hasBdController ? "sim" : "nao");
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
    bgc.width = 2 * App::kBgEye;
    bgc.height = App::kBgEye;
    XR(xrCreateSwapchain(s.session, &bgc, &s.bgSwapchain));
    uint32_t nb = 0;
    xrEnumerateSwapchainImages(s.bgSwapchain, 0, &nb, nullptr);
    s.bgImages.assign(nb, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(s.bgSwapchain, nb, &nb, (XrSwapchainImageBaseHeader*)s.bgImages.data());
    glGenFramebuffers(1, &s.bgFbo);

    // Interface (menu e barra de andamento)
    auto mkUiSc = [&](int w, int h, XrSwapchain* sc, std::vector<XrSwapchainImageOpenGLESKHR>& imgs) {
        XrSwapchainCreateInfo c = swc;
        c.width = w;
        c.height = h;
        if (XR_FAILED(xrCreateSwapchain(s.session, &c, sc))) return false;
        uint32_t n = 0;
        xrEnumerateSwapchainImages(*sc, 0, &n, nullptr);
        imgs.assign(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
        xrEnumerateSwapchainImages(*sc, n, &n, (XrSwapchainImageBaseHeader*)imgs.data());
        return true;
    };
    if (!mkUiSc(App::kMenuW, App::kMenuH, &s.menuSc, s.menuImgs) || !mkUiSc(App::kBarW, App::kBarH, &s.barSc, s.barImgs) ||
        !mkUiSc(App::kHudW, App::kHudH, &s.hudSc, s.hudImgs))
        return false;
    glGenFramebuffers(1, &s.uiFbo);
    s.ui.init();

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
    mkAction("clique_r", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actClickR);
    mkAction("clique_l", XR_ACTION_TYPE_BOOLEAN_INPUT, &s.actClickL);
    auto path = [&](const char* str) { XrPath p = XR_NULL_PATH; xrStringToPath(s.instance, str, &p); return p; };
    const XrActionSuggestedBinding binds[] = {
        {s.actStickR, path("/user/hand/right/input/thumbstick")},
        {s.actStickL, path("/user/hand/left/input/thumbstick")},
        {s.actA, path("/user/hand/right/input/a/click")},
        {s.actB, path("/user/hand/right/input/b/click")},
        {s.actX, path("/user/hand/left/input/x/click")},
        {s.actY, path("/user/hand/left/input/y/click")},
        {s.actClickR, path("/user/hand/right/input/thumbstick/click")},
        {s.actClickL, path("/user/hand/left/input/thumbstick/click")},
    };
    for (const char* prof : {"/interaction_profiles/bytedance/pico4_controller",
                             "/interaction_profiles/oculus/touch_controller"}) {
        XrInteractionProfileSuggestedBinding sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        sb.interactionProfile = path(prof);
        sb.suggestedBindings = binds;
        sb.countSuggestedBindings = sizeof(binds) / sizeof(binds[0]);
        XrResult r = xrSuggestInteractionProfileBindings(s.instance, &sb);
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
    int64_t tsNs = 0;
    uint32_t srv = 0;
    if (s.rx && AImage_getTimestamp(img, &tsNs) == AMEDIA_OK && s.rx->serverMs(srv)) {
        const uint16_t cap = (uint16_t)((tsNs / 1000) & 0xffff);
        const int lat = (uint16_t)((uint16_t)srv - cap);
        if (lat < 2000) { s.latSum += lat; ++s.latN; }
    }
    ++s.frames;
    s.curEglImage = ei;
    return true;
}

static void renderToSwapchain(App& s) {
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(s.swapchain, &ai, &idx))) return;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(s.swapchain, &wi);

    glBindFramebuffer(GL_FRAMEBUFFER, s.fbos[idx]);
    glViewport(0, 0, s.vidW, s.vidH);  // usa so o canto do swapchain do tamanho do stream
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(s.program);
    glUniform1i(s.locLinearize, s.srgbSwapchain ? 1 : 0);
    glUniform1i(s.locFlip, kFlipVertical ? 1 : 0);
    glUniform2f(s.locScale, s.scaleU, s.scaleV);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, s.extTex);
    glBindVertexArray(s.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(s.swapchain, &ri);
    s.hasContent = true;
}

// ---------------------------------------------------------------- configuracoes salvas

static double nowS() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }

static void loadSettings(App& s) {
    FILE* f = fopen(s.settingsPath.c_str(), "r");
    if (!f) return;
    Settings& t = s.set;
    char key[64];
    float v;
    while (fscanf(f, "%63s %f", key, &v) == 2) {
        std::string k = key;
        if (k == "width") t.width = clampf(v, 0.8f, 12.f);
        else if (k == "distance") t.distance = clampf(v, 0.6f, 8.f);
        else if (k == "curve") t.curve = clampf(v, 0.f, 1.f);
        else if (k == "bg") t.bg = (int)clampf(v, 0, kNumBg - 1);
        else if (k == "bright") t.bright = v;
        else if (k == "contrast") t.contrast = v;
        else if (k == "sat") t.sat = v;
        else if (k == "gamma") t.gamma = v;
        else if (k == "sharp") t.sharp = v;
        else if (k == "bars") t.bars = (int)v;
        else if (k == "ambBlur") t.ambBlur = v;
        else if (k == "ambBright") t.ambBright = v;
        else if (k == "flow") t.flow = (int)v;
        else if (k == "aiEvery") t.aiEvery = (int)clampf(v, 1, 4);
        else if (k == "subSize") t.subSize = (int)clampf(v, 50, 200);
        else if (k == "wifiLL") t.wifiLL = (int)v;
        else if (k == "ambRes") t.ambRes = (int)clampf(v, 0, 3);
        else if (k == "hud") t.hud = (int)v;
        else if (k == "ambHz") t.ambHz = (int)clampf(v, 0, 60);
        else if (k == "ambMode") t.ambMode = (int)clampf(v, 0, 1);
        else if (k == "ambLum") t.ambLum = (int)clampf(v, 0, 2);
        else if (k == "srvRes") t.srvRes = (int)clampf(v, 0, 2);
        else if (k == "srvFps") t.srvFps = (int)v;
        else if (k == "srvMbps") t.srvMbps = (int)clampf(v, 30, 400);
        else if (k == "srvInput") t.srvInput = (int)v;
    }
    fclose(f);
}

static void saveSettings(App& s) {
    FILE* f = fopen(s.settingsPath.c_str(), "w");
    if (!f) return;
    const Settings& t = s.set;
    fprintf(f, "width %f\ndistance %f\ncurve %f\nbg %d\nbright %f\ncontrast %f\nsat %f\ngamma %f\nsharp %f\n"
               "bars %d\nambBlur %f\nambBright %f\nflow %d\naiEvery %d\nsubSize %d\nwifiLL %d\nambRes %d\nhud %d\nambHz %d\nambMode %d\nambLum %d\nsrvRes %d\nsrvFps %d\nsrvMbps %d\nsrvInput %d\n",
            t.width, t.distance, t.curve, t.bg, t.bright, t.contrast, t.sat, t.gamma, t.sharp, t.bars, t.ambBlur,
            t.ambBright, t.flow, t.aiEvery, t.subSize, t.wifiLL, t.ambRes, t.hud, t.ambHz, t.ambMode, t.ambLum, t.srvRes, t.srvFps, t.srvMbps, t.srvInput);
    fclose(f);
}

// ---------------------------------------------------------------- Wi-Fi de baixa latencia (WifiManager via JNI)

static bool jniOk(JNIEnv* env) {
    if (env->ExceptionCheck()) { env->ExceptionClear(); return false; }
    return true;
}

static void wifiSet(App& s, bool on) {
    JNIEnv* env = s.env;
    if (!on) {
        if (s.wifiLock) {
            jclass lc = env->GetObjectClass(s.wifiLock);
            jmethodID rel = env->GetMethodID(lc, "release", "()V");
            if (rel) env->CallVoidMethod(s.wifiLock, rel);
            jniOk(env);
            env->DeleteGlobalRef(s.wifiLock);
            s.wifiLock = nullptr;
            LOG("Wi-Fi: modo normal");
        }
        return;
    }
    if (s.wifiLock) return;
    if (!s.wifiMgr) {
        jobject act = s.app->activity->clazz;
        jclass actCls = env->GetObjectClass(act);
        jmethodID gss = env->GetMethodID(actCls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;");
        jstring name = env->NewStringUTF("wifi");
        jobject wm = gss ? env->CallObjectMethod(act, gss, name) : nullptr;
        env->DeleteLocalRef(name);
        if (!jniOk(env) || !wm) { LOG("Wi-Fi: WifiManager indisponivel"); return; }
        s.wifiMgr = env->NewGlobalRef(wm);
    }
    jclass wmCls = env->GetObjectClass(s.wifiMgr);
    jmethodID cwl = env->GetMethodID(wmCls, "createWifiLock", "(ILjava/lang/String;)Landroid/net/wifi/WifiManager$WifiLock;");
    if (!jniOk(env) || !cwl) return;
    jstring tag = env->NewStringUTF("Depth3D");
    jobject lock = env->CallObjectMethod(s.wifiMgr, cwl, 4 /* WIFI_MODE_FULL_LOW_LATENCY */, tag);
    s.wifiLowLatency = jniOk(env) && lock;
    if (!s.wifiLowLatency) {
        lock = env->CallObjectMethod(s.wifiMgr, cwl, 3 /* WIFI_MODE_FULL_HIGH_PERF */, tag);
        if (!jniOk(env)) lock = nullptr;
    }
    env->DeleteLocalRef(tag);
    if (!lock) return;
    jclass lc = env->GetObjectClass(lock);
    jmethodID acq = env->GetMethodID(lc, "acquire", "()V");
    if (acq) env->CallVoidMethod(lock, acq);
    if (jniOk(env)) s.wifiLock = env->NewGlobalRef(lock);
    LOG("Wi-Fi: modo %s", s.wifiLock ? (s.wifiLowLatency ? "baixa latencia" : "alto desempenho") : "normal");
}

// ---------------------------------------------------------------- tela (tamanho, recorte das barras)

struct ScreenGeo {
    int eyeW, cx, cy, cw, ch;  // recorte por olho, em pixels do stream
    float width, height;       // metros
};
static ScreenGeo screenGeo(App& s) {
    ScreenGeo g{};
    const bool mono = s.dec->mono();
    g.eyeW = mono ? s.vidW : s.vidW / 2;
    const float* r = s.contentRect;
    g.cx = (int)lroundf(r[0] * g.eyeW);
    g.cy = (int)lroundf(r[1] * s.vidH);
    g.cw = std::max(16, (int)lroundf((r[2] - r[0]) * g.eyeW));
    g.ch = std::max(16, (int)lroundf((r[3] - r[1]) * s.vidH));
    g.cw = std::min(g.cw, g.eyeW - g.cx);
    g.ch = std::min(g.ch, s.vidH - g.cy);
    g.width = s.set.width;
    g.height = s.set.width * g.ch / (float)g.cw;
    return g;
}

// Envia os ajustes ao PC quando mudam e a cada 2 s (o PC aplica na GPU antes do NVENC).
static void sendPic(App& s) {
    if (!s.rx) return;
    proto::PicCfg p{};
    const Settings& t = s.set;
    p.bright = t.bright; p.contrast = t.contrast; p.sat = t.sat; p.gamma = t.gamma; p.sharp = t.sharp;
    p.bars = (int8_t)t.bars;
    p.ambient = t.bg == 2 ? 1 : 0;
    p.flow = (uint8_t)t.flow;
    p.aiEvery = (uint8_t)t.aiEvery;
    p.ambBlur = t.ambBlur;
    p.ambBright = t.ambBright;
    p.subSize = (uint8_t)t.subSize;
    p.ambRes = (uint8_t)t.ambRes;
    p.ambMode = (uint8_t)t.ambMode;
    p.ambHz = (uint8_t)t.ambHz;
    p.ambLum = (uint8_t)t.ambLum;
    ScreenGeo g = screenGeo(s);
    const float d = t.distance;
    if (s.hasCylinder && t.curve > 0.01f) {
        const float th = t.curve * kMaxCurveRad, R = g.width / th, cz = R - d;
        p.halfAngX = atan2f(R * sinf(th * 0.5f), R * cosf(th * 0.5f) - cz);
    } else {
        p.halfAngX = atanf(g.width * 0.5f / d);
    }
    p.halfAngY = atanf(g.height * 0.5f / d);
    const double t0 = nowS();
    if (memcmp(&p, &s.picSent, sizeof(p)) == 0 && t0 - s.picSentT < 2.0) return;
    s.rx->sendCommand(proto::CMD_PIC, 0, &p, sizeof(p));
    s.picSent = p;
    s.picSentT = t0;
}

// ---------------------------------------------------------------- dados do servidor

static void fmtTime(double sec, char* b) {
    int t = (int)std::max(0.0, sec);
    if (t >= 3600) sprintf(b, "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60);
    else sprintf(b, "%d:%02d", t / 60, t % 60);
}

static void showBar(App& s, double secs) { s.barUntil = std::max(s.barUntil, nowS() + secs); }

static void pollServer(App& s) {
    if (!s.rx) return;
    const double t = nowS();
    proto::StatusMsg st;
    uint32_t q = s.rx->status(st);
    if (q != s.stSeq) {
        s.stSeq = q;
        s.stTime = t;
        st.name[sizeof(st.name) - 1] = 0;
        if (st.name[0] == '!' && strcmp(st.name, s.st.name) != 0) { s.toast = st.name + 1; s.toastUntil = t + 5; showBar(s, 5); }
        // barra: inicio do video, pausa/play e pulos de tempo
        if (st.mode == 1 && st.hasVideo) {
            if (s.lastMode != 1) showBar(s, 5);
            if (s.lastPaused >= 0 && (int)st.paused != s.lastPaused) showBar(s, 4);
            if (s.lastPos >= 0 && !st.paused) {
                double expect = s.lastPos + (t - s.lastPosT);
                if (fabs(st.pos - expect) > 2.0) showBar(s, 4);
            }
        }
        s.lastMode = st.mode;
        s.lastPaused = st.paused;
        s.lastPos = st.pos;
        s.lastPosT = t;
        s.st = st;
    }
    std::string txt;
    q = s.rx->subTracks(txt);
    if (q != s.subSeq) {
        s.subSeq = q;
        s.subNames.clear();
        size_t a = 0, b;
        while ((b = txt.find('\n', a)) != std::string::npos) { s.subNames.push_back(txt.substr(a, b - a)); a = b + 1; }
    }
    q = s.rx->listing(txt);
    if (q != s.listSeq) {
        s.listSeq = q;
        s.browseLoading = false;
        s.entries.clear();
        size_t a = 0, b;
        bool first = true;
        while ((b = txt.find('\n', a)) != std::string::npos) {
            std::string line = txt.substr(a, b - a);
            a = b + 1;
            if (first) { s.browsePath = line; first = false; continue; }
            if (line.empty()) continue;
            if (line[0] == '!') { s.entries.push_back({'!', line.substr(1), "", ""}); continue; }
            std::vector<std::string> f;
            size_t x = 0, y;
            while ((y = line.find('\t', x)) != std::string::npos) { f.push_back(line.substr(x, y - x)); x = y + 1; }
            f.push_back(line.substr(x));
            if (f.size() >= 3) s.entries.push_back({f[0][0], f[1], f[2], f.size() > 3 ? f[3] : ""});
        }
        if (s.menuOpen && s.page == 5) { s.sel = 0; s.scroll = 0; }
    }
    std::vector<uint8_t> amb;
    q = s.rx->ambient(amb);
    if (q != s.ambSeq && amb.size() >= sizeof(proto::AmbientHdr)) {
        s.ambSeq = q;
        proto::AmbientHdr h;
        memcpy(&h, amb.data(), sizeof(h));
        float r[4] = {h.rect[0] / 65535.f, h.rect[1] / 65535.f, h.rect[2] / 65535.f, h.rect[3] / 65535.f};
        if (r[2] - r[0] > 0.2f && r[3] - r[1] > 0.2f) memcpy(s.contentRect, r, sizeof(r));
        if (h.w >= 64 && h.w <= proto::kAmbMaxW && h.h == h.w / 2 && amb.size() >= sizeof(h) + (size_t)h.w * h.h * 3) {
            if (!s.ambTex || s.ambW != h.w) {  // resolucao mudou: recria a textura
                if (s.ambTex) glDeleteTextures(1, &s.ambTex);
                glGenTextures(1, &s.ambTex);
                glBindTexture(GL_TEXTURE_2D, s.ambTex);
                glTexStorage2D(GL_TEXTURE_2D, 1, s.srgbSwapchain ? GL_SRGB8 : GL_RGB8, h.w, h.h);
                s.ambW = h.w;
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            }
            glBindTexture(GL_TEXTURE_2D, s.ambTex);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, h.w, h.h, GL_RGB, GL_UNSIGNED_BYTE,
                            amb.data() + sizeof(h));
            s.ambValid = true;
        }
    }
    if (s.set.bars == 0) { s.contentRect[0] = s.contentRect[1] = 0; s.contentRect[2] = s.contentRect[3] = 1; }
}

// ---------------------------------------------------------------- menu

enum Page { P_MAIN, P_IMAGE, P_AMBIENT, P_SUBS, P_PERF, P_BROWSER, P_MODE };
static const int kResW[] = {7680, 5120, 3840}, kResH[] = {2160, 1440, 1080};
static const char* kResName[] = {"7680x2160 (4K por olho)", "5120x1440 (1440p por olho)", "3840x1080 (1080p por olho)"};
static const int kFpsOpts[] = {60, 72, 90};
static const char* kPageTitles[] = {"Depth3D", "Ajustes de imagem", "Extensão ambiente", "Legendas", "Fonte, desempenho e rede",
                                    "Arquivos de mídia", "Modo do servidor"};

struct Item {
    std::string label, value;
    std::function<void(int)> adjust;   // esquerda/direita
    std::function<void()> activate;    // A
    bool dim = false;
};

static void openPage(App& s, int p) {
    s.pageStack.push_back(s.page);
    s.selStack.push_back(s.sel);
    s.page = p;
    s.sel = 0;
    s.scroll = 0;
}
static void back(App& s) {
    if (s.pageStack.empty()) { s.menuOpen = false; return; }
    s.page = s.pageStack.back();
    s.sel = s.selStack.back();
    s.pageStack.pop_back();
    s.selStack.pop_back();
    s.scroll = 0;
}
static void browse(App& s, const std::string& path) {
    if (!s.rx) return;
    s.rx->sendCommand(proto::CMD_LIST, 0, path.data(), (int)path.size());
    s.browseLoading = true;
}

static std::string pct(float v) { char b[16]; sprintf(b, "%+d%%", (int)lroundf(v * 100)); return b; }
static std::string num(float v) { char b[16]; sprintf(b, "%.2f", v); return b; }

static std::vector<Item> buildItems(App& s) {
    std::vector<Item> it;
    Settings& t = s.set;
    auto slider = [&](const char* name, float* v, float mn, float mx, float step, std::function<std::string(float)> fmt) {
        it.push_back({name, fmt(*v), [=, &s](int d) { *v = clampf(*v + d * step, mn, mx); s.settingsDirty = true; }, nullptr});
    };
    const bool video = s.st.hasVideo != 0;
    switch (s.page) {
        case P_MAIN:
            it.push_back({"Arquivos de mídia", "»", nullptr, [&s] { openPage(s, P_BROWSER); if (s.entries.empty()) browse(s, ""); }});
            if (s.st.mode == 1)
                it.push_back({"Ir para a área de trabalho", "", nullptr, [&s] { s.rx->sendCommand(proto::CMD_DESKTOP); s.menuOpen = false; }});
            else if (video)
                it.push_back({"Voltar ao vídeo", "", nullptr, [&s] { s.rx->sendCommand(proto::CMD_RESUME); s.menuOpen = false; }});
            if (video)
                it.push_back({"Fechar o vídeo", "", nullptr, [&s] { s.rx->sendCommand(proto::CMD_STOP_VIDEO); }});
            it.push_back({"Modo do servidor", "»", nullptr, [&s] {
                // comeca com a configuracao atual do servidor
                for (int i = 0; i < 3; ++i) if (s.st.cfgW == kResW[i]) s.set.srvRes = i;
                if (s.st.cfgFps) s.set.srvFps = s.st.cfgFps;
                if (s.st.cfgMbps) s.set.srvMbps = s.st.cfgMbps;
                s.set.srvInput = s.st.input;
                openPage(s, P_MODE);
            }});
            it.push_back({"Ajustes de imagem", "»", nullptr, [&s] { openPage(s, P_IMAGE); }});
            it.push_back({"Extensão ambiente", "»", nullptr, [&s] { openPage(s, P_AMBIENT); }});
            if (video) it.push_back({"Legendas", "»", nullptr, [&s] { openPage(s, P_SUBS); }});
            it.push_back({"Fonte, desempenho e rede", "»", nullptr, [&s] { openPage(s, P_PERF); }});
            it.push_back({"Fechar menu", "", nullptr, [&s] { s.menuOpen = false; }});
            break;
        case P_IMAGE: {
            slider("Brilho", &t.bright, -0.5f, 0.5f, 0.02f, pct);
            slider("Contraste", &t.contrast, 0.5f, 1.5f, 0.02f, [](float v) { return pct(v - 1); });
            slider("Saturação", &t.sat, 0.f, 2.f, 0.05f, [](float v) { return pct(v - 1); });
            slider("Gama", &t.gamma, 0.5f, 2.f, 0.05f, num);
            slider("Nitidez", &t.sharp, 0.f, 1.f, 0.05f, [](float v) { return v < 0.01f ? std::string("Desligada") : pct(v).substr(1); });
            std::string bv = t.bars < 0 ? "Automático" : (t.bars == 0 ? "Desligado" : "Cortar " + std::to_string(t.bars) + "%");
            it.push_back({"Barras pretas", bv, [&s](int d) {
                int& b = s.set.bars;
                b = std::max(-1, std::min(40, b + d * (b >= 1 && b + d >= 1 ? 2 : 1)));
                if (b == 2 && d < 0) b = 1;
                s.settingsDirty = true;
            }, nullptr});
            it.push_back({"Restaurar padrões", "", nullptr, [&s] {
                Settings d;
                s.set.bright = d.bright; s.set.contrast = d.contrast; s.set.sat = d.sat; s.set.gamma = d.gamma;
                s.set.sharp = d.sharp; s.set.bars = d.bars;
                s.settingsDirty = true;
            }});
            break;
        }
        case P_AMBIENT:
            it.push_back({"Fundo (botão A)", kBgNames[t.bg], [&s](int d) { s.set.bg = (s.set.bg + d + kNumBg) % kNumBg; s.settingsDirty = true; }, nullptr});
            {
                static const int kHz[] = {0, 1, 2, 5, 10, 15, 30, 45, 60};
                int hi = 0;
                for (int k = 0; k < 9; ++k) if (kHz[k] == t.ambHz) hi = k;
                std::string hv = t.ambHz ? std::to_string(t.ambHz) + " por segundo" : "Automático";
                // banda aproximada: RGB do panorama x taxa
                const int aw = proto::ambWidth(t.ambRes);
                const double mbps = aw * (aw / 2) * 3.0 * 8 * (t.ambHz ? t.ambHz : 0) / 1e6;
                if (mbps >= 1) hv += " (~" + std::to_string((int)lround(mbps)) + " Mbps)";
                it.push_back({"Atualização", hv, [&s, hi](int d) {
                    static const int kHz2[] = {0, 1, 2, 5, 10, 15, 30, 45, 60};
                    s.set.ambHz = kHz2[std::max(0, std::min(8, hi + d))];
                    s.settingsDirty = true;
                }, nullptr});
            }
            it.push_back({"Cores", t.ambMode ? "Invertidas" : "Da borda",
                          [&s](int) { s.set.ambMode ^= 1; s.settingsDirty = true; }, nullptr});
            {
                static const char* kLum[] = {"Normal", "Inverso do mais escuro", "Média da tela"};
                it.push_back({"Brilho", kLum[std::max(0, std::min(2, t.ambLum))],
                              [&s](int d) { s.set.ambLum = (s.set.ambLum + d + 3) % 3; s.settingsDirty = true; }, nullptr});
            }
            slider("Intensidade", &t.ambBright, 0.f, 1.5f, 0.05f, [](float v) { return pct(v).substr(1); });
            slider("Desfoque", &t.ambBlur, 0.f, 1.f, 0.05f, [](float v) { return pct(v).substr(1); });
            it.push_back({"Resolução", std::to_string(proto::ambWidth(t.ambRes)) + "x" + std::to_string(proto::ambWidth(t.ambRes) / 2),
                          [&s](int d) { s.set.ambRes = std::max(0, std::min(3, s.set.ambRes + d)); s.settingsDirty = true; }, nullptr});
            break;
        case P_SUBS:
            it.push_back({"Desligadas", s.st.subTrack < 0 ? "(ativa)" : "", nullptr, [&s] { s.rx->sendCommand(proto::CMD_SUB_SET, -1); }});
            for (int i = 0; i < (int)s.subNames.size(); ++i)
                it.push_back({s.subNames[i], s.st.subTrack == i ? "(ativa)" : "", nullptr, [&s, i] { s.rx->sendCommand(proto::CMD_SUB_SET, i); }});
            it.push_back({"Tamanho", std::to_string(t.subSize) + "%", [&s](int d) {
                s.set.subSize = std::max(50, std::min(200, s.set.subSize + d * 10)); s.settingsDirty = true; }, nullptr});
            break;
        case P_PERF:
            it.push_back({"Fonte da área de trabalho",
                          s.st.input ? (s.st.gameLive ? "Jogo (ReShade) ativo" : "Jogo: sem add-on") : "IA (2D para 3D)",
                          [&s](int) { s.rx->sendCommand(proto::CMD_INPUT_MODE, s.st.input ? 0 : 1); },
                          [&s] { s.rx->sendCommand(proto::CMD_INPUT_MODE, s.st.input ? 0 : 1); }});
            if (s.st.input) {
                it.push_back({"Jogo: curva de profundidade", "« »",
                              [&s](int d) { s.rx->sendCommand(proto::CMD_GAME_DEPTH, d > 0 ? 1 : 2); }, nullptr});
                it.push_back({"Jogo: depth invertido (auto/sim/não)", "", nullptr,
                              [&s] { s.rx->sendCommand(proto::CMD_GAME_DEPTH, 3); }});
                it.push_back({"Jogo: virar o depth", "", nullptr, [&s] { s.rx->sendCommand(proto::CMD_GAME_DEPTH, 4); }});
            }
            it.push_back({"NVIDIA Optical Flow", s.st.flowOk ? (t.flow ? "Ligado" : "Desligado") : "Indisponível no PC",
                          [&s](int) { s.set.flow ^= 1; s.settingsDirty = true; }, [&s] { s.set.flow ^= 1; s.settingsDirty = true; }});
            it.push_back({"IA de profundidade", t.aiEvery == 1 ? "Todo frame" : "A cada " + std::to_string(t.aiEvery) + " frames",
                          [&s](int d) { s.set.aiEvery = std::max(1, std::min(4, s.set.aiEvery + d)); s.settingsDirty = true; }, nullptr,
                          !t.flow});
            it.push_back({"Mostrar latência", t.hud ? "Sim" : "Não", [&s](int) { s.set.hud ^= 1; s.settingsDirty = true; },
                          [&s] { s.set.hud ^= 1; s.settingsDirty = true; }});
            it.push_back({"Wi-Fi baixa latência", t.wifiLL ? (s.wifiLock ? (s.wifiLowLatency ? "Ligado" : "Alto desempenho") : "Falhou") : "Desligado",
                          [&s](int) { s.set.wifiLL ^= 1; wifiSet(s, s.set.wifiLL); s.settingsDirty = true; },
                          [&s] { s.set.wifiLL ^= 1; wifiSet(s, s.set.wifiLL); s.settingsDirty = true; }});
            break;
        case P_MODE: {
            char cur[96];
            snprintf(cur, sizeof(cur), "%dx%d @ %d fps, %d Mbps", s.st.cfgW, s.st.cfgH, s.st.cfgFps, s.st.cfgMbps);
            it.push_back({"Atual", s.st.cfgW ? cur : "?", nullptr, nullptr, true});
            it.push_back({"Resolução", kResName[t.srvRes], [&s](int d) { s.set.srvRes = (s.set.srvRes + 3 - d) % 3; s.settingsDirty = true; }, nullptr});
            it.push_back({"Taxa de quadros", std::to_string(t.srvFps) + " fps", [&s](int d) {
                int i = 0;
                for (int k = 0; k < 3; ++k) if (kFpsOpts[k] == s.set.srvFps) i = k;
                s.set.srvFps = kFpsOpts[std::max(0, std::min(2, i + d))];
                s.settingsDirty = true;
            }, nullptr});
            it.push_back({"Bitrate máximo", std::to_string(t.srvMbps) + " Mbps", [&s](int d) {
                s.set.srvMbps = std::max(30, std::min(400, s.set.srvMbps + d * 10)); s.settingsDirty = true; }, nullptr});
            it.push_back({"Fonte", t.srvInput ? "Jogo (ReShade)" : "IA (2D para 3D)", [&s](int) { s.set.srvInput ^= 1; s.settingsDirty = true; }, nullptr});
            it.push_back({"Predefinição: filmes/desktop", "7680x2160, 60, 150", nullptr, [&s] {
                s.set.srvRes = 0; s.set.srvFps = 60; s.set.srvMbps = 150; s.set.srvInput = 0; s.settingsDirty = true; }});
            it.push_back({"Predefinição: jogos", "5120x1440, 90, 180, ReShade", nullptr, [&s] {
                s.set.srvRes = 1; s.set.srvFps = 90; s.set.srvMbps = 180; s.set.srvInput = 1; s.settingsDirty = true; }});
            it.push_back({"Aplicar (reinicia o servidor)", "", nullptr, [&s] {
                proto::RestartCfg r{};
                r.w = (uint16_t)kResW[s.set.srvRes];
                r.h = (uint16_t)kResH[s.set.srvRes];
                r.fps = (uint8_t)s.set.srvFps;
                r.mbps = (uint16_t)s.set.srvMbps;
                r.input = (uint8_t)s.set.srvInput;
                s.rx->sendCommand(proto::CMD_RESTART, 0, &r, sizeof(r));
                s.toast = "Reiniciando o servidor...";
                s.toastUntil = nowS() + 6;
                s.menuOpen = false;
            }});
            break;
        }
        case P_BROWSER:
            if (s.browseLoading && s.entries.empty()) { it.push_back({"Carregando...", "", nullptr, nullptr, true}); break; }
            if (!s.rx || !s.rx->connected()) { it.push_back({"Sem conexão com o PC", "", nullptr, nullptr, true}); break; }
            for (auto& e : s.entries) {
                Item x;
                if (e.type == 'U') { x.label = "«  Voltar"; x.activate = [&s, p = e.path] { browse(s, p); }; }
                else if (e.type == 'D') { x.label = "»  " + e.label; x.activate = [&s, p = e.path] { browse(s, p); }; }
                else if (e.type == 'F') {
                    x.label = e.label;
                    int mb = atoi(e.info.c_str());
                    char b[32];
                    if (mb >= 1024) sprintf(b, "%.1f GB", mb / 1024.0); else sprintf(b, "%d MB", mb);
                    x.value = b;
                    x.activate = [&s, p = e.path] {
                        s.rx->sendCommand(proto::CMD_OPEN, 0, p.data(), (int)p.size());
                        s.menuOpen = false;
                    };
                } else { x.label = e.label; x.dim = true; }
                it.push_back(std::move(x));
            }
            if (it.empty()) it.push_back({"Pasta vazia", "", nullptr, nullptr, true});
            break;
    }
    return it;
}

static constexpr int kRowH = 64, kRows = 12, kListY = 150;

static void menuInput(App& s, const XrVector2f& r, const XrVector2f& l, bool a, bool b) {
    const double t = nowS();
    std::vector<Item> items = buildItems(s);
    if (items.empty()) return;
    s.sel = std::max(0, std::min((int)items.size() - 1, s.sel));
    // cima/baixo com repeticao (qualquer analogico)
    float vy = fabsf(r.y) > fabsf(l.y) ? r.y : l.y;
    int nd = vy > 0.6f ? -1 : (vy < -0.6f ? 1 : 0);
    if (nd != 0 && (nd != s.navDir || t >= s.navT)) {
        s.navT = t + (nd != s.navDir ? 0.35 : 0.09);
        s.sel = (s.sel + nd + (int)items.size()) % (int)items.size();
    }
    s.navDir = nd;
    float vx = fabsf(r.x) > fabsf(l.x) ? r.x : l.x;
    int ad = vx > 0.6f ? 1 : (vx < -0.6f ? -1 : 0);
    if (ad != 0 && (ad != s.adjDir || t >= s.adjT)) {
        s.adjT = t + (ad != s.adjDir ? 0.35 : 0.07);
        Item& it = items[s.sel];
        if (it.adjust && !it.dim) it.adjust(ad);
        else if (ad > 0 && it.activate && !it.adjust && it.value == "»") it.activate();
    }
    s.adjDir = ad;
    if (a && !s.prevMA) {
        Item& it = items[s.sel];
        if (it.activate && !it.dim) it.activate();
    }
    if (b && !s.prevMB) {
        if (s.page == P_BROWSER && !s.entries.empty() && s.entries[0].type == 'U' && !s.browsePath.empty())
            browse(s, s.entries[0].path);
        else back(s);
    }
    s.prevMA = a;
    s.prevMB = b;
    if (s.sel < s.scroll) s.scroll = s.sel;
    if (s.sel >= s.scroll + kRows) s.scroll = s.sel - kRows + 1;
}

static bool acquireUi(XrSwapchain sc, uint32_t& idx) {
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(sc, &ai, &idx))) return false;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(sc, &wi);
    return true;
}
static void releaseUi(XrSwapchain sc) {
    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(sc, &ri);
}

static void renderMenu(App& s) {
    uint32_t idx;
    if (!acquireUi(s.menuSc, idx)) return;
    glBindFramebuffer(GL_FRAMEBUFFER, s.uiFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.menuImgs[idx].image, 0);
    Ui& u = s.ui;
    u.begin(s.uiFbo, App::kMenuW, App::kMenuH, s.srgbSwapchain);
    const float W = App::kMenuW, H = App::kMenuH;
    u.rect(0, 0, W, H, 0x101418E8);
    u.rect(0, 0, W, 110, 0x1B2A3AF0);
    std::string title = kPageTitles[s.page];
    if (s.page == P_BROWSER && !s.browsePath.empty()) title = s.browsePath;
    u.text(36, 72, title, 44, 0xFFFFFFFF, W - 72);
    std::vector<Item> items = buildItems(s);
    for (int i = s.scroll; i < (int)items.size() && i < s.scroll + kRows; ++i) {
        const float y = kListY + (i - s.scroll) * kRowH;
        const Item& it = items[i];
        if (i == s.sel) u.rect(16, y, W - 32, kRowH - 6, 0x2F6FD0FF);
        const uint32_t col = it.dim ? 0x8A8F99FF : 0xF2F4F8FF;
        float vw = it.value.empty() ? 0 : u.textWidth(it.value, 34);
        u.text(40, y + 44, it.label, 36, col, W - 120 - vw);
        if (!it.value.empty()) {
            if (it.adjust && i == s.sel) {
                u.text(W - 76 - vw - 34, y + 44, "«", 36, 0xFFFFFFC0);
                u.text(W - 60, y + 44, "»", 36, 0xFFFFFFC0);
            }
            u.text(W - 76 - vw + (it.adjust && i == s.sel ? 0 : 20), y + 44, it.value, 34, col);
        }
    }
    if ((int)items.size() > kRows) {  // barra de rolagem
        const float total = kRows * kRowH, h = total * kRows / items.size();
        const float y = kListY + total * s.scroll / items.size();
        u.rect(W - 10, y, 6, h, 0xFFFFFF60);
    }
    u.rect(0, H - 80, W, 80, 0x0C0F12F0);
    u.text(36, H - 28, "A: escolher   B: voltar   « »: ajustar   clique do analógico: fechar", 28, 0xA9B2C0FF, W - 72);
    u.end();
    releaseUi(s.menuSc);
}

static void renderHud(App& s) {
    const double t = nowS();
    if (t - s.latT >= 0.5) {  // media a cada meio segundo
        const double dt = s.latT > 0 ? t - s.latT : 0.5;
        s.latShown = s.latN ? (int)lround(s.latSum / s.latN + s.displayMs) : -1;
        s.fpsShown = (int)lround(s.frames / dt);
        s.latSum = 0; s.latN = 0; s.frames = 0;
        s.latT = t;
        s.hudDirty = true;
    }
    if (!s.hudDirty) return;
    s.hudDirty = false;
    uint32_t idx;
    if (!acquireUi(s.hudSc, idx)) return;
    glBindFramebuffer(GL_FRAMEBUFFER, s.uiFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.hudImgs[idx].image, 0);
    Ui& u = s.ui;
    u.begin(s.uiFbo, App::kHudW, App::kHudH, s.srgbSwapchain);
    u.rect(0, 0, App::kHudW, App::kHudH, 0x000000A0);
    char b[160];
    const int rtt = s.rx ? s.rx->rttMs() : -1;
    if (s.latShown >= 0)
        snprintf(b, sizeof(b), "Latência: %d ms  |  %d fps  |  ping %d ms", s.latShown, s.fpsShown, rtt);
    else
        snprintf(b, sizeof(b), "Latência: medindo...  |  %d fps", s.fpsShown);
    const uint32_t col = s.latShown < 0 ? 0xFFFFFFFF : (s.latShown <= 40 ? 0x7CFF8AFF : (s.latShown <= 70 ? 0xFFE070FF : 0xFF8070FF));
    u.text(20, 50, b, 38, col, App::kHudW - 40);
    u.end();
    releaseUi(s.hudSc);
}

static void renderBar(App& s) {
    uint32_t idx;
    if (!acquireUi(s.barSc, idx)) return;
    glBindFramebuffer(GL_FRAMEBUFFER, s.uiFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.barImgs[idx].image, 0);
    Ui& u = s.ui;
    const float W = App::kBarW, H = App::kBarH;
    u.begin(s.uiFbo, App::kBarW, App::kBarH, s.srgbSwapchain);
    u.rect(0, 0, W, H, 0x000000B8);
    const double t = nowS();
    if (!s.toast.empty() && t < s.toastUntil) {
        u.text(30, 72, s.toast, 40, 0xFFB0A0FF, W - 60);
    } else {
        // posicao estimada entre os status (4x por segundo) para a barra andar suave
        double pos = s.st.pos + (s.st.paused ? 0.0 : std::min(1.0, t - s.stTime));
        double dur = std::max(0.1, (double)s.st.dur);
        if (s.st.paused) {  // icone de pausa
            u.rect(30, 26, 12, 40, 0xFFFFFFFF);
            u.rect(52, 26, 12, 40, 0xFFFFFFFF);
        } else {
            u.tri(32, 24, 32, 68, 68, 46, 0xFFFFFFFF);
        }
        char a[16], b[16];
        fmtTime(pos, a);
        fmtTime(dur, b);
        std::string tm = std::string(a) + " / " + b;
        float tw = u.textWidth(tm, 34);
        u.text(W - 30 - tw, 60, tm, 34, 0xFFFFFFFF);
        u.text(96, 60, s.st.name, 34, 0xE0E4EAFF, W - 160 - tw);
        const float bx = 30, by = 88, bw = W - 60, bh = 10;
        u.rect(bx, by, bw, bh, 0xFFFFFF40);
        float f = (float)std::min(1.0, std::max(0.0, pos / dur));
        u.rect(bx, by, bw * f, bh, 0x3D8BFFFF);
        u.rect(bx + bw * f - 4, by - 6, 8, bh + 12, 0xFFFFFFFF);
    }
    u.end();
    releaseUi(s.barSc);
}

// ---------------------------------------------------------------- controles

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
    const bool cr = btn(s.actClickR), cl = btn(s.actClickL);
    if (cr && !s.prevClickR) {
        s.menuOpen = !s.menuOpen;
        if (s.menuOpen) { s.page = P_MAIN; s.sel = 0; s.scroll = 0; s.pageStack.clear(); s.selStack.clear(); }
        s.prevMA = a;  // nao dispara o A que ja estava apertado
        s.prevMB = b;
        s.navDir = s.adjDir = 2;
    }
    if (cl && !s.prevClickL && s.rx) {  // area de trabalho <-> video
        if (s.st.mode == 1) s.rx->sendCommand(proto::CMD_DESKTOP);
        else if (s.st.hasVideo) s.rx->sendCommand(proto::CMD_RESUME);
    }
    s.prevClickR = cr;
    s.prevClickL = cl;

    if (x && !s.prevX && s.rx) { s.rx->sendCommand(proto::CMD_PLAY_PAUSE); showBar(s, 4); }
    if (y && !s.prevY && s.rx) s.rx->sendCommand(proto::CMD_TOGGLE_2D);
    s.prevX = x;
    s.prevY = y;

    if (s.menuOpen) {
        menuInput(s, r, l, a, b);
        s.prevA = a;
        s.prevB = b;
        if (s.settingsDirty) { saveSettings(s); s.settingsDirty = false; }
        return;
    }
    // analogico esquerdo para os lados: pula 10 s (um pulo por empurrao)
    if (fabsf(l.x) > 0.7f && s.seekArmed && s.rx) {
        s.rx->sendCommand(proto::CMD_SEEK, l.x > 0 ? 10 : -10);
        s.seekArmed = false;
        showBar(s, 4);
    }
    if (fabsf(l.x) < 0.3f) s.seekArmed = true;
    bool moving = false;
    if (r.y != 0) { s.set.width = clampf(s.set.width * expf(r.y * dt * 0.9f), 0.8f, 12.f); moving = true; }
    if (r.x != 0 && s.hasCylinder) { s.set.curve = clampf(s.set.curve + r.x * dt * 0.5f, 0.f, 1.f); moving = true; }
    if (l.y != 0) { s.set.distance = clampf(s.set.distance - l.y * dt * 1.2f, 0.6f, 8.f); moving = true; }
    if (a && !s.prevA) { s.set.bg = (s.set.bg + 1) % kNumBg; s.settingsDirty = true; }
    if (b && !s.prevB) {
        Settings d;
        s.set.width = d.width; s.set.distance = d.distance; s.set.curve = d.curve;
        s.settingsDirty = true;
    }
    s.prevA = a;
    s.prevB = b;
    if (moving) s.settingsDirty = true;
    else if (s.settingsDirty) { saveSettings(s); s.settingsDirty = false; }  // salva ao soltar
}

// ---------------------------------------------------------------- fundo (cor solida ou esfera ambiente)

static bool renderBackground(App& s, const XrView* views) {
    const bool ambient = s.set.bg == 2 && s.ambValid && s.ambTex;
    if (!ambient && s.bgRendered == s.set.bg) return true;
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(s.bgSwapchain, &ai, &idx))) return false;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(s.bgSwapchain, &wi);
    glBindFramebuffer(GL_FRAMEBUFFER, s.bgFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.bgImages[idx].image, 0);
    glDisable(GL_BLEND);
    if (ambient) {
        glUseProgram(s.ambProg);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, s.ambTex);
        glBindVertexArray(s.vao);
        for (int e = 0; e < 2; ++e) {
            glViewport(e * App::kBgEye, 0, App::kBgEye, App::kBgEye);
            const XrFovf& f = views[e].fov;
            glUniform4f(s.locAmbTan, tanf(f.angleLeft), tanf(f.angleRight), tanf(f.angleDown), tanf(f.angleUp));
            const XrQuaternionf& q = views[e].pose.orientation;
            glUniform4f(s.locAmbQ, q.x, q.y, q.z, q.w);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        s.bgRendered = -1;
    } else {
        const int bi = s.set.bg < 2 ? s.set.bg : 0;
        glViewport(0, 0, 2 * App::kBgEye, App::kBgEye);
        const float* c = kBgColors[bi];
        auto lin = [&](float v) { return s.srgbSwapchain ? powf(v, 2.2f) : v; };
        glClearColor(lin(c[0]), lin(c[1]), lin(c[2]), 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        s.bgRendered = s.set.bg;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(s.bgSwapchain, &ri);
    return true;
}

static void renderFrame(App& s) {
    XrFrameWaitInfo fwi{XR_TYPE_FRAME_WAIT_INFO};
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    if (XR_FAILED(xrWaitFrame(s.session, &fwi, &fs))) return;
    XrFrameBeginInfo fbi{XR_TYPE_FRAME_BEGIN_INFO};
    xrBeginFrame(s.session, &fbi);

    handleInput(s, fs.predictedDisplayPeriod * 1e-9f);
    // ate a imagem aparecer: em media meio periodo esperando a tela + 1 periodo do compositor (estimativa)
    s.displayMs = fs.predictedDisplayPeriod * 1.5e-6;
    pollServer(s);
    sendPic(s);
    if (updateVideoTexture(s)) renderToSwapchain(s);

    XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView pviews[2];
    XrCompositionLayerQuad quads[2], barQuad{XR_TYPE_COMPOSITION_LAYER_QUAD}, menuQuad{XR_TYPE_COMPOSITION_LAYER_QUAD};
    XrCompositionLayerQuad hudQuad{XR_TYPE_COMPOSITION_LAYER_QUAD};
    XrCompositionLayerCylinderKHR cyls[2];
    const XrCompositionLayerBaseHeader* layers[7];
    uint32_t layerCount = 0;
    if (fs.shouldRender) {
        XrViewLocateInfo vli{XR_TYPE_VIEW_LOCATE_INFO};
        vli.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        vli.displayTime = fs.predictedDisplayTime;
        vli.space = s.space;
        XrViewState vs{XR_TYPE_VIEW_STATE};
        XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
        uint32_t nv = 0;
        if (XR_SUCCEEDED(xrLocateViews(s.session, &vli, &vs, 2, &nv, views)) && nv == 2 && renderBackground(s, views)) {
            for (int e = 0; e < 2; ++e) {
                pviews[e] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
                pviews[e].pose = views[e].pose;
                pviews[e].fov = views[e].fov;
                pviews[e].subImage.swapchain = s.bgSwapchain;
                pviews[e].subImage.imageRect = {{e * App::kBgEye, 0}, {App::kBgEye, App::kBgEye}};
            }
            proj.space = s.space;
            proj.viewCount = 2;
            proj.views = pviews;
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&proj;
        }

        ScreenGeo g{};
        if (s.hasContent) {
            g = screenGeo(s);
            const bool mono = s.dec->mono();  // 2D: a imagem inteira vai para os dois olhos
            const bool curved = s.hasCylinder && s.set.curve > 0.01f;
            for (int eye = 0; eye < 2; ++eye) {
                XrSwapchainSubImage sub{};
                sub.swapchain = s.swapchain;
                sub.imageRect.offset = {(mono ? 0 : eye * g.eyeW) + g.cx, g.cy};
                sub.imageRect.extent = {g.cw, g.ch};
                const XrEyeVisibility vis = eye == 0 ? XR_EYE_VISIBILITY_LEFT : XR_EYE_VISIBILITY_RIGHT;
                if (curved) {
                    // Arco de comprimento = largura; o ponto central fica na distancia escolhida.
                    const float angle = s.set.curve * kMaxCurveRad;
                    const float radius = g.width / angle;
                    XrCompositionLayerCylinderKHR& c = cyls[eye];
                    c = {XR_TYPE_COMPOSITION_LAYER_CYLINDER_KHR};
                    c.space = s.space;
                    c.eyeVisibility = vis;
                    c.subImage = sub;
                    c.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    c.pose.position = {0.f, 0.f, radius - s.set.distance};
                    c.radius = radius;
                    c.centralAngle = angle;
                    c.aspectRatio = g.width / g.height;
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&c;
                } else {
                    XrCompositionLayerQuad& q = quads[eye];
                    q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
                    q.space = s.space;
                    q.eyeVisibility = vis;
                    q.subImage = sub;
                    q.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    q.pose.position = {0.f, 0.f, -s.set.distance};
                    q.size = {g.width, g.height};
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&q;
                }
            }
        }

        // Barra de andamento: na parte de baixo da tela, um pouco a frente dela
        const double t = nowS();
        const bool barOn = (s.st.mode == 1 && s.st.hasVideo && (s.st.paused || t < s.barUntil)) ||
                           (!s.toast.empty() && t < s.toastUntil);
        if (barOn && !s.menuOpen) {
            renderBar(s);
            const float sw = s.hasContent ? g.width : s.set.width, sh = s.hasContent ? g.height : s.set.width * 0.5625f;
            const float bw = sw * 0.62f, bh = bw * App::kBarH / App::kBarW;
            barQuad.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            barQuad.space = s.space;
            barQuad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            barQuad.subImage.swapchain = s.barSc;
            barQuad.subImage.imageRect = {{0, 0}, {App::kBarW, App::kBarH}};
            barQuad.pose.orientation = {0.f, 0.f, 0.f, 1.f};
            barQuad.pose.position = {0.f, -sh * 0.5f + bh * 0.5f + sh * 0.04f, -s.set.distance + 0.02f};
            barQuad.size = {bw, bh};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&barQuad;
        }
        if (s.set.hud) {  // latencia: acima da tela, a esquerda
            renderHud(s);
            const float sw = s.hasContent ? g.width : s.set.width, sh = s.hasContent ? g.height : s.set.width * 0.5625f;
            const float hw = std::max(0.5f, sw * 0.32f), hh = hw * App::kHudH / App::kHudW;
            hudQuad.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            hudQuad.space = s.space;
            hudQuad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            hudQuad.subImage.swapchain = s.hudSc;
            hudQuad.subImage.imageRect = {{0, 0}, {App::kHudW, App::kHudH}};
            hudQuad.pose.orientation = {0.f, 0.f, 0.f, 1.f};
            hudQuad.pose.position = {-sw * 0.5f + hw * 0.5f, sh * 0.5f + hh * 0.7f, -s.set.distance + 0.02f};
            hudQuad.size = {hw, hh};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&hudQuad;
        }
        if (s.menuOpen) {
            renderMenu(s);
            menuQuad.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            menuQuad.space = s.space;
            menuQuad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            menuQuad.subImage.swapchain = s.menuSc;
            menuQuad.subImage.imageRect = {{0, 0}, {App::kMenuW, App::kMenuH}};
            menuQuad.pose.orientation = {0.f, 0.f, 0.f, 1.f};
            const float md = std::min(1.3f, s.set.distance - 0.1f);
            menuQuad.pose.position = {0.f, -0.05f, -md};
            menuQuad.size = {md * 0.7f, md * 0.7f};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&menuQuad;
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

    s.settingsPath = std::string(app->activity->internalDataPath) + "/settings2.txt";
    loadSettings(s);
    if (!initXr(s)) {
        LOG("Falha ao iniciar OpenXR");
        ANativeActivity_finish(app->activity);
        app->activity->vm->DetachCurrentThread();
        return;
    }
    if (s.set.wifiLL) wifiSet(s, true);

    Receiver rx;
    rx.start();
    s.rx = &rx;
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
        if (s.sessionRunning) renderFrame(s);
    }

    dec.stop();
    rx.stop();
    wifiSet(s, false);
    if (s.curEglImage != EGL_NO_IMAGE_KHR) pDestroyImage(s.display, s.curEglImage);
    if (s.curImage) AImage_delete(s.curImage);
    if (s.settingsDirty) saveSettings(s);
    if (s.menuSc) xrDestroySwapchain(s.menuSc);
    if (s.barSc) xrDestroySwapchain(s.barSc);
    if (s.hudSc) xrDestroySwapchain(s.hudSc);
    if (s.bgSwapchain) xrDestroySwapchain(s.bgSwapchain);
    if (s.swapchain) xrDestroySwapchain(s.swapchain);
    if (s.space) xrDestroySpace(s.space);
    if (s.session) xrDestroySession(s.session);
    if (s.instance) xrDestroyInstance(s.instance);
    app->activity->vm->DetachCurrentThread();
}
