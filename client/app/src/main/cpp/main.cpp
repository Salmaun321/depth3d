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
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "decoder.h"
#include "net.h"
#include "protocol.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)
#define XR(x)                                                                \
    do {                                                                     \
        XrResult r__ = (x);                                                  \
        if (XR_FAILED(r__)) { LOG("%s falhou: %d", #x, r__); return false; } \
    } while (0)

constexpr bool kFlipVertical = false;  // inverta se a imagem aparecer de cabeca para baixo

// ---- Ajustes da tela virtual (controlados pelos controles e salvos no headset) ----
// Direito: analogico cima/baixo = zoom | esquerda/direita = curvatura | A = cor de fundo | B = resetar
// Esquerdo: analogico cima/baixo = distancia | esquerda/direita = -10 s / +10 s (player)
//           X = play/pause (player) | Y = alternar 2D/3D
struct Settings {
    float width = 3.2f;     // largura da tela em metros
    float distance = 2.0f;  // distancia em metros
    float curve = 0.0f;     // 0 = plana, 1 = curvatura maxima (120 graus)
    int bg = 0;             // indice em kBgColors
};
static const float kBgColors[][3] = {
    {0.00f, 0.00f, 0.00f},  // preto
    {0.06f, 0.06f, 0.07f},  // cinza escuro
    {0.18f, 0.18f, 0.20f},  // cinza
    {0.02f, 0.03f, 0.10f},  // azul noite
    {0.08f, 0.02f, 0.10f},  // roxo escuro
    {0.02f, 0.08f, 0.05f},  // verde escuro
    {0.85f, 0.85f, 0.85f},  // branco suave
};
constexpr int kNumBg = sizeof(kBgColors) / sizeof(kBgColors[0]);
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
    bgc.width = 128;
    bgc.height = 64;
    XR(xrCreateSwapchain(s.session, &bgc, &s.bgSwapchain));
    uint32_t nb = 0;
    xrEnumerateSwapchainImages(s.bgSwapchain, 0, &nb, nullptr);
    s.bgImages.assign(nb, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(s.bgSwapchain, nb, &nb, (XrSwapchainImageBaseHeader*)s.bgImages.data());
    glGenFramebuffers(1, &s.bgFbo);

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
    auto path = [&](const char* str) { XrPath p = XR_NULL_PATH; xrStringToPath(s.instance, str, &p); return p; };
    const XrActionSuggestedBinding binds[] = {
        {s.actStickR, path("/user/hand/right/input/thumbstick")},
        {s.actStickL, path("/user/hand/left/input/thumbstick")},
        {s.actA, path("/user/hand/right/input/a/click")},
        {s.actB, path("/user/hand/right/input/b/click")},
        {s.actX, path("/user/hand/left/input/x/click")},
        {s.actY, path("/user/hand/left/input/y/click")},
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

static void loadSettings(App& s) {
    FILE* f = fopen(s.settingsPath.c_str(), "r");
    if (!f) return;
    Settings t;
    if (fscanf(f, "%f %f %f %d", &t.width, &t.distance, &t.curve, &t.bg) == 4 && t.bg >= 0 && t.bg < kNumBg) s.set = t;
    fclose(f);
}

static void saveSettings(App& s) {
    FILE* f = fopen(s.settingsPath.c_str(), "w");
    if (!f) return;
    fprintf(f, "%f %f %f %d\n", s.set.width, s.set.distance, s.set.curve, s.set.bg);
    fclose(f);
}

static float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }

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
    if (y && !s.prevY && s.rx) s.rx->sendCommand(proto::CMD_TOGGLE_2D);
    if (x && !s.prevX && s.rx) s.rx->sendCommand(proto::CMD_PLAY_PAUSE);
    s.prevX = x;
    s.prevY = y;
    // analogico esquerdo para os lados: pula 10 s (um pulo por empurrao)
    if (fabsf(l.x) > 0.7f && s.seekArmed && s.rx) { s.rx->sendCommand(proto::CMD_SEEK, l.x > 0 ? 10 : -10); s.seekArmed = false; }
    if (fabsf(l.x) < 0.3f) s.seekArmed = true;
    bool moving = false;
    if (r.y != 0) { s.set.width = clampf(s.set.width * expf(r.y * dt * 0.9f), 0.8f, 12.f); moving = true; }
    if (r.x != 0 && s.hasCylinder) { s.set.curve = clampf(s.set.curve + r.x * dt * 0.5f, 0.f, 1.f); moving = true; }
    if (l.y != 0) { s.set.distance = clampf(s.set.distance - l.y * dt * 1.2f, 0.6f, 8.f); moving = true; }
    if (a && !s.prevA) { s.set.bg = (s.set.bg + 1) % kNumBg; s.settingsDirty = true; }
    if (b && !s.prevB) { s.set = Settings{}; s.settingsDirty = true; }
    s.prevA = a;
    s.prevB = b;
    if (moving) s.settingsDirty = true;
    else if (s.settingsDirty) { saveSettings(s); s.settingsDirty = false; }  // salva ao soltar
}

static void renderBackground(App& s) {
    if (s.bgRendered == s.set.bg) return;
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    if (XR_FAILED(xrAcquireSwapchainImage(s.bgSwapchain, &ai, &idx))) return;
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    xrWaitSwapchainImage(s.bgSwapchain, &wi);
    glBindFramebuffer(GL_FRAMEBUFFER, s.bgFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.bgImages[idx].image, 0);
    glViewport(0, 0, 128, 64);
    const float* c = kBgColors[s.set.bg];
    auto lin = [&](float v) { return s.srgbSwapchain ? powf(v, 2.2f) : v; };
    glClearColor(lin(c[0]), lin(c[1]), lin(c[2]), 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(s.bgSwapchain, &ri);
    s.bgRendered = s.set.bg;
}

static void renderFrame(App& s) {
    XrFrameWaitInfo fwi{XR_TYPE_FRAME_WAIT_INFO};
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    if (XR_FAILED(xrWaitFrame(s.session, &fwi, &fs))) return;
    XrFrameBeginInfo fbi{XR_TYPE_FRAME_BEGIN_INFO};
    xrBeginFrame(s.session, &fbi);

    handleInput(s, fs.predictedDisplayPeriod * 1e-9f);
    renderBackground(s);
    if (updateVideoTexture(s)) renderToSwapchain(s);

    XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView pviews[2];
    XrCompositionLayerQuad quads[2];
    XrCompositionLayerCylinderKHR cyls[2];
    const XrCompositionLayerBaseHeader* layers[3];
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
        if (s.bgRendered >= 0 && XR_SUCCEEDED(xrLocateViews(s.session, &vli, &vs, 2, &nv, views)) && nv == 2) {
            for (int e = 0; e < 2; ++e) {
                pviews[e] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
                pviews[e].pose = views[e].pose;
                pviews[e].fov = views[e].fov;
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
            const int eyeW = mono ? s.vidW : s.vidW / 2;
            const float height = s.set.width * s.vidH / (float)eyeW;
            const bool curved = s.hasCylinder && s.set.curve > 0.01f;
            for (int eye = 0; eye < 2; ++eye) {
                XrSwapchainSubImage sub{};
                sub.swapchain = s.swapchain;
                sub.imageRect.offset = {mono ? 0 : eye * eyeW, 0};
                sub.imageRect.extent = {eyeW, s.vidH};
                const XrEyeVisibility vis = eye == 0 ? XR_EYE_VISIBILITY_LEFT : XR_EYE_VISIBILITY_RIGHT;
                if (curved) {
                    // Arco de comprimento = largura; o ponto central fica na distancia escolhida.
                    const float angle = s.set.curve * kMaxCurveRad;
                    const float radius = s.set.width / angle;
                    XrCompositionLayerCylinderKHR& c = cyls[eye];
                    c = {XR_TYPE_COMPOSITION_LAYER_CYLINDER_KHR};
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
                    q.space = s.space;
                    q.eyeVisibility = vis;
                    q.subImage = sub;
                    q.pose.orientation = {0.f, 0.f, 0.f, 1.f};
                    q.pose.position = {0.f, 0.f, -s.set.distance};
                    q.size = {s.set.width, height};
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&q;
                }
            }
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
