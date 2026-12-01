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

#include <cstring>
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

// ---- Ajustes da tela virtual ----
constexpr float kScreenDistance = 2.0f;  // metros a frente
constexpr float kScreenWidth = 3.2f;     // largura em metros (altura segue 16:9)
constexpr bool kFlipVertical = false;    // inverta se a imagem aparecer de cabeca para baixo

constexpr int kW = proto::kStreamW, kH = proto::kStreamH, kEyeW = kW / 2;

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

    AImageReader* reader = nullptr;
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

    const char* exts[] = {XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME, XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME};
    XrInstanceCreateInfoAndroidKHR ia{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
    ia.applicationVM = s.app->activity->vm;
    ia.applicationActivity = s.app->activity->clazz;
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    ci.next = &ia;
    strcpy(ci.applicationInfo.applicationName, "Depth3D");
    ci.applicationInfo.apiVersion = XR_MAKE_VERSION(1, 0, 0);
    ci.enabledExtensionCount = 2;
    ci.enabledExtensionNames = exts;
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
    AImage* img = nullptr;
    if (AImageReader_acquireLatestImage(s.reader, &img) != AMEDIA_OK || !img) return false;
    AHardwareBuffer* hb = nullptr;
    AImage_getHardwareBuffer(img, &hb);
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(hb, &desc);
    AImageCropRect crop{0, 0, kW, kH};
    AImage_getCropRect(img, &crop);
    int cw = crop.right > 0 ? crop.right : kW, ch = crop.bottom > 0 ? crop.bottom : kH;
    cw = cw < kW ? cw : kW;
    ch = ch < kH ? ch : kH;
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
    glViewport(0, 0, kW, kH);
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

static void renderFrame(App& s) {
    XrFrameWaitInfo fwi{XR_TYPE_FRAME_WAIT_INFO};
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    if (XR_FAILED(xrWaitFrame(s.session, &fwi, &fs))) return;
    XrFrameBeginInfo fbi{XR_TYPE_FRAME_BEGIN_INFO};
    xrBeginFrame(s.session, &fbi);

    if (updateVideoTexture(s)) renderToSwapchain(s);

    XrCompositionLayerQuad quads[2];
    const XrCompositionLayerBaseHeader* layers[2];
    uint32_t layerCount = 0;
    if (fs.shouldRender && s.hasContent) {
        for (int eye = 0; eye < 2; ++eye) {
            XrCompositionLayerQuad& q = quads[eye];
            q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
            q.space = s.space;
            q.eyeVisibility = eye == 0 ? XR_EYE_VISIBILITY_LEFT : XR_EYE_VISIBILITY_RIGHT;
            q.subImage.swapchain = s.swapchain;
            q.subImage.imageRect.offset = {eye * kEyeW, 0};
            q.subImage.imageRect.extent = {kEyeW, kH};
            q.subImage.imageArrayIndex = 0;
            q.pose.orientation = {0.f, 0.f, 0.f, 1.f};
            q.pose.position = {0.f, 0.f, -kScreenDistance};
            q.size = {kScreenWidth, kScreenWidth * kH / (float)kEyeW};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&q;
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

    if (!initXr(s)) {
        LOG("Falha ao iniciar OpenXR");
        ANativeActivity_finish(app->activity);
        app->activity->vm->DetachCurrentThread();
        return;
    }

    AImageReader_newWithUsage(kW, kH, AIMAGE_FORMAT_PRIVATE, AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, 4, &s.reader);
    ANativeWindow* decoderWindow = nullptr;
    AImageReader_getWindow(s.reader, &decoderWindow);

    Receiver rx;
    rx.start();
    Decoder dec;
    dec.start(decoderWindow, &rx);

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
    AImageReader_delete(s.reader);
    if (s.swapchain) xrDestroySwapchain(s.swapchain);
    if (s.space) xrDestroySpace(s.space);
    if (s.session) xrDestroySession(s.session);
    if (s.instance) xrDestroyInstance(s.instance);
    app->activity->vm->DetachCurrentThread();
}
