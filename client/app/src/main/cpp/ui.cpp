#include "ui.h"
#include <android/log.h>
#include <cstdio>
#include <cstring>

#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)

static constexpr int kAtlas = 1024;
static constexpr float kBake = 48.f;
static constexpr int kFirst = 32, kCount = 224;  // Latin-1 (acentos do portugues)

static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        LOG("UI shader: %s", log);
    }
    return s;
}

bool Ui::init() {
    const char* vs = R"(#version 320 es
        layout(location = 0) in vec2 aPos;
        layout(location = 1) in vec2 aUv;
        layout(location = 2) in vec4 aCol;
        uniform vec2 uSize;
        out vec2 vUv;
        out vec4 vCol;
        void main() {
            vUv = aUv;
            vCol = aCol;
            gl_Position = vec4(aPos.x / uSize.x * 2.0 - 1.0, 1.0 - aPos.y / uSize.y * 2.0, 0.0, 1.0);
        })";
    const char* fs = R"(#version 320 es
        precision mediump float;
        uniform sampler2D uAtlas;
        uniform bool uLin;
        uniform bool uRgba;
        in vec2 vUv;
        in vec4 vCol;
        out vec4 o;
        void main() {
            if (uRgba) {
                vec4 t = texture(uAtlas, vUv);
                vec3 c = uLin ? pow(t.rgb, vec3(2.2)) : t.rgb;
                o = vec4(c, t.a * vCol.a);
                return;
            }
            float a = vUv.x < 0.0 ? 1.0 : texture(uAtlas, vUv).r;
            vec3 c = uLin ? pow(vCol.rgb, vec3(2.2)) : vCol.rgb;
            o = vec4(c, vCol.a * a);
        })";
    prog_ = glCreateProgram();
    glAttachShader(prog_, compileShader(GL_VERTEX_SHADER, vs));
    glAttachShader(prog_, compileShader(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(prog_);
    locSize_ = glGetUniformLocation(prog_, "uSize");
    locLin_ = glGetUniformLocation(prog_, "uLin");
    locRgba_ = glGetUniformLocation(prog_, "uRgba");

    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(V), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(V), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(V), (void*)(4 * sizeof(float)));
    glBindVertexArray(0);

    // Fonte do proprio sistema Android
    const char* fonts[] = {"/system/fonts/Roboto-Regular.ttf", "/system/fonts/NotoSans-Regular.ttf",
                           "/system/fonts/DroidSans.ttf", "/system/fonts/RobotoStatic-Regular.ttf"};
    std::vector<uint8_t> ttf;
    for (const char* path : fonts) {
        FILE* f = fopen(path, "rb");
        if (!f) continue;
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        ttf.resize(n);
        fread(ttf.data(), 1, n, f);
        fclose(f);
        LOG("Fonte: %s", path);
        break;
    }
    std::vector<uint8_t> bmp(kAtlas * kAtlas);
    cdata_.resize(sizeof(stbtt_bakedchar) * kCount);
    if (!ttf.empty() &&
        stbtt_BakeFontBitmap(ttf.data(), 0, kBake, bmp.data(), kAtlas, kAtlas, kFirst, kCount,
                             (stbtt_bakedchar*)cdata_.data()) != 0) {
        fontOk_ = true;
    } else {
        LOG("Nenhuma fonte do sistema encontrada; a interface ficara sem texto.");
    }
    glGenTextures(1, &atlas_);
    glBindTexture(GL_TEXTURE_2D, atlas_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, kAtlas, kAtlas, 0, GL_RED, GL_UNSIGNED_BYTE, bmp.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return true;
}

void Ui::begin(GLuint fbo, int w, int h, bool srgbTarget) {
    w_ = w; h_ = h; srgb_ = srgbTarget;
    verts_.clear();
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, w, h);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
}

void Ui::color(uint32_t c, float* o) const {
    o[0] = ((c >> 24) & 255) / 255.f;
    o[1] = ((c >> 16) & 255) / 255.f;
    o[2] = ((c >> 8) & 255) / 255.f;
    o[3] = (c & 255) / 255.f;
}

void Ui::rect(float x, float y, float w, float h, uint32_t rgba) {
    float c[4];
    color(rgba, c);
    V a{x, y, -1, -1, c[0], c[1], c[2], c[3]}, b = a, d = a, e = a;
    b.x = x + w;
    d.y = y + h;
    e.x = x + w; e.y = y + h;
    verts_.insert(verts_.end(), {a, b, e, a, e, d});
}

void Ui::tri(float x0, float y0, float x1, float y1, float x2, float y2, uint32_t rgba) {
    float c[4];
    color(rgba, c);
    verts_.push_back({x0, y0, -1, -1, c[0], c[1], c[2], c[3]});
    verts_.push_back({x1, y1, -1, -1, c[0], c[1], c[2], c[3]});
    verts_.push_back({x2, y2, -1, -1, c[0], c[1], c[2], c[3]});
}

std::vector<uint32_t> Ui::decode(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = (uint8_t)s[i];
        uint32_t cp = '?';
        int n = 1;
        if (c < 0x80) cp = c;
        else if ((c >> 5) == 6 && i + 1 < s.size()) { cp = ((c & 31) << 6) | (s[i + 1] & 63); n = 2; }
        else if ((c >> 4) == 14 && i + 2 < s.size()) { cp = ((c & 15) << 12) | ((s[i + 1] & 63) << 6) | (s[i + 2] & 63); n = 3; }
        else if ((c >> 3) == 30) n = 4;
        if (cp < kFirst || cp >= kFirst + kCount) cp = '?';
        out.push_back(cp);
        i += n;
    }
    return out;
}

float Ui::measure(const std::vector<uint32_t>& cps, float size) {
    if (!fontOk_) return 0;
    const auto* cd = (const stbtt_bakedchar*)cdata_.data();
    float w = 0;
    for (uint32_t cp : cps) w += cd[cp - kFirst].xadvance;
    return w * size / kBake;
}

float Ui::draw(const std::vector<uint32_t>& cps, float x, float y, float size, const float* col) {
    if (!fontOk_) return 0;
    const float s = size / kBake;
    float px = 0, py = 0;
    for (uint32_t cp : cps) {
        stbtt_aligned_quad q;
        stbtt_GetBakedQuad((const stbtt_bakedchar*)cdata_.data(), kAtlas, kAtlas, (int)(cp - kFirst), &px, &py, &q, 1);
        V a{x + q.x0 * s, y + q.y0 * s, q.s0, q.t0, col[0], col[1], col[2], col[3]};
        V b{x + q.x1 * s, y + q.y0 * s, q.s1, q.t0, col[0], col[1], col[2], col[3]};
        V c{x + q.x1 * s, y + q.y1 * s, q.s1, q.t1, col[0], col[1], col[2], col[3]};
        V d{x + q.x0 * s, y + q.y1 * s, q.s0, q.t1, col[0], col[1], col[2], col[3]};
        verts_.insert(verts_.end(), {a, b, c, a, c, d});
    }
    return px * s;
}

float Ui::textWidth(const std::string& utf8, float size) { return measure(decode(utf8), size); }

float Ui::text(float x, float y, const std::string& utf8, float size, uint32_t rgba, float maxW) {
    float col[4];
    color(rgba, col);
    std::vector<uint32_t> cps = decode(utf8);
    if (maxW > 0 && measure(cps, size) > maxW) {
        const std::vector<uint32_t> dots = {'.', '.', '.'};
        const float dw = measure(dots, size);
        while (!cps.empty() && measure(cps, size) + dw > maxW) cps.pop_back();
        cps.insert(cps.end(), dots.begin(), dots.end());
    }
    return draw(cps, x, y, size, col);
}

void Ui::image(GLuint tex, float x, float y, float w, float h) {
    flush(atlas_, false);
    V a{x, y, 0, 0, 1, 1, 1, 1}, b{x + w, y, 1, 0, 1, 1, 1, 1}, c{x + w, y + h, 1, 1, 1, 1, 1, 1}, d{x, y + h, 0, 1, 1, 1, 1, 1};
    verts_.insert(verts_.end(), {a, b, c, a, c, d});
    flush(tex, true);
}

void Ui::flush(GLuint tex, bool rgba) {
    if (!verts_.empty()) {
        glEnable(GL_BLEND);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(prog_);
        glUniform2f(locSize_, (float)w_, (float)h_);
        glUniform1i(locLin_, srgb_ ? 1 : 0);
        glUniform1i(locRgba_, rgba ? 1 : 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER, verts_.size() * sizeof(V), verts_.data(), GL_STREAM_DRAW);
        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)verts_.size());
        glBindVertexArray(0);
        glDisable(GL_BLEND);
        verts_.clear();
    }
}

void Ui::end() {
    flush(atlas_, false);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
