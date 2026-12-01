#pragma once
#include <GLES3/gl32.h>
#include <cstdint>
#include <string>
#include <vector>

// Renderizador 2D minimo para a interface (retangulos, triangulos e texto com a fonte do sistema).
// Coordenadas em pixels, origem no canto superior esquerdo. Cores 0xRRGGBBAA (sRGB).
class Ui {
public:
    bool init();
    void begin(GLuint fbo, int w, int h, bool srgbTarget);
    void rect(float x, float y, float w, float h, uint32_t rgba);
    void tri(float x0, float y0, float x1, float y1, float x2, float y2, uint32_t rgba);
    // Desenha texto com a linha de base em y; corta com "..." se passar de maxW (0 = sem limite). Retorna a largura.
    float text(float x, float y, const std::string& utf8, float size, uint32_t rgba, float maxW = 0);
    float textWidth(const std::string& utf8, float size);
    // Imagem RGBA (textura GL) com transparencia.
    void image(GLuint tex, float x, float y, float w, float h);
    void end();
    bool hasFont() const { return fontOk_; }

private:
    struct V { float x, y, u, v, r, g, b, a; };
    void color(uint32_t c, float* o) const;
    static std::vector<uint32_t> decode(const std::string& s);
    float measure(const std::vector<uint32_t>& cps, float size);
    float draw(const std::vector<uint32_t>& cps, float x, float y, float size, const float* col);
    void flush(GLuint tex, bool rgba);
    GLint locRgba_ = -1;

    GLuint prog_ = 0, vao_ = 0, vbo_ = 0, atlas_ = 0;
    GLint locSize_ = -1, locLin_ = -1;
    std::vector<V> verts_;
    std::vector<uint8_t> cdata_;  // stbtt_bakedchar[224]
    bool fontOk_ = false, srgb_ = false;
    int w_ = 1, h_ = 1;
};
