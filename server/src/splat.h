// Gaussian splats (3DGS): leitura de .ply / .splat e renderizacao em CUDA (so a parte de desenhar, sem treino).
// Rasterizador proprio por blocos de 16x16, no mesmo esquema do 3DGS original: projeta cada gaussiana,
// ordena por bloco e profundidade (radix sort do CUB) e mistura de frente para tras.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

// Camera em convencao de visao computacional: x direita, y para baixo, z para frente.
struct SplatCam {
    float R[9];          // mundo -> camera (linhas: direita, baixo, frente)
    float pos[3];        // posicao da camera no mundo
    float fx, fy, cx, cy;
    int w, h;
    float bg[3];         // cor de fundo (0..1)
};

// Descompacta um arquivo gzip inteiro (usado pelo .spz). splat_load.cpp, com o miniz.
bool splatGunzip(const std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err);

class SplatRenderer {
public:
    ~SplatRenderer();
    // Carrega .ply (3DGS / Postshot / SuperSplat, comprimido ou nao), .splat ou .spz. Mensagem de erro em err.
    bool load(const std::string& path, std::string& err);
    int count() const { return n_; }
    int shDegree() const { return deg_; }
    // Centro e raio da cena (para a camera inicial), ignorando gaussianas soltas muito longe.
    const float* center() const { return center_; }
    float radius() const { return radius_; }
    // Desenha a vista em out (BGRA8, pitch em bytes), a partir da coluna xOff.
    void render(const SplatCam& cam, uint8_t* out, size_t pitch, int xOff, cudaStream_t st);

private:
    void ensure(void** p, size_t& cap, size_t bytes);
    int n_ = 0, deg_ = 0, shK_ = 1;
    float center_[3] = {0, 0, 0};
    float radius_ = 1.f;
    // cena (GPU)
    float3* means_ = nullptr;
    float* cov3d_ = nullptr;   // 6 por gaussiana (xx, xy, xz, yy, yz, zz)
    float* opac_ = nullptr;
    float3* sh_ = nullptr;     // shK_ coeficientes por gaussiana
    // por frame (GPU)
    float* depth_ = nullptr;
    float2* xy_ = nullptr;
    float4* conicO_ = nullptr;
    float3* rgb_ = nullptr;
    int4* rect_ = nullptr;
    uint32_t* touched_ = nullptr;
    uint32_t* offsets_ = nullptr;
    void* keysA_ = nullptr; void* keysB_ = nullptr; void* valsA_ = nullptr; void* valsB_ = nullptr;
    size_t keysCap_ = 0, keysBCap_ = 0, valsCap_ = 0, valsBCap_ = 0;
    void* temp_ = nullptr; size_t tempCap_ = 0;
    uint2* ranges_ = nullptr; size_t rangesCap_ = 0;
    uint32_t* hostTotal_ = nullptr;
};
