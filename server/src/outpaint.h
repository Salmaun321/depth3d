#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

// Outpaint com o LaMa (TensorRT, entrada quadrada fixa: 256/384/512/768): a imagem fica no centro de uma tela maior e a IA
// inventa o que haveria em volta. O resultado (128x128) vai para o Pico e alimenta o globo ambiente.
// Roda em paralelo (stream proprio), ~10 vezes por segundo, com suavizacao no tempo para nao tremer.
class Outpaint {
public:
    ~Outpaint();
    bool load(const std::string& enginePath);
    bool loaded() const { return ctx_ != nullptr; }
    int size() const { return n_; }  // resolucao do modelo (lado da tela quadrada)
    int outSize() const { return m_; }  // lado da imagem enviada ao Pico (256->128, 384->256, 512->384, 768->512)
    // Chamado a cada frame com a imagem 2D (textura normalizada) e a area util dela (u0, v0, u1, v1).
    // aspect = largura/altura dessa area em pixels. Dispara a IA quando e hora; quando um resultado fica
    // pronto, devolve true com rgb (outSize()^2 * 3) e o retangulo do conteudo dentro da tela gerada.
    // frac = fracao da largura da tela gerada ocupada pela imagem (o resto e inventado); intervalMs = tempo entre execucoes.
    bool tick(cudaTextureObject_t tex, const float area[4], float aspect, float frac, int intervalMs, cudaStream_t st,
              std::vector<uint8_t>& rgb, float rect[4]);
    void reset() { resetHist_ = true; }

private:
    nvinfer1::IRuntime* rt_ = nullptr;
    nvinfer1::ICudaEngine* eng_ = nullptr;
    nvinfer1::IExecutionContext* ctx_ = nullptr;
    int n_ = 512, m_ = 384;
    float* img_ = nullptr;   // 1x3xNxN, 0..1
    float* mask_ = nullptr;  // 1x1xNxN, 1 = preencher
    float* out_ = nullptr;   // 1x3xNxN (0..255 ou 0..1)
    float* hist_ = nullptr;  // 3 x m x m, suavizado no tempo
    uint8_t* rgbDev_ = nullptr;
    uint8_t* rgbHost_ = nullptr;
    cudaStream_t st_ = nullptr;
    cudaEvent_t evPrep_ = nullptr, evDone_ = nullptr;
    bool busy_ = false, resetHist_ = true, scaleKnown_ = false;
    float outScale_ = 1.f;
    float rect_[4] = {0, 0, 1, 1}, busyRect_[4] = {0, 0, 1, 1};
    long long lastStartMs_ = 0;
};
