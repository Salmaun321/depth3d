#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Captura (BGRA) -> tensor RGB planar normalizado na resolucao do modelo.
void launchPreprocess(cudaTextureObject_t src, float* out, int w, int h, cudaStream_t s);

// min/max da saida do modelo (bits de float >= 0, mm[0]=min, mm[1]=max).
void launchMinMax(const float* d, int n, unsigned int* mm, cudaStream_t s);

// Normaliza para [0,1] e aplica suavizacao temporal (anti-flicker) com reset por pixel em cortes de cena.
void launchTemporal(const float* raw, float* hist, int n, float mn, float mx,
                    float alpha, float cut, bool reset, cudaStream_t s);

// Upsample guiado (joint bilateral) da profundidade baixa-res para a resolucao do olho,
// alinhando as bordas da profundidade as bordas reais da imagem.
void launchUpsample(const float* lo, int lw, int lh, cudaTextureObject_t guide,
                    float* hi, int w, int h, cudaStream_t s);

// DIBR por forward-warp com z-buffer (atomicMax): gera os dois olhos em buf (2w x h).
void launchWarp(cudaTextureObject_t src, const float* depth, int w, int h,
                unsigned long long* buf, float maxDisp, float conv, bool swapEyes, cudaStream_t s);

// Preenche oclusoes usando sempre o pixel de FUNDO vizinho e escreve o SBS final (ARGB para NVENC).
void launchFill(cudaTextureObject_t src, const unsigned long long* buf, int w, int h, uint8_t* out, size_t pitch,
                int maxSearch, cudaStream_t s);

// Desenha o cursor do mouse direto na textura capturada (antes da IA, para ele ganhar profundidade).
void launchCursor(cudaSurfaceObject_t surf, const unsigned int* cur, int cw, int ch, int cx, int cy,
                  int w, int h, cudaStream_t s);

// Copia a textura (redimensionada para w x h) para out a partir da coluna xOff (modo 2D / estereo nativo).
void launchCopyToOut(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, int xOff, cudaStream_t s);
// Igual, mas so com a regiao (u0,v0)-(u1,v1) da textura (ex.: metade esquerda de uma imagem SBS).
void launchCopyRegion(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* out, size_t pitch, int w,
                      int h, int xOff, cudaStream_t s);

// Converte uma regiao de um frame NV12/P010 para um "canvas" BGRA w x h, mantendo a proporcao
// (aspect = largura/altura de exibicao da regiao) com barras pretas. bt709=false usa BT.601.
void launchYuvToCanvas(const uint8_t* y, size_t pitchY, const uint8_t* uv, size_t pitchUV, bool p010,
                       int sx0, int sy0, int sw, int sh, float aspect, bool bt709,
                       cudaSurfaceObject_t canvas, int w, int h, cudaStream_t s,
                       int hdr = 0, float peakNits = 1000.f);  // hdr: 0 = SDR, 1 = PQ (HDR10), 2 = HLG

// Media das cores do conteudo (retangulo u0,v0-u1,v1 da textura) em uma imagem pequena RGB (extensao ambiente).
void launchAmbient(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* rgb, int w, int h,
                   cudaStream_t s);

// ---- profundidade do jogo (add-on do ReShade) ----
// Depth bruto do jogo -> disparidade (perto = maior) em out (w x h). reversed: -1 = automatico, 0 = nao, 1 = sim.
// stats[0] guarda a media do depth bruto (para detectar Z invertido), atualizada aqui mesmo.
void launchGameDisparity(cudaTextureObject_t depth, float* out, int w, int h, int reversed, bool flipY, float* stats,
                         cudaStream_t s);
// Normaliza para 0..1 com o min/max suavizado (ema) e aplica a curva (expoente < 1 realca o cenario distante).
void launchNormCurve(float* d, const float* ema, int n, float curve, cudaStream_t s);

// Imagem do jogo (formato 0 RGBA8, 1 BGRA8, 2 RGB10A2, 3 RGBA16F/scRGB) -> canvas BGRA 8 bits.
void launchGameColor(cudaTextureObject_t src, int fmt, cudaSurfaceObject_t dst, int w, int h, cudaStream_t s);

// ---- profundidade com optical flow ----
// Luminancia (8 bits) da textura em w x h para a entrada do optical flow.
void launchLuma(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, cudaStream_t s);
// Atualiza o min/max suavizado (ema[0..1]) na GPU a partir de mm (bits de float), sem esperar a CPU.
void launchEma(const unsigned int* mm, float* ema, bool reset, cudaStream_t s);
// Normaliza a saida do modelo para 0..1 usando ema.
void launchNormalize(const float* raw, const float* ema, float* out, int n, cudaStream_t s);
// Leva o mapa src (do frame anterior) para o frame atual seguindo o fluxo (dst pode nao ser src).
void launchWarpFlow(const float* src, float* dst, int w, int h, const short2* flow, size_t flowPitch, int fw, int fh,
                    cudaStream_t s);
// Junta a profundidade nova com o historico (no lugar): corta para a nova onde mudou muito.
void launchMerge(const float* fresh, float* hist, int n, float alpha, float cut, bool reset, cudaStream_t s);

// Ajustes de imagem do Pico aplicados no PC (src = copia do frame, dst = buffer do NVENC).
struct PostParams {
    float bright, contrast, sat, gamma, sharp, feather;  // feather em alturas do olho
    float rect[4];  // area util no olho (com o corte de barras)
};
void launchPost(const uint8_t* src, uint8_t* dst, size_t pitch, int ow, int h, int eyeW, const PostParams& pp,
                cudaStream_t s);
