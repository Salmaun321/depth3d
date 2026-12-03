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
void launchFill(const unsigned long long* buf, int w, int h, uint8_t* out, size_t pitch,
                int maxSearch, cudaStream_t s);

// Desenha o cursor do mouse direto na textura capturada (antes da IA, para ele ganhar profundidade).
void launchCursor(cudaSurfaceObject_t surf, const unsigned int* cur, int cw, int ch, int cx, int cy,
                  int w, int h, cudaStream_t s);

// Copia a textura (redimensionada para w x h) para out a partir da coluna xOff (modo 2D / estereo nativo).
void launchCopyToOut(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, int xOff, cudaStream_t s);

// Converte uma regiao de um frame NV12/P010 para um "canvas" BGRA w x h, mantendo a proporcao
// (aspect = largura/altura de exibicao da regiao) com barras pretas. bt709=false usa BT.601.
// matrix: 0 = BT.601, 1 = BT.709, 2 = BT.2020. transfer: 0 = SDR, 1 = PQ (HDR10), 2 = HLG.
// HDR e convertido para SDR (tone mapping + gamut 2020->709) no mesmo passo, sem custo extra.
void launchYuvToCanvas(const uint8_t* y, size_t pitchY, const uint8_t* uv, size_t pitchUV, bool p010,
                       int sx0, int sy0, int sw, int sh, float aspect, int matrix, int transfer, float peakNits,
                       cudaSurfaceObject_t canvas, int w, int h, cudaStream_t s);

// Desktop com HDR ligado: textura scRGB FP16 (linear, 1.0 = 80 nits) -> BGRA SDR com tone mapping.
void launchHdrToSdr(cudaTextureObject_t srcF16, cudaSurfaceObject_t dst, int w, int h, float sdrWhite,
                    float peak, cudaStream_t s);

// Ajustes de imagem (pos-processamento antes do NVENC). src e dst: BGRA, w = largura total, eyeW = largura do olho.
struct PostParams { float bright, contrast, sat, gamma, sharp; };
void launchPost(const uint8_t* src, size_t srcPitch, uint8_t* dst, size_t dstPitch, int w, int eyeW, int h,
                PostParams p, cudaStream_t s);

// Estatisticas para detectar barras pretas: maximo de luminancia por linha (kBarRows) e coluna (kBarCols).
constexpr int kBarRows = 270, kBarCols = 480;
void launchBarStats(cudaTextureObject_t src, unsigned int* rowMax, unsigned int* colMax, cudaStream_t s);

// Extensao ambiente: miniatura da area util e panorama equiretangular (RGB8) com bordas esticadas e desfocadas.
constexpr int kThumbW = 64, kThumbH = 36;
void launchAmbThumb(cudaTextureObject_t src, float4 rect, float4* thumb, cudaStream_t s);
void launchAmbPano(const float4* thumb, uint8_t* rgb, int pw, int ph, float angX, float angY, float blur,
                   float bright, PostParams p, cudaStream_t s);

// Sobreposicao BGRA (alpha pre-multiplicado) nos dois olhos (legendas). shift = paralaxe em px por olho.
void launchOverlay(uint8_t* dst, size_t pitch, const uchar4* ov, int ow, int oh, int x, int y, int eyeW, int h,
                   bool stereo, int shift, cudaStream_t s);

// Optical flow: luminancia 8 bits da imagem na resolucao do mapa de profundidade.
void launchLuma(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, cudaStream_t s);
// Suavizacao temporal compensada por movimento: hist anterior e reamostrado pelo fluxo (grade 4x4, S10.5).
// raw == nullptr: so propaga a profundidade anterior (quadro sem IA).
void launchTemporalFlow(const float* raw, const float* histIn, float* histOut, int w, int h,
                        const short2* flow, size_t flowPitch, int fw, int fh,
                        float mn, float mx, float alpha, float cut, cudaStream_t s);

// ---- jogo (add-on do ReShade) ----
// Depth bruto do jogo -> disparidade (perto = maior). reversed: -1 = automatico, 0 = nao, 1 = sim.
// stats[0] guarda a media do depth bruto (para detectar Z invertido).
void launchGameDisparity(cudaTextureObject_t depth, float* out, int w, int h, int reversed, bool flipY, float* stats,
                         cudaStream_t s);
// Normaliza para 0..1 com min/max e aplica a curva (expoente < 1 realca o cenario distante).
void launchNormCurve(float* d, int n, float mn, float mx, float curve, cudaStream_t s);
// Imagem do jogo (formato 0 RGBA8, 1 BGRA8, 2 RGB10A2, 3 RGBA16F/scRGB) -> canvas BGRA 8 bits.
void launchGameColor(cudaTextureObject_t src, int fmt, cudaSurfaceObject_t dst, int w, int h, cudaStream_t s);

// ---- interpolacao de frames (FRUC) ----
void launchLumaBGRA(const uint8_t* src, size_t pitch, int div, uint8_t* out, size_t opitch, int w, int h, cudaStream_t s);
// Frame intermediario no instante t (0 = anterior, 1 = atual) com o fluxo atual->anterior (grade 4x4, em px/div).
void launchFruc(const uint8_t* prev, size_t pp, const uint8_t* cur, size_t cp, uint8_t* out, size_t op, int w, int h,
                int eyeW, const short2* flow, size_t fpitch, int fw, int fh, int div, float t, cudaStream_t s);
