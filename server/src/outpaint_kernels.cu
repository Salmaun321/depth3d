// Kernels do outpaint (LaMa): monta a entrada 512x512 e reduz/suaviza a saida.
#include <cuda_runtime.h>
#include <cstdint>

// Tela 512x512: a imagem (area u0..u1, v0..v1 da textura) dentro da caixa x0..x1, y0..y1; o resto e mascara.
__global__ void kOpPrep(cudaTextureObject_t src, float u0, float v0, float u1, float v1, int x0, int y0, int x1, int y1,
                        float* img, float* mask, int n) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= n || y >= n) return;
    const int plane = n * n, i = y * n + x;
    if (x < x0 || x >= x1 || y < y0 || y >= y1) {
        img[i] = img[plane + i] = img[2 * plane + i] = 0.f;
        mask[i] = 1.f;
        return;
    }
    // media 4x4 dentro do pixel (a imagem original e bem maior que 256 px)
    float r = 0.f, g = 0.f, b = 0.f;
    const float bw = (float)(x1 - x0), bh = (float)(y1 - y0);
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k) {
            const float fx = (x - x0 + (k + 0.5f) / 4.f) / bw, fy = (y - y0 + (j + 0.5f) / 4.f) / bh;
            float4 c = tex2D<float4>(src, u0 + (u1 - u0) * fx, v0 + (v1 - v0) * fy);
            r += c.z; g += c.y; b += c.x;  // textura BGRA
        }
    img[i] = r / 16.f;
    img[plane + i] = g / 16.f;
    img[2 * plane + i] = b / 16.f;
    mask[i] = 0.f;
}

// Saida 512 -> 128 (media 4x4), suavizada no tempo, em RGB 8 bits.
// Saida NxN -> MxM (media da area de cada pixel de saida; N/M pode ser fracionario), suavizada no tempo, RGB 8 bits.
__global__ void kOpPost(const float* out, float scale, float* hist, uint8_t* rgb, int n, int m, float alpha, bool reset) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= m || y >= m) return;
    const float f = (float)n / m;
    const int plane = n * n;
    const int sx0 = (int)floorf(x * f), sx1 = max(sx0 + 1, (int)ceilf((x + 1) * f));
    const int sy0 = (int)floorf(y * f), sy1 = max(sy0 + 1, (int)ceilf((y + 1) * f));
    float c[3] = {0.f, 0.f, 0.f}, ws = 0.f;
    for (int sy = sy0; sy < min(sy1, n); ++sy) {
        const float wy = fminf(sy + 1.f, (y + 1) * f) - fmaxf((float)sy, y * f);
        for (int sx = sx0; sx < min(sx1, n); ++sx) {
            const float wx = fminf(sx + 1.f, (x + 1) * f) - fmaxf((float)sx, x * f);
            const float w = fmaxf(wx, 0.f) * fmaxf(wy, 0.f);
            const int i = sy * n + sx;
            c[0] += out[i] * w; c[1] += out[plane + i] * w; c[2] += out[2 * plane + i] * w;
            ws += w;
        }
    }
    const float inv = scale / fmaxf(ws, 1e-6f);
    for (int ch = 0; ch < 3; ++ch) {
        float v = fminf(fmaxf(c[ch] * inv, 0.f), 1.f);
        float& h = hist[ch * m * m + y * m + x];
        h = reset ? v : h + (v - h) * alpha;
        rgb[(y * m + x) * 3 + ch] = (uint8_t)__float2uint_rn(h * 255.f);
    }
}

static dim3 grid16(int w, int h) { return dim3((w + 15) / 16, (h + 15) / 16); }

void launchOpPrep(cudaTextureObject_t src, const float area[4], int x0, int y0, int x1, int y1, float* img, float* mask,
                  int n, cudaStream_t s) {
    kOpPrep<<<grid16(n, n), dim3(16, 16), 0, s>>>(src, area[0], area[1], area[2], area[3], x0, y0, x1, y1, img, mask, n);
}

void launchOpPost(const float* out, float scale, float* hist, uint8_t* rgb, int n, int m, float alpha, bool reset,
                  cudaStream_t s) {
    kOpPost<<<grid16(m, m), dim3(16, 16), 0, s>>>(out, scale, hist, rgb, n, m, alpha, reset);
}
