#include "kernels.h"

static const dim3 kBlk(16, 16);
static dim3 grid2(int w, int h) { return dim3((w + 15) / 16, (h + 15) / 16); }

// Textura uchar4 BGRA lida como float4 normalizado: x=B, y=G, z=R, w=A.

__global__ void kPreprocess(cudaTextureObject_t src, float* out, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 c = tex2D<float4>(src, (x + 0.5f) / w, (y + 0.5f) / h);
    int n = w * h, i = y * w + x;
    out[i]         = (c.z - 0.485f) / 0.229f;  // R
    out[n + i]     = (c.y - 0.456f) / 0.224f;  // G
    out[2 * n + i] = (c.x - 0.406f) / 0.225f;  // B
}

__global__ void kInitMinMax(unsigned int* mm) { mm[0] = 0x7f7fffffu; mm[1] = 0u; }

__global__ void kMinMax(const float* d, int n, unsigned int* mm) {
    __shared__ unsigned int smin, smax;
    if (threadIdx.x == 0) { smin = 0x7f7fffffu; smax = 0u; }
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned int u = __float_as_uint(fmaxf(d[i], 0.f));
        atomicMin(&smin, u);
        atomicMax(&smax, u);
    }
    __syncthreads();
    if (threadIdx.x == 0) { atomicMin(&mm[0], smin); atomicMax(&mm[1], smax); }
}

__global__ void kTemporal(const float* raw, float* hist, int n, float mn, float mx,
                          float alpha, float cut, bool reset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = (fmaxf(raw[i], 0.f) - mn) / fmaxf(mx - mn, 1e-6f);
    d = fminf(fmaxf(d, 0.f), 1.f);
    float p = hist[i];
    hist[i] = (reset || fabsf(d - p) > cut) ? d : p + alpha * (d - p);
}

__global__ void kUpsample(const float* lo, int lw, int lh, cudaTextureObject_t g,
                          float* hi, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 gc = tex2D<float4>(g, (x + 0.5f) / w, (y + 0.5f) / h);
    float fx = (x + 0.5f) * lw / w - 0.5f, fy = (y + 0.5f) * lh / h - 0.5f;
    int ix = (int)floorf(fx), iy = (int)floorf(fy);

    const float invRange = 1.f / (2.f * 0.08f * 0.08f);  // sigma de cor = 0.08
    float sum = 0.f, wsum = 0.f;
    #pragma unroll
    for (int j = -1; j <= 2; ++j) {
        #pragma unroll
        for (int i = -1; i <= 2; ++i) {
            int px = min(max(ix + i, 0), lw - 1), py = min(max(iy + j, 0), lh - 1);
            float dx = px - fx, dy = py - fy;
            float ws = __expf(-(dx * dx + dy * dy) * 0.5f);  // sigma espacial = 1 px baixa-res
            float4 lc = tex2D<float4>(g, (px + 0.5f) / lw, (py + 0.5f) / lh);
            float cr = lc.z - gc.z, cg = lc.y - gc.y, cb = lc.x - gc.x;
            float wr = __expf(-(cr * cr + cg * cg + cb * cb) * invRange);
            float wt = ws * wr + 1e-6f;
            sum += wt * lo[py * lw + px];
            wsum += wt;
        }
    }
    hi[y * w + x] = sum / wsum;
}

__device__ __forceinline__ unsigned int packBGRA(float4 c) {
    unsigned int b = __float2uint_rn(__saturatef(c.x) * 255.f);
    unsigned int g = __float2uint_rn(__saturatef(c.y) * 255.f);
    unsigned int r = __float2uint_rn(__saturatef(c.z) * 255.f);
    return b | (g << 8) | (r << 16) | (255u << 24);
}

__global__ void kWarp(cudaTextureObject_t src, const float* depth, int w, int h,
                      unsigned long long* buf, float maxDisp, float conv, float sign) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float d = depth[y * w + x];
    unsigned int col = packBGRA(tex2D<float4>(src, (x + 0.5f) / w, (y + 0.5f) / h));
    // chave = profundidade (maior = mais perto vence) | cor
    unsigned long long key =
        ((unsigned long long)(__float2uint_rn(__saturatef(d) * 65535.f) + 1u) << 32) | col;

    // d > conv: sai da tela (paralaxe cruzada); d < conv: fica atras da tela.
    float s = 0.5f * maxDisp * (d - conv) * sign;
    int xl = __float2int_rn(x + s);
    int xr = __float2int_rn(x - s);
    size_t row = (size_t)y * (2 * w);
    if (xl >= 0 && xl < w) atomicMax(&buf[row + xl], key);
    if (xr >= 0 && xr < w) atomicMax(&buf[row + w + xr], key);
}

__global__ void kFill(const unsigned long long* buf, int w, int h, uint8_t* out, size_t pitch,
                      int maxS) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= 2 * w || y >= h) return;
    int base = x < w ? 0 : w;
    int lx = x - base;
    const unsigned long long* row = buf + (size_t)y * 2 * w + base;
    unsigned long long k = row[lx];
    if (!k) {
        unsigned long long kl = 0, kr = 0;
        for (int i = 1; i <= maxS && !kl && lx - i >= 0; ++i) kl = row[lx - i];
        for (int i = 1; i <= maxS && !kr && lx + i < w; ++i) kr = row[lx + i];
        if (kl && kr) k = ((kl >> 32) < (kr >> 32)) ? kl : kr;  // fundo = menor profundidade
        else          k = kl ? kl : kr;
    }
    reinterpret_cast<unsigned int*>(out + (size_t)y * pitch)[x] =
        k ? (unsigned int)(k & 0xffffffffull) : 0xff000000u;
}

__global__ void kCursor(cudaSurfaceObject_t surf, const unsigned int* cur, int cw, int ch,
                        int cx, int cy, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= cw || y >= ch) return;
    int px = cx + x, py = cy + y;
    if (px < 0 || py < 0 || px >= w || py >= h) return;
    unsigned int c = cur[y * cw + x];
    unsigned int a = c >> 24;
    if (a == 0) return;
    uchar4 d;
    surf2Dread(&d, surf, px * 4, py);
    if (a == 1) {
        d.x = 255 - d.x; d.y = 255 - d.y; d.z = 255 - d.z;
    } else {
        unsigned int ia = 255 - a;
        d.x = (unsigned char)(((c & 255) * a + d.x * ia) / 255);
        d.y = (unsigned char)((((c >> 8) & 255) * a + d.y * ia) / 255);
        d.z = (unsigned char)((((c >> 16) & 255) * a + d.z * ia) / 255);
    }
    surf2Dwrite(d, surf, px * 4, py);
}

__global__ void kCopyToOut(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, int xOff) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 c = tex2D<float4>(src, (x + 0.5f) / w, (y + 0.5f) / h);
    reinterpret_cast<unsigned int*>(out + (size_t)y * pitch)[xOff + x] = packBGRA(c);
}

__device__ __forceinline__ float sampleY(const uint8_t* y, size_t pitch, bool p010, int x, int yy) {
    if (p010) return reinterpret_cast<const unsigned short*>(y + (size_t)yy * pitch)[x] * (1.f / 65535.f);
    return y[(size_t)yy * pitch + x] * (1.f / 255.f);
}
__device__ __forceinline__ float2 sampleUV(const uint8_t* uv, size_t pitch, bool p010, int x, int yy) {
    if (p010) {
        const unsigned short* r = reinterpret_cast<const unsigned short*>(uv + (size_t)yy * pitch);
        return make_float2(r[2 * x] * (1.f / 65535.f), r[2 * x + 1] * (1.f / 65535.f));
    }
    const uint8_t* r = uv + (size_t)yy * pitch;
    return make_float2(r[2 * x] * (1.f / 255.f), r[2 * x + 1] * (1.f / 255.f));
}

__global__ void kYuvToCanvas(const uint8_t* yp, size_t pitchY, const uint8_t* uvp, size_t pitchUV, bool p010,
                             int sx0, int sy0, int sw, int sh, float aspect, bool bt709,
                             cudaSurfaceObject_t canvas, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    // retangulo de destino com a proporcao correta (letterbox / pillarbox)
    float dw = (float)w, dh = (float)h;
    if (aspect > (float)w / h) dh = w / aspect; else dw = h * aspect;
    float ox = (w - dw) * 0.5f, oy = (h - dh) * 0.5f;
    float u = (x + 0.5f - ox) / dw, v = (y + 0.5f - oy) / dh;
    uchar4 o = make_uchar4(0, 0, 0, 255);
    if (u >= 0.f && u < 1.f && v >= 0.f && v < 1.f) {
        // bilinear no Y
        float fx = sx0 + u * sw - 0.5f, fy = sy0 + v * sh - 0.5f;
        int x0 = max((int)floorf(fx), sx0), y0 = max((int)floorf(fy), sy0);
        int x1 = min(x0 + 1, sx0 + sw - 1), y1 = min(y0 + 1, sy0 + sh - 1);
        float ax = fminf(fmaxf(fx - x0, 0.f), 1.f), ay = fminf(fmaxf(fy - y0, 0.f), 1.f);
        float Y = (sampleY(yp, pitchY, p010, x0, y0) * (1 - ax) + sampleY(yp, pitchY, p010, x1, y0) * ax) * (1 - ay) +
                  (sampleY(yp, pitchY, p010, x0, y1) * (1 - ax) + sampleY(yp, pitchY, p010, x1, y1) * ax) * ay;
        float2 C = sampleUV(uvp, pitchUV, p010, min(max((int)(fx * 0.5f + 0.25f), 0), (sx0 + sw) / 2 - 1),
                            min(max((int)(fy * 0.5f + 0.25f), 0), (sy0 + sh) / 2 - 1));
        // faixa limitada (16-235 / 16-240)
        float yl = (Y - 16.f / 255.f) * (255.f / 219.f);
        float cb = (C.x - 128.f / 255.f) * (255.f / 224.f);
        float cr = (C.y - 128.f / 255.f) * (255.f / 224.f);
        float r, g, b;
        if (bt709) { r = yl + 1.5748f * cr; g = yl - 0.1873f * cb - 0.4681f * cr; b = yl + 1.8556f * cb; }
        else       { r = yl + 1.4020f * cr; g = yl - 0.3441f * cb - 0.7141f * cr; b = yl + 1.7720f * cb; }
        o = make_uchar4((unsigned char)__float2uint_rn(__saturatef(b) * 255.f),
                        (unsigned char)__float2uint_rn(__saturatef(g) * 255.f),
                        (unsigned char)__float2uint_rn(__saturatef(r) * 255.f), 255);
    }
    surf2Dwrite(o, canvas, x * 4, y);
}

__global__ void kAmbient(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* rgb, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float3 acc = make_float3(0, 0, 0);
    const int N = 6;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            float u = u0 + (u1 - u0) * (x + (i + 0.5f) / N) / w;
            float v = v0 + (v1 - v0) * (y + (j + 0.5f) / N) / h;
            float4 c = tex2D<float4>(src, u, v);
            acc.x += c.z; acc.y += c.y; acc.z += c.x;  // BGRA -> RGB
        }
    const float k = 255.f / (N * N);
    uint8_t* o = rgb + (y * w + x) * 3;
    o[0] = (uint8_t)fminf(acc.x * k, 255.f);
    o[1] = (uint8_t)fminf(acc.y * k, 255.f);
    o[2] = (uint8_t)fminf(acc.z * k, 255.f);
}

// ---------------------------------------------------------------------------

void launchPreprocess(cudaTextureObject_t src, float* out, int w, int h, cudaStream_t s) {
    kPreprocess<<<grid2(w, h), kBlk, 0, s>>>(src, out, w, h);
}
void launchMinMax(const float* d, int n, unsigned int* mm, cudaStream_t s) {
    kInitMinMax<<<1, 1, 0, s>>>(mm);
    kMinMax<<<256, 256, 0, s>>>(d, n, mm);
}
void launchTemporal(const float* raw, float* hist, int n, float mn, float mx,
                    float alpha, float cut, bool reset, cudaStream_t s) {
    kTemporal<<<(n + 255) / 256, 256, 0, s>>>(raw, hist, n, mn, mx, alpha, cut, reset);
}
void launchUpsample(const float* lo, int lw, int lh, cudaTextureObject_t guide,
                    float* hi, int w, int h, cudaStream_t s) {
    kUpsample<<<grid2(w, h), kBlk, 0, s>>>(lo, lw, lh, guide, hi, w, h);
}
void launchWarp(cudaTextureObject_t src, const float* depth, int w, int h,
                unsigned long long* buf, float maxDisp, float conv, bool swapEyes, cudaStream_t s) {
    kWarp<<<grid2(w, h), kBlk, 0, s>>>(src, depth, w, h, buf, maxDisp, conv, swapEyes ? -1.f : 1.f);
}
void launchFill(const unsigned long long* buf, int w, int h, uint8_t* out, size_t pitch,
                int maxSearch, cudaStream_t s) {
    kFill<<<grid2(2 * w, h), kBlk, 0, s>>>(buf, w, h, out, pitch, maxSearch);
}
void launchCursor(cudaSurfaceObject_t surf, const unsigned int* cur, int cw, int ch, int cx, int cy,
                  int w, int h, cudaStream_t s) {
    kCursor<<<grid2(cw, ch), kBlk, 0, s>>>(surf, cur, cw, ch, cx, cy, w, h);
}
void launchCopyToOut(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, int xOff, cudaStream_t s) {
    kCopyToOut<<<grid2(w, h), kBlk, 0, s>>>(src, out, pitch, w, h, xOff);
}
void launchYuvToCanvas(const uint8_t* y, size_t pitchY, const uint8_t* uv, size_t pitchUV, bool p010,
                       int sx0, int sy0, int sw, int sh, float aspect, bool bt709,
                       cudaSurfaceObject_t canvas, int w, int h, cudaStream_t s) {
    kYuvToCanvas<<<grid2(w, h), kBlk, 0, s>>>(y, pitchY, uv, pitchUV, p010, sx0, sy0, sw, sh, aspect, bt709, canvas, w, h);
}
void launchAmbient(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* rgb, int w, int h,
                   cudaStream_t s) {
    kAmbient<<<grid2(w, h), kBlk, 0, s>>>(src, u0, v0, u1, v1, rgb, w, h);
}
