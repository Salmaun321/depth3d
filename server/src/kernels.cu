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
