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
    // d > conv: sai da tela (paralaxe cruzada); d < conv: fica atras da tela.
    float s = 0.5f * maxDisp * (d - conv) * sign;
    // chave = profundidade (maior = mais perto vence) | deslocamento s (float).
    // A cor NAO e gravada aqui: o kFill amostra a imagem na posicao fracionaria exata
    // (x_destino -/+ s), com interpolacao bilinear - sem "degraus" de pixel inteiro.
    unsigned long long key =
        ((unsigned long long)(__float2uint_rn(__saturatef(d) * 65535.f) + 1u) << 32) |
        (unsigned long long)__float_as_uint(s);
    int xl = __float2int_rn(x + s);
    int xr = __float2int_rn(x - s);
    size_t row = (size_t)y * (2 * w);
    if (xl >= 0 && xl < w) atomicMax(&buf[row + xl], key);
    if (xr >= 0 && xr < w) atomicMax(&buf[row + w + xr], key);
}

__global__ void kFill(cudaTextureObject_t src, const unsigned long long* buf, int w, int h,
                      uint8_t* out, size_t pitch, int maxS) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= 2 * w || y >= h) return;
    const bool right = x >= w;
    int lx = right ? x - w : x;
    const unsigned long long* row = buf + (size_t)y * 2 * w + (right ? w : 0);
    // posicao de origem (fracionaria) na imagem 2D de um pixel de destino xt com deslocamento s
    auto srcX = [&](float xt, unsigned long long key) {
        const float s = __uint_as_float((unsigned int)(key & 0xffffffffull));
        return right ? xt + s : xt - s;
    };
    const float v = (y + 0.5f) / h;
    unsigned int col = 0xff000000u;
    const unsigned long long k = row[lx];
    if (k) {
        float sx = srcX((float)lx, k);
        // Pixel de fundo colado num buraco: na imagem original ele encosta no objeto da frente e tem a cor
        // misturada com a borda dele (contorno escuro). Usa a cor de um pouco mais para dentro do fundo.
        int hd = 0;
        for (int d = 1; d <= 2 && !hd; ++d) {
            if (lx + d < w && !row[lx + d]) hd = 1;
            else if (lx - d >= 0 && !row[lx - d]) hd = -1;
        }
        if (hd) {
            unsigned long long ko = 0;
            for (int i = 1; i <= maxS + 3 && !ko; ++i) {
                const int p = lx + hd * i;
                if (p < 0 || p >= w) break;
                ko = row[p];
            }
            if (!ko || (ko >> 32) > (k >> 32)) sx -= hd * 2.5f;  // o outro lado e mais perto: este e o fundo
        }
        col = packBGRA(tex2D<float4>(src, (sx + 0.5f) / w, v));
    } else {
        // Oclusao (area que estava escondida atras de um objeto mais perto): usa sempre o lado do FUNDO
        // (amostrar na posicao do fundo repetiria o objeto da frente).
        unsigned long long kl = 0, kr = 0;
        int il = 0, ir = 0;
        for (int i = 1; i <= maxS && !kl && lx - i >= 0; ++i) { kl = row[lx - i]; il = i; }
        for (int i = 1; i <= maxS && !kr && lx + i < w; ++i) { kr = row[lx + i]; ir = i; }
        unsigned long long kb = 0;
        int xb = lx;
        if (kl && kr) { if ((kl >> 32) < (kr >> 32)) { kb = kl; xb = lx - il; } else { kb = kr; xb = lx + ir; } }
        else if (kl) { kb = kl; xb = lx - il; }
        else if (kr) { kb = kr; xb = lx + ir; }
        if (kb) {
            // Continua o fundo a partir da borda dele, alguns pixels para dentro do fundo (os pixels
            // colados no objeto sao uma mistura com a borda escura dele: era o contorno escuro).
            // Sem espelho (que refletia as linhas do piso): a cor da borda do fundo e estendida e
            // desfocada na vertical, mais quanto mais longe da borda, para o preenchimento ficar macio.
            const float away = xb < lx ? -1.f : 1.f;
            const float sx = srcX((float)xb, kb) + away * 2.5f;
            const float dist = fabsf((float)(xb - lx));
            const float r = (1.f + dist * 0.4f) / h;
            const float u = (sx + 0.5f) / w;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float ws = 0.f;
            for (int j = -2; j <= 2; ++j) {
                const float wt = 3.f - fabsf((float)j);
                float4 cs = tex2D<float4>(src, u, v + j * r);
                acc.x += cs.x * wt; acc.y += cs.y * wt; acc.z += cs.z * wt;
                ws += wt;
            }
            col = packBGRA(make_float4(acc.x / ws, acc.y / ws, acc.z / ws, 1.f));
        }
    }
    reinterpret_cast<unsigned int*>(out + (size_t)y * pitch)[x] = col;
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

__device__ __forceinline__ float srgbEncode(float v) {
    v = fminf(fmaxf(v, 0.f), 1.f);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * __powf(v, 1.f / 2.4f) - 0.055f;
}
__device__ __forceinline__ float srgbDecode(float v) {
    return v <= 0.04045f ? v / 12.92f : __powf((v + 0.055f) / 1.055f, 2.4f);
}

// Tone mapping em luz linear relativa ao branco SDR (1.0 = branco do SDR): linear ate 0.6, depois
// compressao exponencial suave (derivada continua) que se aproxima de 1. Aplicado no maior canal (preserva o matiz).
__device__ __forceinline__ float3 toneMap(float3 c) {
    const float ks = 0.6f;
    float m = fmaxf(fmaxf(c.x, c.y), c.z);
    if (m > ks) {
        float mt = ks + (1.f - ks) * (1.f - __expf(-(m - ks) / (1.f - ks)));
        float k = mt / m;
        c.x *= k; c.y *= k; c.z *= k;
    }
    return c;
}

__device__ __forceinline__ float pqEotf(float e) {  // -> nits
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float p = __powf(fmaxf(e, 0.f), 1.f / m2);
    return 10000.f * __powf(fmaxf(p - c1, 0.f) / (c2 - c3 * p), 1.f / m1);
}
__device__ __forceinline__ float hlgInv(float e) {  // -> luz de cena 0..1
    const float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
    return e <= 0.5f ? e * e / 3.f : (__expf((e - c) / a) + b) / 12.f;
}

__global__ void kYuvToCanvas(const uint8_t* yp, size_t pitchY, const uint8_t* uvp, size_t pitchUV, bool p010,
                             int sx0, int sy0, int sw, int sh, float aspect, int matrix, int transfer, float peakNits,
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
        if (matrix == 2)      { r = yl + 1.4746f * cr; g = yl - 0.16455f * cb - 0.57135f * cr; b = yl + 1.8814f * cb; }
        else if (matrix == 1) { r = yl + 1.5748f * cr; g = yl - 0.1873f * cb - 0.4681f * cr; b = yl + 1.8556f * cb; }
        else                  { r = yl + 1.4020f * cr; g = yl - 0.3441f * cb - 0.7141f * cr; b = yl + 1.7720f * cb; }
        if (transfer != 0) {
            // HDR -> SDR: luz linear em nits, BT.2020 -> BT.709, tone mapping e codificacao sRGB
            r = fminf(fmaxf(r, 0.f), 1.f); g = fminf(fmaxf(g, 0.f), 1.f); b = fminf(fmaxf(b, 0.f), 1.f);
            float R, G, B;
            if (transfer == 1) { R = pqEotf(r); G = pqEotf(g); B = pqEotf(b); }
            else {
                R = hlgInv(r); G = hlgInv(g); B = hlgInv(b);
                float Ys = 0.2627f * R + 0.6780f * G + 0.0593f * B;
                float k = 1000.f * __powf(fmaxf(Ys, 1e-6f), 0.2f);  // OOTF (gama 1.2, 1000 nits)
                R *= k; G *= k; B *= k;
            }
            const float inv = 1.f / 203.f;  // branco de referencia do SDR (BT.2408)
            float3 c = make_float3(( 1.6605f * R - 0.5876f * G - 0.0728f * B) * inv,
                                   (-0.1246f * R + 1.1329f * G - 0.0083f * B) * inv,
                                   (-0.0182f * R - 0.1006f * G + 1.1187f * B) * inv);
            c.x = fmaxf(c.x, 0.f); c.y = fmaxf(c.y, 0.f); c.z = fmaxf(c.z, 0.f);
            c = toneMap(c);
            r = srgbEncode(c.x); g = srgbEncode(c.y); b = srgbEncode(c.z);
            (void)peakNits;
        }
        o = make_uchar4((unsigned char)__float2uint_rn(__saturatef(b) * 255.f),
                        (unsigned char)__float2uint_rn(__saturatef(g) * 255.f),
                        (unsigned char)__float2uint_rn(__saturatef(r) * 255.f), 255);
    }
    surf2Dwrite(o, canvas, x * 4, y);
}

__global__ void kHdrToSdr(cudaTextureObject_t src, cudaSurfaceObject_t dst, int w, int h, float scale) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 v = tex2D<float4>(src, (x + 0.5f) / w, (y + 0.5f) / h);  // scRGB: R,G,B lineares (709)
    float3 c = make_float3(fmaxf(v.x * scale, 0.f), fmaxf(v.y * scale, 0.f), fmaxf(v.z * scale, 0.f));
    c = toneMap(c);
    uchar4 o = make_uchar4((unsigned char)__float2uint_rn(srgbEncode(c.z) * 255.f),
                           (unsigned char)__float2uint_rn(srgbEncode(c.y) * 255.f),
                           (unsigned char)__float2uint_rn(srgbEncode(c.x) * 255.f), 255);
    surf2Dwrite(o, dst, x * 4, y);
}

__device__ __forceinline__ float3 ldBGRA(const uint8_t* base, size_t pitch, int x, int y) {
    uchar4 c = reinterpret_cast<const uchar4*>(base + (size_t)y * pitch)[x];
    return make_float3(c.z * (1.f / 255.f), c.y * (1.f / 255.f), c.x * (1.f / 255.f));
}

__device__ __forceinline__ float3 applyPic(float3 c, const PostParams& p) {
    c.x = (c.x - 0.5f) * p.contrast + 0.5f + p.bright;
    c.y = (c.y - 0.5f) * p.contrast + 0.5f + p.bright;
    c.z = (c.z - 0.5f) * p.contrast + 0.5f + p.bright;
    float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    c.x = l + (c.x - l) * p.sat; c.y = l + (c.y - l) * p.sat; c.z = l + (c.z - l) * p.sat;
    if (p.gamma != 1.f) {
        float ig = 1.f / p.gamma;
        c.x = __powf(fmaxf(c.x, 0.f), ig); c.y = __powf(fmaxf(c.y, 0.f), ig); c.z = __powf(fmaxf(c.z, 0.f), ig);
    }
    return c;
}

// Nitidez adaptativa ao contraste (estilo AMD CAS, cruz de 4 vizinhos dentro do mesmo olho) + ajustes de cor.
__global__ void kPost(const uint8_t* src, size_t sp, uint8_t* dst, size_t dp, int w, int eyeW, int h, PostParams p) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float3 c = ldBGRA(src, sp, x, y);
    if (p.sharp > 0.f) {
        int e0 = (x / eyeW) * eyeW, e1 = e0 + eyeW - 1;
        float3 a = ldBGRA(src, sp, max(x - 1, e0), y), b = ldBGRA(src, sp, min(x + 1, e1), y);
        float3 u = ldBGRA(src, sp, x, max(y - 1, 0)), d = ldBGRA(src, sp, x, min(y + 1, h - 1));
        float mn = fminf(fminf(fminf(a.y, b.y), fminf(u.y, d.y)), c.y);
        float mx = fmaxf(fmaxf(fmaxf(a.y, b.y), fmaxf(u.y, d.y)), c.y);
        float amp = sqrtf(__saturatef(fminf(mn, 1.f - mx) / fmaxf(mx, 1e-4f)));
        float wt = -amp * (0.125f + 0.075f * p.sharp) * p.sharp * 1.6f;
        float inv = 1.f / (1.f + 4.f * wt);
        c.x = (c.x + wt * (a.x + b.x + u.x + d.x)) * inv;
        c.y = (c.y + wt * (a.y + b.y + u.y + d.y)) * inv;
        c.z = (c.z + wt * (a.z + b.z + u.z + d.z)) * inv;
    }
    c = applyPic(c, p);
    reinterpret_cast<unsigned int*>(dst + (size_t)y * dp)[x] = packBGRA(make_float4(c.z, c.y, c.x, 1.f));
}

__global__ void kBarStats(cudaTextureObject_t src, unsigned int* rowMax, unsigned int* colMax) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= kBarCols || y >= kBarRows) return;
    float m = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float4 c = tex2D<float4>(src, (x + 0.25f + 0.5f * i) / kBarCols, (y + 0.25f + 0.5f * j) / kBarRows);
            m = fmaxf(m, 0.114f * c.x + 0.587f * c.y + 0.299f * c.z);
        }
    unsigned int v = __float2uint_rn(__saturatef(m) * 255.f);
    atomicMax(&rowMax[y], v);
    atomicMax(&colMax[x], v);
}

__global__ void kAmbThumb(cudaTextureObject_t src, float4 rect, float4* thumb) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= kThumbW || y >= kThumbH) return;
    float3 acc = make_float3(0, 0, 0);
    const float cw = (rect.z - rect.x) / kThumbW, ch = (rect.w - rect.y) / kThumbH;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 c = tex2D<float4>(src, rect.x + (x + (i + 0.5f) * 0.25f) * cw, rect.y + (y + (j + 0.5f) * 0.25f) * ch);
            acc.x += c.z; acc.y += c.y; acc.z += c.x;
        }
    thumb[y * kThumbW + x] = make_float4(acc.x / 16.f, acc.y / 16.f, acc.z / 16.f, 1.f);
}

__device__ __forceinline__ float3 thumbAt(const float4* t, float tx, float ty) {
    // bilinear na miniatura (coordenadas em texels)
    tx = fminf(fmaxf(tx - 0.5f, 0.f), kThumbW - 1.001f);
    ty = fminf(fmaxf(ty - 0.5f, 0.f), kThumbH - 1.001f);
    int x0 = (int)tx, y0 = (int)ty;
    float ax = tx - x0, ay = ty - y0;
    float4 a = t[y0 * kThumbW + x0], b = t[y0 * kThumbW + x0 + 1];
    float4 c = t[(y0 + 1) * kThumbW + x0], d = t[(y0 + 1) * kThumbW + x0 + 1];
    return make_float3((a.x * (1 - ax) + b.x * ax) * (1 - ay) + (c.x * (1 - ax) + d.x * ax) * ay,
                       (a.y * (1 - ax) + b.y * ax) * (1 - ay) + (c.y * (1 - ax) + d.y * ax) * ay,
                       (a.z * (1 - ax) + b.z * ax) * (1 - ay) + (c.z * (1 - ax) + d.z * ax) * ay);
}

// Panorama equiretangular em volta do usuario: cada direcao fora da tela pega a borda mais proxima
// da imagem (esticada) com desfoque que cresce com a distancia angular, e escurece em direcao as costas.
// Minimo e media da luminancia da miniatura (1 bloco), suavizados no tempo para o fundo nao piscar.
__global__ void kThumbStats(const float4* thumb, float* stats) {
    __shared__ float smin[256], ssum[256];
    float mn = 1.f, sm = 0.f;
    for (int i = threadIdx.x; i < kThumbW * kThumbH; i += 256) {
        float4 c = thumb[i];
        float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        mn = fminf(mn, l);
        sm += l;
    }
    smin[threadIdx.x] = mn;
    ssum[threadIdx.x] = sm;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smin[threadIdx.x] = fminf(smin[threadIdx.x], smin[threadIdx.x + s]);
            ssum[threadIdx.x] += ssum[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float m = smin[0], a = ssum[0] / (kThumbW * kThumbH);
        if (stats[3] == 0.f) { stats[0] = m; stats[1] = a; stats[3] = 1.f; }
        else { stats[0] += 0.3f * (m - stats[0]); stats[1] += 0.3f * (a - stats[1]); }
    }
}

__global__ void kAmbPano(const float4* thumb, uint8_t* rgb, int pw, int ph, float angX, float angY, float blur,
                         float bright, PostParams p, int mode, int lumSrc, const float* stats) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const float PI = 3.14159265f;
    float lon = ((x + 0.5f) / pw - 0.5f) * 2.f * PI;
    float lat = (0.5f - (y + 0.5f) / ph) * PI;
    float px = lon / angX, py = lat / angY;
    float dx = fmaxf(fabsf(px) - 1.f, 0.f) * angX, dy = fmaxf(fabsf(py) - 1.f, 0.f) * angY;
    float dist = sqrtf(dx * dx + dy * dy);  // radianos fora da tela
    // ponto da borda na linha que sai do centro da tela (nos cantos, cada direcao pega um pixel diferente)
    float m = fmaxf(fmaxf(fabsf(px), fabsf(py)), 1.f);
    float u = (px / m) * 0.5f + 0.5f;
    float v = 0.5f - (py / m) * 0.5f;
    float cx = u * kThumbW, cy = v * kThumbH;
    float r = fminf(1.5f + blur * (3.f + 26.f * dist), 30.f);
    float3 acc = thumbAt(thumb, cx, cy);
    float n = 1.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {  // disco com angulo aureo
        float rr = r * sqrtf((i + 0.5f) / 16.f);
        float a = i * 2.39996f;
        float3 c = thumbAt(thumb, cx + rr * __cosf(a), cy + rr * __sinf(a) * 0.75f);
        acc.x += c.x; acc.y += c.y; acc.z += c.z;
        n += 1.f;
    }
    float3 c = make_float3(acc.x / n, acc.y / n, acc.z / n);
    c = applyPic(c, p);
    if (mode == 1) {
        // matiz oposta com a mesma saturacao: cada canal espelhado entre o maior e o menor
        float mx = fmaxf(fmaxf(c.x, c.y), c.z), mn = fminf(fminf(c.x, c.y), c.z);
        c = make_float3(mx + mn - c.x, mx + mn - c.y, mx + mn - c.z);
    }
    if (lumSrc > 0) {
        // brilho alvo: inverso do ponto mais escuro da imagem, ou a media de luminosidade da tela
        float target = lumSrc == 1 ? 1.f - stats[0] : stats[1];
        float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        float k = fminf(target / fmaxf(l, 0.03f), 4.f);
        c.x *= k; c.y *= k; c.z *= k;
    }
    float f = bright * __expf(-dist * 0.55f);
    int o = (y * pw + x) * 3;
    rgb[o + 0] = (uint8_t)__float2uint_rn(__saturatef(c.x * f) * 255.f);
    rgb[o + 1] = (uint8_t)__float2uint_rn(__saturatef(c.y * f) * 255.f);
    rgb[o + 2] = (uint8_t)__float2uint_rn(__saturatef(c.z * f) * 255.f);
}

__global__ void kOverlay(uint8_t* dst, size_t pitch, const uchar4* ov, int ow, int oh, int x0, int y0, int eyeW,
                         int h, int eyes, int shift) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= ow || y >= oh) return;
    uchar4 s = ov[y * ow + x];
    if (s.w == 0) return;
    int py = y0 + y;
    if (py < 0 || py >= h) return;
    for (int e = 0; e < eyes; ++e) {
        int px = x0 + x + (eyes == 2 ? (e == 0 ? shift : -shift) : 0);
        if (px < 0 || px >= eyeW) continue;
        uchar4* d = reinterpret_cast<uchar4*>(dst + (size_t)py * pitch) + e * eyeW + px;
        uchar4 c = *d;
        unsigned int ia = 255 - s.w;
        c.x = (unsigned char)min(255u, s.x + (c.x * ia + 127) / 255);
        c.y = (unsigned char)min(255u, s.y + (c.y * ia + 127) / 255);
        c.z = (unsigned char)min(255u, s.z + (c.z * ia + 127) / 255);
        *d = c;
    }
}

__global__ void kLuma(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 c = tex2D<float4>(src, (x + 0.5f) / w, (y + 0.5f) / h);
    out[(size_t)y * pitch + x] = (uint8_t)__float2uint_rn(__saturatef(0.114f * c.x + 0.587f * c.y + 0.299f * c.z) * 255.f);
}

__global__ void kTemporalFlow(const float* raw, const float* hin, float* hout, int w, int h,
                              const short2* flow, size_t fpitch, int fw, int fh,
                              float mn, float mx, float alpha, float cut) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    int gx = min(x >> 2, fw - 1), gy = min(y >> 2, fh - 1);
    short2 f = reinterpret_cast<const short2*>(reinterpret_cast<const uint8_t*>(flow) + (size_t)gy * fpitch)[gx];
    // fluxo do frame atual para o anterior: onde este pixel estava no frame anterior
    float sx = fminf(fmaxf(x + f.x * (1.f / 32.f), 0.f), w - 1.001f);
    float sy = fminf(fmaxf(y + f.y * (1.f / 32.f), 0.f), h - 1.001f);
    int x0 = (int)sx, y0 = (int)sy;
    float ax = sx - x0, ay = sy - y0;
    const float* r0 = hin + (size_t)y0 * w;
    const float* r1 = r0 + w;
    float p = (r0[x0] * (1 - ax) + r0[x0 + 1] * ax) * (1 - ay) + (r1[x0] * (1 - ax) + r1[x0 + 1] * ax) * ay;
    float o = p;
    if (raw) {
        float d = (fmaxf(raw[y * w + x], 0.f) - mn) / fmaxf(mx - mn, 1e-6f);
        d = fminf(fmaxf(d, 0.f), 1.f);
        o = fabsf(d - p) > cut ? d : p + alpha * (d - p);
    }
    hout[y * w + x] = o;
}

__global__ void kGameDisparity(cudaTextureObject_t depth, float* out, int w, int h, int reversed, bool flipY, float* stats) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float v = (y + 0.5f) / h;
    if (flipY) v = 1.f - v;
    const float raw = tex2D<float>(depth, (x + 0.5f) / w, v);
    // Z normal: a maior parte da cena (longe) fica perto de 1; Z invertido: perto de 0.
    const bool rev = reversed < 0 ? (stats[0] < 0.5f) : (reversed == 1);
    out[(size_t)y * w + x] = rev ? raw : 1.f - raw;
    if ((x & 63) == 0 && (y & 63) == 0) {
        const float n = (float)(((w + 63) / 64) * ((h + 63) / 64));
        atomicAdd(&stats[1], raw / n);
    }
}

__global__ void kGameColor(cudaTextureObject_t src, int fmt, cudaSurfaceObject_t dst, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float r, g, b;
    if (fmt == 2) {
        const unsigned int v = tex2D<unsigned int>(src, x + 0.5f, y + 0.5f);
        r = (v & 1023) / 1023.f; g = ((v >> 10) & 1023) / 1023.f; b = ((v >> 20) & 1023) / 1023.f;
    } else {
        const float4 c = tex2D<float4>(src, x + 0.5f, y + 0.5f);
        if (fmt == 1) { r = c.z; g = c.y; b = c.x; } else { r = c.x; g = c.y; b = c.z; }
        if (fmt == 3) {  // scRGB linear: mesmo tone mapping do desktop HDR
            float3 t = toneMap(make_float3(fmaxf(r * 0.4f, 0.f), fmaxf(g * 0.4f, 0.f), fmaxf(b * 0.4f, 0.f)));
            r = srgbEncode(t.x); g = srgbEncode(t.y); b = srgbEncode(t.z);
        }
    }
    surf2Dwrite(make_uchar4((unsigned char)__float2uint_rn(__saturatef(b) * 255.f),
                            (unsigned char)__float2uint_rn(__saturatef(g) * 255.f),
                            (unsigned char)__float2uint_rn(__saturatef(r) * 255.f), 255),
                dst, x * 4, y);
}

__global__ void kGameStats(float* stats) {  // aplica a media do frame com suavizacao e zera o acumulador
    stats[0] = stats[2] == 0.f ? stats[1] : stats[0] * 0.95f + stats[1] * 0.05f;
    stats[2] = 1.f;
    stats[1] = 0.f;
}

__global__ void kNormCurve(float* d, int n, float mn, float mx, float curve) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = (fmaxf(d[i], 0.f) - mn) / fmaxf(mx - mn, 1e-6f);
    d[i] = __powf(fminf(fmaxf(v, 0.f), 1.f), curve);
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
void launchFill(cudaTextureObject_t src, const unsigned long long* buf, int w, int h, uint8_t* out, size_t pitch,
                int maxSearch, cudaStream_t s) {
    kFill<<<grid2(2 * w, h), kBlk, 0, s>>>(src, buf, w, h, out, pitch, maxSearch);
}
void launchCursor(cudaSurfaceObject_t surf, const unsigned int* cur, int cw, int ch, int cx, int cy,
                  int w, int h, cudaStream_t s) {
    kCursor<<<grid2(cw, ch), kBlk, 0, s>>>(surf, cur, cw, ch, cx, cy, w, h);
}
void launchCopyToOut(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, int xOff, cudaStream_t s) {
    kCopyToOut<<<grid2(w, h), kBlk, 0, s>>>(src, out, pitch, w, h, xOff);
}
void launchYuvToCanvas(const uint8_t* y, size_t pitchY, const uint8_t* uv, size_t pitchUV, bool p010,
                       int sx0, int sy0, int sw, int sh, float aspect, int matrix, int transfer, float peakNits,
                       cudaSurfaceObject_t canvas, int w, int h, cudaStream_t s) {
    kYuvToCanvas<<<grid2(w, h), kBlk, 0, s>>>(y, pitchY, uv, pitchUV, p010, sx0, sy0, sw, sh, aspect, matrix,
                                              transfer, peakNits, canvas, w, h);
}
void launchHdrToSdr(cudaTextureObject_t srcF16, cudaSurfaceObject_t dst, int w, int h, float sdrWhite, float peak,
                    cudaStream_t s) {
    (void)peak;
    kHdrToSdr<<<grid2(w, h), kBlk, 0, s>>>(srcF16, dst, w, h, 80.f / fmaxf(sdrWhite, 80.f));
}
void launchPost(const uint8_t* src, size_t srcPitch, uint8_t* dst, size_t dstPitch, int w, int eyeW, int h,
                PostParams p, cudaStream_t s) {
    kPost<<<grid2(w, h), kBlk, 0, s>>>(src, srcPitch, dst, dstPitch, w, eyeW, h, p);
}
void launchBarStats(cudaTextureObject_t src, unsigned int* rowMax, unsigned int* colMax, cudaStream_t s) {
    cudaMemsetAsync(rowMax, 0, kBarRows * sizeof(unsigned int), s);
    cudaMemsetAsync(colMax, 0, kBarCols * sizeof(unsigned int), s);
    kBarStats<<<grid2(kBarCols, kBarRows), kBlk, 0, s>>>(src, rowMax, colMax);
}
void launchAmbThumb(cudaTextureObject_t src, float4 rect, float4* thumb, cudaStream_t s) {
    kAmbThumb<<<grid2(kThumbW, kThumbH), kBlk, 0, s>>>(src, rect, thumb);
}
void launchAmbPano(const float4* thumb, uint8_t* rgb, int pw, int ph, float angX, float angY, float blur,
                   float bright, PostParams p, int mode, int lumSrc, float* stats, cudaStream_t s) {
    if (lumSrc > 0) kThumbStats<<<1, 256, 0, s>>>(thumb, stats);
    kAmbPano<<<grid2(pw, ph), kBlk, 0, s>>>(thumb, rgb, pw, ph, fmaxf(angX, 0.05f), fmaxf(angY, 0.05f), blur,
                                            bright, p, mode, lumSrc, stats);
}
void launchOverlay(uint8_t* dst, size_t pitch, const uchar4* ov, int ow, int oh, int x, int y, int eyeW, int h,
                   bool stereo, int shift, cudaStream_t s) {
    kOverlay<<<grid2(ow, oh), kBlk, 0, s>>>(dst, pitch, ov, ow, oh, x, y, eyeW, h, stereo ? 2 : 1, shift);
}
void launchLuma(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, cudaStream_t s) {
    kLuma<<<grid2(w, h), kBlk, 0, s>>>(src, out, pitch, w, h);
}
void launchTemporalFlow(const float* raw, const float* histIn, float* histOut, int w, int h,
                        const short2* flow, size_t flowPitch, int fw, int fh,
                        float mn, float mx, float alpha, float cut, cudaStream_t s) {
    kTemporalFlow<<<grid2(w, h), kBlk, 0, s>>>(raw, histIn, histOut, w, h, flow, flowPitch, fw, fh, mn, mx, alpha, cut);
}
void launchGameDisparity(cudaTextureObject_t depth, float* out, int w, int h, int reversed, bool flipY, float* stats,
                         cudaStream_t s) {
    kGameDisparity<<<grid2(w, h), kBlk, 0, s>>>(depth, out, w, h, reversed, flipY, stats);
    kGameStats<<<1, 1, 0, s>>>(stats);
}
void launchNormCurve(float* d, int n, float mn, float mx, float curve, cudaStream_t s) {
    kNormCurve<<<(n + 255) / 256, 256, 0, s>>>(d, n, mn, mx, curve);
}
void launchGameColor(cudaTextureObject_t src, int fmt, cudaSurfaceObject_t dst, int w, int h, cudaStream_t s) {
    kGameColor<<<grid2(w, h), kBlk, 0, s>>>(src, fmt, dst, w, h);
}
