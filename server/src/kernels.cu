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

__global__ void kCopyRegion(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* out, size_t pitch,
                            int w, int h, int xOff) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 c = tex2D<float4>(src, u0 + (u1 - u0) * (x + 0.5f) / w, v0 + (v1 - v0) * (y + 0.5f) / h);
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

// ---- HDR -> SDR ----
__device__ __forceinline__ float pqToNits(float e) {  // SMPTE ST 2084 (EOTF)
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float p = __powf(fmaxf(e, 0.f), 1.f / m2);
    return 10000.f * __powf(fmaxf(p - c1, 0.f) / (c2 - c3 * p), 1.f / m1);
}
__device__ __forceinline__ float hlgToLinear(float e) {  // ARIB STD-B67 (OETF inversa), 0..1
    const float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
    return e <= 0.5f ? e * e / 3.f : (__expf((e - c) / a) + b) / 12.f;
}
__device__ __forceinline__ float srgbEncode(float v) {
    v = __saturatef(v);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * __powf(v, 1.f / 2.4f) - 0.055f;
}
// R'G'B' (BT.2020, PQ/HLG) -> RGB SDR BT.709 ja codificado em sRGB.
__device__ float3 hdrToSdr(float r, float g, float b, int hdr, float peakNits) {
    const float refWhite = 203.f;  // branco de referencia HDR (ITU-R BT.2408) -> branco SDR
    float R, G, B;
    if (hdr == 1) {
        R = pqToNits(r) / refWhite; G = pqToNits(g) / refWhite; B = pqToNits(b) / refWhite;
    } else {
        // HLG: sistema de referencia de 1000 nits com gama 1.2 aplicada na luminancia
        R = hlgToLinear(r); G = hlgToLinear(g); B = hlgToLinear(b);
        float Ys = 0.2627f * R + 0.6780f * G + 0.0593f * B;
        float k = 1000.f * __powf(fmaxf(Ys, 1e-6f), 0.2f) / refWhite;
        R *= k; G *= k; B *= k;
        peakNits = 1000.f;
    }
    // Tone mapping na luminancia (Reinhard estendido): preserva a cor e comprime os brilhos
    const float Lw = fmaxf(peakNits / refWhite, 1.f);
    float Y = 0.2627f * R + 0.6780f * G + 0.0593f * B;
    if (Y > 1e-6f) {
        float Yd = Y * (1.f + Y / (Lw * Lw)) / (1.f + Y);
        float s = Yd / Y;
        R *= s; G *= s; B *= s;
    }
    // Gamut BT.2020 -> BT.709
    float r7 = 1.6605f * R - 0.5876f * G - 0.0728f * B;
    float g7 = -0.1246f * R + 1.1329f * G - 0.0083f * B;
    float b7 = -0.0182f * R - 0.1006f * G + 1.1187f * B;
    // fora do gamut: mistura com a luminancia em vez de cortar (evita cores "estouradas")
    float mn = fminf(r7, fminf(g7, b7));
    if (mn < 0.f) {
        float Y7 = 0.2126f * r7 + 0.7152f * g7 + 0.0722f * b7;
        float t = Y7 / fmaxf(Y7 - mn, 1e-6f);
        r7 = Y7 + (r7 - Y7) * t; g7 = Y7 + (g7 - Y7) * t; b7 = Y7 + (b7 - Y7) * t;
    }
    return make_float3(srgbEncode(r7), srgbEncode(g7), srgbEncode(b7));
}

__global__ void kYuvToCanvas(const uint8_t* yp, size_t pitchY, const uint8_t* uvp, size_t pitchUV, bool p010,
                             int sx0, int sy0, int sw, int sh, float aspect, bool bt709,
                             cudaSurfaceObject_t canvas, int w, int h, int hdr, float peakNits) {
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
        if (hdr)        { r = yl + 1.4746f * cr; g = yl - 0.16455f * cb - 0.57135f * cr; b = yl + 1.8814f * cb; }  // BT.2020
        else if (bt709) { r = yl + 1.5748f * cr; g = yl - 0.1873f * cb - 0.4681f * cr; b = yl + 1.8556f * cb; }
        else            { r = yl + 1.4020f * cr; g = yl - 0.3441f * cb - 0.7141f * cr; b = yl + 1.7720f * cb; }
        if (hdr) {
            float3 o3 = hdrToSdr(__saturatef(r), __saturatef(g), __saturatef(b), hdr, peakNits);
            r = o3.x; g = o3.y; b = o3.z;
        }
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

__global__ void kLuma(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float4 c = tex2D<float4>(src, (x + 0.5f) / w, (y + 0.5f) / h);
    out[(size_t)y * pitch + x] = (uint8_t)__float2uint_rn(__saturatef(0.114f * c.x + 0.587f * c.y + 0.299f * c.z) * 255.f);
}

__global__ void kEma(const unsigned int* mm, float* ema, bool reset) {
    float mn = __uint_as_float(mm[0]), mx = __uint_as_float(mm[1]);
    if (reset || !(ema[1] > ema[0])) { ema[0] = mn; ema[1] = mx; }
    else { ema[0] += 0.1f * (mn - ema[0]); ema[1] += 0.1f * (mx - ema[1]); }
}

__global__ void kNormalize(const float* raw, const float* ema, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = (fmaxf(raw[i], 0.f) - ema[0]) / fmaxf(ema[1] - ema[0], 1e-6f);
    out[i] = fminf(fmaxf(d, 0.f), 1.f);
}

__device__ __forceinline__ float bilin(const float* m, int w, int h, float x, float y) {
    x = fminf(fmaxf(x, 0.f), w - 1.001f);
    y = fminf(fmaxf(y, 0.f), h - 1.001f);
    int x0 = (int)x, y0 = (int)y;
    float ax = x - x0, ay = y - y0;
    const float* r0 = m + (size_t)y0 * w;
    const float* r1 = r0 + w;
    return (r0[x0] * (1 - ax) + r0[x0 + 1] * ax) * (1 - ay) + (r1[x0] * (1 - ax) + r1[x0 + 1] * ax) * ay;
}

__global__ void kWarpFlow(const float* src, float* dst, int w, int h, const short2* flow, size_t fpitch, int fw, int fh) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    // vetor (grade 4x4, S10.5) interpolado: do pixel atual para onde ele estava no frame anterior
    float gx = fminf(fmaxf((x + 0.5f) / 4.f - 0.5f, 0.f), fw - 1.001f);
    float gy = fminf(fmaxf((y + 0.5f) / 4.f - 0.5f, 0.f), fh - 1.001f);
    int x0 = (int)gx, y0 = (int)gy;
    float ax = gx - x0, ay = gy - y0;
    auto F = [&](int xx, int yy) {
        short2 v = reinterpret_cast<const short2*>(reinterpret_cast<const char*>(flow) + (size_t)yy * fpitch)[xx];
        return make_float2(v.x / 32.f, v.y / 32.f);
    };
    float2 a = F(x0, y0), b = F(min(x0 + 1, fw - 1), y0), c = F(x0, min(y0 + 1, fh - 1)), d = F(min(x0 + 1, fw - 1), min(y0 + 1, fh - 1));
    float fx = (a.x * (1 - ax) + b.x * ax) * (1 - ay) + (c.x * (1 - ax) + d.x * ax) * ay;
    float fy = (a.y * (1 - ax) + b.y * ax) * (1 - ay) + (c.y * (1 - ax) + d.y * ax) * ay;
    dst[(size_t)y * w + x] = bilin(src, w, h, x + fx, y + fy);
}

__global__ void kMerge(const float* fresh, float* hist, int n, float alpha, float cut, bool reset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = fresh[i], p = hist[i];
    hist[i] = (reset || fabsf(d - p) > cut) ? d : p + alpha * (d - p);
}

__global__ void kGameDisparity(cudaTextureObject_t depth, float* out, int w, int h, int reversed, bool flipY, float* stats) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= w || y >= h) return;
    float v = (y + 0.5f) / h;
    if (flipY) v = 1.f - v;
    const float raw = tex2D<float>(depth, (x + 0.5f) / w, v);
    // Z normal: a maior parte da cena (longe) fica perto de 1; Z invertido: perto de 0.
    const bool rev = reversed < 0 ? (stats[0] < 0.5f) : (reversed == 1);
    // z_ndc ~ 1 - near/z (normal) ou near/z (invertido): ambos dao disparidade ~ 1/z
    out[(size_t)y * w + x] = rev ? raw : 1.f - raw;
    // media aproximada (amostra 1 pixel a cada 64x64) para a deteccao automatica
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
        if (fmt == 3) {  // scRGB linear (1.0 = 80 nits): tone mapping simples e sRGB
            auto tm = [](float v) {
                v = fmaxf(v * 0.8f, 0.f);
                v = v / (1.f + v);
                return v <= 0.0031308f ? 12.92f * v : 1.055f * __powf(v, 1.f / 2.4f) - 0.055f;
            };
            r = tm(r); g = tm(g); b = tm(b);
        }
    }
    surf2Dwrite(make_uchar4((unsigned char)__float2uint_rn(__saturatef(b) * 255.f),
                            (unsigned char)__float2uint_rn(__saturatef(g) * 255.f),
                            (unsigned char)__float2uint_rn(__saturatef(r) * 255.f), 255),
                dst, x * 4, y);
}

__global__ void kGameStats(float* stats) {  // 1 thread: aplica a media do frame com suavizacao e zera o acumulador
    stats[0] = stats[2] == 0.f ? stats[1] : stats[0] * 0.95f + stats[1] * 0.05f;
    stats[2] = 1.f;
    stats[1] = 0.f;
}

__global__ void kNormCurve(float* d, const float* ema, int n, float curve) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = (fmaxf(d[i], 0.f) - ema[0]) / fmaxf(ema[1] - ema[0], 1e-6f);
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
                       int sx0, int sy0, int sw, int sh, float aspect, bool bt709,
                       cudaSurfaceObject_t canvas, int w, int h, cudaStream_t s, int hdr, float peakNits) {
    kYuvToCanvas<<<grid2(w, h), kBlk, 0, s>>>(y, pitchY, uv, pitchUV, p010, sx0, sy0, sw, sh, aspect, bt709, canvas, w, h,
                                              hdr, peakNits);
}
void launchAmbient(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* rgb, int w, int h,
                   cudaStream_t s) {
    kAmbient<<<grid2(w, h), kBlk, 0, s>>>(src, u0, v0, u1, v1, rgb, w, h);
}
void launchLuma(cudaTextureObject_t src, uint8_t* out, size_t pitch, int w, int h, cudaStream_t s) {
    kLuma<<<grid2(w, h), kBlk, 0, s>>>(src, out, pitch, w, h);
}
void launchEma(const unsigned int* mm, float* ema, bool reset, cudaStream_t s) { kEma<<<1, 1, 0, s>>>(mm, ema, reset); }
void launchNormalize(const float* raw, const float* ema, float* out, int n, cudaStream_t s) {
    kNormalize<<<(n + 255) / 256, 256, 0, s>>>(raw, ema, out, n);
}
void launchWarpFlow(const float* src, float* dst, int w, int h, const short2* flow, size_t flowPitch, int fw, int fh,
                    cudaStream_t s) {
    kWarpFlow<<<grid2(w, h), kBlk, 0, s>>>(src, dst, w, h, flow, flowPitch, fw, fh);
}
void launchMerge(const float* fresh, float* hist, int n, float alpha, float cut, bool reset, cudaStream_t s) {
    kMerge<<<(n + 255) / 256, 256, 0, s>>>(fresh, hist, n, alpha, cut, reset);
}
void launchCopyRegion(cudaTextureObject_t src, float u0, float v0, float u1, float v1, uint8_t* out, size_t pitch, int w,
                      int h, int xOff, cudaStream_t s) {
    kCopyRegion<<<grid2(w, h), kBlk, 0, s>>>(src, u0, v0, u1, v1, out, pitch, w, h, xOff);
}
void launchGameDisparity(cudaTextureObject_t depth, float* out, int w, int h, int reversed, bool flipY, float* stats,
                         cudaStream_t s) {
    kGameDisparity<<<grid2(w, h), kBlk, 0, s>>>(depth, out, w, h, reversed, flipY, stats);
    kGameStats<<<1, 1, 0, s>>>(stats);
}
void launchNormCurve(float* d, const float* ema, int n, float curve, cudaStream_t s) {
    kNormCurve<<<(n + 255) / 256, 256, 0, s>>>(d, ema, n, curve);
}
void launchGameColor(cudaTextureObject_t src, int fmt, cudaSurfaceObject_t dst, int w, int h, cudaStream_t s) {
    kGameColor<<<grid2(w, h), kBlk, 0, s>>>(src, fmt, dst, w, h);
}

// ---------------------------------------------------------------- ajustes de imagem (antes do NVENC)
// Mesma conta que o app do Pico fazia: nitidez adaptativa (estilo CAS), desfoque da borda da area util,
// contraste/brilho, saturacao e gama. src e dst sao BGRA com o mesmo pitch (src = copia do frame).
__device__ __forceinline__ float3 ldBGRA(const uint8_t* img, size_t pitch, int x, int y) {
    const uint8_t* p = img + (size_t)y * pitch + (size_t)x * 4;
    return make_float3(p[2] / 255.f, p[1] / 255.f, p[0] / 255.f);
}
__global__ void kPost(const uint8_t* src, uint8_t* dst, size_t pitch, int ow, int h, int eyeW, PostParams pp) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= ow || y >= h) return;
    const int x0 = x >= eyeW ? eyeW : 0, x1 = x0 + eyeW - 1;  // limites do olho
    float3 c = ldBGRA(src, pitch, x, y);
    if (pp.sharp > 0.f) {
        float3 nb = ldBGRA(src, pitch, x, min(y + 1, h - 1)), nh = ldBGRA(src, pitch, x, max(y - 1, 0));
        float3 nd = ldBGRA(src, pitch, max(x - 1, x0), y), nf = ldBGRA(src, pitch, min(x + 1, x1), y);
        float* cc = &c.x;
        const float* b = &nb.x; const float* hh = &nh.x; const float* d = &nd.x; const float* f = &nf.x;
        for (int i = 0; i < 3; ++i) {
            const float mn = fminf(fminf(fminf(d[i], cc[i]), fminf(f[i], b[i])), hh[i]);
            const float mx = fmaxf(fmaxf(fmaxf(d[i], cc[i]), fmaxf(f[i], b[i])), hh[i]);
            const float amp = sqrtf(fminf(fmaxf(fminf(mn, 1.f - mx) / fmaxf(mx, 1e-4f), 0.f), 1.f));
            const float w = amp * (-1.f / (8.f - 4.f * pp.sharp));
            cc[i] = fminf(fmaxf((cc[i] + (b[i] + d[i] + f[i] + hh[i]) * w) / (1.f + 4.f * w), 0.f), 1.f);
        }
    }
    if (pp.feather > 0.f) {
        // distancia ate a borda da area util, em alturas do olho
        const float ex = (x - x0 + 0.5f) / eyeW, ey = (y + 0.5f) / h;
        const float aspect = (float)eyeW / h;
        const float dx = fminf(ex - pp.rect[0], pp.rect[2] - ex) * aspect, dy = fminf(ey - pp.rect[1], pp.rect[3] - ey);
        const float t = fminf(fmaxf(fminf(dx, dy) / pp.feather, 0.f), 1.f);
        if (t < 1.f && dx > -0.001f && dy > -0.001f) {
            const float rad = (1.f - t) * pp.feather * 0.5f * h;  // raio em pixels
            float3 acc = c;
            float ws = 1.f;
            for (int k = 0; k < 8; ++k) {
                const float a = k * 0.785398f + 0.39f;
                for (int s = 0; s < 2; ++s) {
                    const float r = s ? rad * 0.45f : rad;
                    const int sx = min(max((int)lrintf(x + cosf(a) * r), x0), x1);
                    const int sy = min(max((int)lrintf(y + sinf(a) * r), 0), h - 1);
                    const float3 v = ldBGRA(src, pitch, sx, sy);
                    acc.x += v.x; acc.y += v.y; acc.z += v.z;
                    ws += 1.f;
                }
            }
            c = make_float3(acc.x / ws, acc.y / ws, acc.z / ws);
        }
    }
    c.x = (c.x - 0.5f) * pp.contrast + 0.5f + pp.bright;
    c.y = (c.y - 0.5f) * pp.contrast + 0.5f + pp.bright;
    c.z = (c.z - 0.5f) * pp.contrast + 0.5f + pp.bright;
    const float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    c.x = lum + (c.x - lum) * pp.sat;
    c.y = lum + (c.y - lum) * pp.sat;
    c.z = lum + (c.z - lum) * pp.sat;
    const float ig = 1.f / pp.gamma;
    uint8_t* o = dst + (size_t)y * pitch + (size_t)x * 4;
    o[2] = (uint8_t)__float2uint_rn(powf(fminf(fmaxf(c.x, 0.f), 1.f), ig) * 255.f);
    o[1] = (uint8_t)__float2uint_rn(powf(fminf(fmaxf(c.y, 0.f), 1.f), ig) * 255.f);
    o[0] = (uint8_t)__float2uint_rn(powf(fminf(fmaxf(c.z, 0.f), 1.f), ig) * 255.f);
    o[3] = 255;
}
void launchPost(const uint8_t* src, uint8_t* dst, size_t pitch, int ow, int h, int eyeW, const PostParams& pp,
                cudaStream_t s) {
    kPost<<<grid2(ow, h), kBlk, 0, s>>>(src, dst, pitch, ow, h, eyeW, pp);
}
