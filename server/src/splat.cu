// Gaussian splats: leitura (.ply / .splat) e rasterizacao em CUDA. Veja splat.h.
#include "splat.h"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace {

constexpr int kTile = 16;

__constant__ float kC0 = 0.28209479177387814f;
__constant__ float kC1 = 0.4886025119029199f;
__constant__ float kC2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f, -1.0925484305920792f,
                                        0.5462742152960396f};
__constant__ float kC3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f, 0.3731763325901154f,
                                        -0.4570457994644658f, 1.445305721320277f, -0.5900435899266435f};

__device__ float3 evalSH(int deg, const float3* sh, float3 d) {
    float3 r = make_float3(kC0 * sh[0].x, kC0 * sh[0].y, kC0 * sh[0].z);
    auto add = [&](float k, const float3& c) { r.x += k * c.x; r.y += k * c.y; r.z += k * c.z; };
    if (deg > 0) {
        const float x = d.x, y = d.y, z = d.z;
        add(-kC1 * y, sh[1]);
        add(kC1 * z, sh[2]);
        add(-kC1 * x, sh[3]);
        if (deg > 1) {
            const float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
            add(kC2[0] * xy, sh[4]);
            add(kC2[1] * yz, sh[5]);
            add(kC2[2] * (2.f * zz - xx - yy), sh[6]);
            add(kC2[3] * xz, sh[7]);
            add(kC2[4] * (xx - yy), sh[8]);
            if (deg > 2) {
                add(kC3[0] * y * (3.f * xx - yy), sh[9]);
                add(kC3[1] * xy * z, sh[10]);
                add(kC3[2] * y * (4.f * zz - xx - yy), sh[11]);
                add(kC3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy), sh[12]);
                add(kC3[4] * x * (4.f * zz - xx - yy), sh[13]);
                add(kC3[5] * z * (xx - yy), sh[14]);
                add(kC3[6] * x * (xx - 3.f * yy), sh[15]);
            }
        }
    }
    return make_float3(fmaxf(r.x + 0.5f, 0.f), fmaxf(r.y + 0.5f, 0.f), fmaxf(r.z + 0.5f, 0.f));
}

// Projeta cada gaussiana: profundidade, centro na imagem, elipse 2D (conica), cor e blocos cobertos.
__global__ void kPreprocess(int n, int deg, int shK, const float3* __restrict__ means, const float* __restrict__ cov3d,
                            const float* __restrict__ opac, const float3* __restrict__ sh, SplatCam cam, int gx, int gy,
                            float* depth, float2* xy, float4* conicO, float3* rgb, int4* rect, uint32_t* touched) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    touched[i] = 0;
    const float o = opac[i];
    if (o < 1.f / 255.f) return;
    const float3 p = means[i];
    const float* R = cam.R;
    const float dx = p.x - cam.pos[0], dy = p.y - cam.pos[1], dz = p.z - cam.pos[2];
    const float tx = R[0] * dx + R[1] * dy + R[2] * dz;
    const float ty = R[3] * dx + R[4] * dy + R[5] * dz;
    const float tz = R[6] * dx + R[7] * dy + R[8] * dz;
    if (tz < 0.05f) return;
    // Jacobiano da projecao (com o centro limitado um pouco alem da tela, como no 3DGS)
    const float limL = 1.3f * cam.cx / cam.fx, limR = 1.3f * (cam.w - cam.cx) / cam.fx;
    const float limT = 1.3f * cam.cy / cam.fy, limB = 1.3f * (cam.h - cam.cy) / cam.fy;
    const float jx = fminf(limR, fmaxf(-limL, tx / tz)) * tz, jy = fminf(limB, fmaxf(-limT, ty / tz)) * tz;
    const float iz = 1.f / tz;
    const float J00 = cam.fx * iz, J02 = -cam.fx * jx * iz * iz, J11 = cam.fy * iz, J12 = -cam.fy * jy * iz * iz;
    // T = J * R (2x3)
    const float T0 = J00 * R[0] + J02 * R[6], T1 = J00 * R[1] + J02 * R[7], T2 = J00 * R[2] + J02 * R[8];
    const float T3 = J11 * R[3] + J12 * R[6], T4 = J11 * R[4] + J12 * R[7], T5 = J11 * R[5] + J12 * R[8];
    const float* c = cov3d + 6 * (size_t)i;
    const float s00 = c[0], s01 = c[1], s02 = c[2], s11 = c[3], s12 = c[4], s22 = c[5];
    // cov2 = T S T^t
    const float u0 = T0 * s00 + T1 * s01 + T2 * s02, u1 = T0 * s01 + T1 * s11 + T2 * s12, u2 = T0 * s02 + T1 * s12 + T2 * s22;
    const float v0 = T3 * s00 + T4 * s01 + T5 * s02, v1 = T3 * s01 + T4 * s11 + T5 * s12, v2 = T3 * s02 + T4 * s12 + T5 * s22;
    const float a = u0 * T0 + u1 * T1 + u2 * T2 + 0.3f;
    const float b = u0 * T3 + u1 * T4 + u2 * T5;
    const float cc = v0 * T3 + v1 * T4 + v2 * T5 + 0.3f;
    const float det = a * cc - b * b;
    if (det <= 0.f) return;
    const float idet = 1.f / det;
    const float mid = 0.5f * (a + cc);
    const float l1 = mid + sqrtf(fmaxf(0.1f, mid * mid - det));
    const float rad = ceilf(3.f * sqrtf(l1));
    if (rad > 2.f * fmaxf((float)cam.w, (float)cam.h)) return;  // colada na camera: cobriria tudo
    const float px = cam.fx * tx * iz + cam.cx - 0.5f, py = cam.fy * ty * iz + cam.cy - 0.5f;
    const int x0 = max(0, min(gx, (int)((px - rad) / kTile))), x1 = max(0, min(gx, (int)((px + rad + kTile - 1) / kTile)));
    const int y0 = max(0, min(gy, (int)((py - rad) / kTile))), y1 = max(0, min(gy, (int)((py + rad + kTile - 1) / kTile)));
    if ((x1 - x0) * (y1 - y0) == 0) return;
    const float3 dir = make_float3(dx, dy, dz);
    const float il = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
    rgb[i] = evalSH(deg, sh + (size_t)i * shK, make_float3(dir.x * il, dir.y * il, dir.z * il));
    depth[i] = tz;
    xy[i] = make_float2(px, py);
    conicO[i] = make_float4(cc * idet, -b * idet, a * idet, o);
    rect[i] = make_int4(x0, y0, x1, y1);
    touched[i] = (uint32_t)((x1 - x0) * (y1 - y0));
}

// Uma entrada (bloco, profundidade) -> gaussiana para cada bloco coberto.
__global__ void kDuplicate(int n, const uint32_t* __restrict__ offsets, const uint32_t* __restrict__ touched,
                           const float* __restrict__ depth, const int4* __restrict__ rect, int gx,
                           unsigned long long* keys, uint32_t* vals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || touched[i] == 0) return;
    uint32_t off = offsets[i] - touched[i];
    const int4 r = rect[i];
    const unsigned long long dk = (unsigned long long)__float_as_uint(depth[i]);
    for (int y = r.y; y < r.w; ++y)
        for (int x = r.x; x < r.z; ++x) {
            keys[off] = ((unsigned long long)(y * gx + x) << 32) | dk;
            vals[off] = (uint32_t)i;
            ++off;
        }
}

__global__ void kRanges(uint32_t total, const unsigned long long* __restrict__ keys, uint2* ranges) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t t = (uint32_t)(keys[i] >> 32);
    if (i == 0) ranges[t].x = 0;
    else {
        const uint32_t p = (uint32_t)(keys[i - 1] >> 32);
        if (p != t) { ranges[p].y = i; ranges[t].x = i; }
    }
    if (i == total - 1) ranges[t].y = total;
}

// Mistura de frente para tras em cada bloco de 16x16 pixels.
__global__ void __launch_bounds__(kTile * kTile) kRender(const uint2* __restrict__ ranges, const uint32_t* __restrict__ vals,
                                                          const float2* __restrict__ xy, const float4* __restrict__ conicO,
                                                          const float3* __restrict__ rgb, int w, int h, int gx, float3 bg,
                                                          uint8_t* out, size_t pitch, int xOff) {
    const int px = blockIdx.x * kTile + threadIdx.x, py = blockIdx.y * kTile + threadIdx.y;
    const bool inside = px < w && py < h;
    const uint2 r = ranges[blockIdx.y * gx + blockIdx.x];
    const int rank = threadIdx.y * kTile + threadIdx.x;
    __shared__ float2 sXY[kTile * kTile];
    __shared__ float4 sCO[kTile * kTile];
    __shared__ float3 sRGB[kTile * kTile];
    float T = 1.f, cr = 0.f, cg = 0.f, cb = 0.f;
    bool done = !inside;
    const float fx = (float)px, fy = (float)py;
    const int todo = (int)(r.y - r.x);
    for (int base = 0; base < todo; base += kTile * kTile) {
        if (__syncthreads_count(done) == kTile * kTile) break;
        const int k = base + rank;
        if (k < todo) {
            const uint32_t id = vals[r.x + k];
            sXY[rank] = xy[id];
            sCO[rank] = conicO[id];
            sRGB[rank] = rgb[id];
        }
        __syncthreads();
        const int cnt = min(kTile * kTile, todo - base);
        for (int j = 0; j < cnt && !done; ++j) {
            const float2 m = sXY[j];
            const float4 co = sCO[j];
            const float ddx = m.x - fx, ddy = m.y - fy;
            const float power = -0.5f * (co.x * ddx * ddx + co.z * ddy * ddy) - co.y * ddx * ddy;
            if (power > 0.f) continue;
            const float alpha = fminf(0.99f, co.w * __expf(power));
            if (alpha < 1.f / 255.f) continue;
            const float nT = T * (1.f - alpha);
            if (nT < 0.0001f) { done = true; continue; }
            const float3 c = sRGB[j];
            const float wgt = alpha * T;
            cr += c.x * wgt; cg += c.y * wgt; cb += c.z * wgt;
            T = nT;
        }
    }
    if (!inside) return;
    cr += T * bg.x; cg += T * bg.y; cb += T * bg.z;
    uint8_t* o = out + (size_t)py * pitch + (size_t)(xOff + px) * 4;
    o[0] = (uint8_t)(fminf(fmaxf(cb, 0.f), 1.f) * 255.f + 0.5f);
    o[1] = (uint8_t)(fminf(fmaxf(cg, 0.f), 1.f) * 255.f + 0.5f);
    o[2] = (uint8_t)(fminf(fmaxf(cr, 0.f), 1.f) * 255.f + 0.5f);
    o[3] = 255;
}

// ---- leitura ----

struct Prop { std::string name; int type; size_t off; };  // type: 0 f32, 1 f64, 2 u8, 3 i8, 4 u16, 5 i16, 6 u32, 7 i32

int typeOf(const std::string& t) {
    if (t == "float" || t == "float32") return 0;
    if (t == "double" || t == "float64") return 1;
    if (t == "uchar" || t == "uint8") return 2;
    if (t == "char" || t == "int8") return 3;
    if (t == "ushort" || t == "uint16") return 4;
    if (t == "short" || t == "int16") return 5;
    if (t == "uint" || t == "uint32") return 6;
    if (t == "int" || t == "int32") return 7;
    return -1;
}
size_t sizeOf(int t) { static const size_t s[8] = {4, 8, 1, 1, 2, 2, 4, 4}; return s[t]; }
double readAs(const uint8_t* p, int t) {
    switch (t) {
        case 0: { float v; memcpy(&v, p, 4); return v; }
        case 1: { double v; memcpy(&v, p, 8); return v; }
        case 2: return *p;
        case 3: return (int8_t)*p;
        case 4: { uint16_t v; memcpy(&v, p, 2); return v; }
        case 5: { int16_t v; memcpy(&v, p, 2); return v; }
        case 6: { uint32_t v; memcpy(&v, p, 4); return v; }
        default: { int32_t v; memcpy(&v, p, 4); return v; }
    }
}

struct HostScene {
    std::vector<float> pos, cov, opac, sh;  // sh: K*3 por gaussiana
    int deg = 0;
};

void covFrom(float sx, float sy, float sz, float qw, float qx, float qy, float qz, float* c) {
    const float ql = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (ql > 1e-8f) { qw /= ql; qx /= ql; qy /= ql; qz /= ql; } else { qw = 1; qx = qy = qz = 0; }
    const float R[9] = {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
                        2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
                        2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)};
    const float s[3] = {sx, sy, sz};
    float M[9];
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) M[r * 3 + k] = R[r * 3 + k] * s[k];
    auto dot = [&](int a, int b) { return M[a * 3] * M[b * 3] + M[a * 3 + 1] * M[b * 3 + 1] + M[a * 3 + 2] * M[b * 3 + 2]; };
    c[0] = dot(0, 0); c[1] = dot(0, 1); c[2] = dot(0, 2); c[3] = dot(1, 1); c[4] = dot(1, 2); c[5] = dot(2, 2);
}

struct Elem { std::string name; size_t count = 0, stride = 0; std::vector<Prop> props; std::vector<uint8_t> data; };

const Prop* findProp(const Elem& e, const std::string& nm) {
    for (auto& p : e.props) if (p.name == nm) return &p;
    return nullptr;
}

// .ply comprimido do SuperSplat / PlayCanvas: blocos de 256 gaussianas com minimo/maximo por bloco e cada gaussiana
// em 4 inteiros de 32 bits (posicao 11-10-11 bits, rotacao "menores tres" 2+10+10+10, escala 11-10-11, cor RGBA 8 bits).
// Harmonicos esfericos extras (opcionais) em 8 bits num elemento "sh".
bool decodeCompressedPly(const Elem& chunk, const Elem& vert, const Elem* shEl, HostScene& s, std::string& err) {
    const char* cn[] = {"min_x", "min_y", "min_z", "max_x", "max_y", "max_z",
                        "min_scale_x", "min_scale_y", "min_scale_z", "max_scale_x", "max_scale_y", "max_scale_z"};
    const Prop* C[12];
    for (int i = 0; i < 12; ++i) {
        C[i] = findProp(chunk, cn[i]);
        if (!C[i]) { err = std::string("PLY comprimido sem ") + cn[i]; return false; }
    }
    const char* cc[] = {"min_r", "min_g", "min_b", "max_r", "max_g", "max_b"};
    const Prop* CC[6];
    bool hasColorRange = true;
    for (int i = 0; i < 6; ++i) { CC[i] = findProp(chunk, cc[i]); if (!CC[i]) hasColorRange = false; }
    const char* vn[] = {"packed_position", "packed_rotation", "packed_scale", "packed_color"};
    const Prop* V[4];
    for (int i = 0; i < 4; ++i) {
        V[i] = findProp(vert, vn[i]);
        if (!V[i]) { err = std::string("PLY comprimido sem ") + vn[i]; return false; }
    }
    const size_t n = vert.count;
    if (chunk.count * 256 < n) { err = "PLY comprimido com blocos faltando"; return false; }
    int nRest = 0;
    if (shEl && shEl->count == n) while (findProp(*shEl, "f_rest_" + std::to_string(nRest))) ++nRest;
    const int restPer = nRest / 3;
    const int K = restPer >= 15 ? 16 : restPer >= 8 ? 9 : restPer >= 3 ? 4 : 1;
    s.deg = K == 16 ? 3 : K == 9 ? 2 : K == 4 ? 1 : 0;
    std::vector<const Prop*> rest(nRest);
    for (int i = 0; i < nRest; ++i) rest[i] = findProp(*shEl, "f_rest_" + std::to_string(i));
    s.pos.resize(n * 3); s.cov.resize(n * 6); s.opac.resize(n); s.sh.assign(n * K * 3, 0.f);
    auto u111011 = [](uint32_t v, float o[3]) {
        o[0] = (float)(v >> 21) / 2047.f;
        o[1] = (float)((v >> 11) & 0x3ff) / 1023.f;
        o[2] = (float)(v & 0x7ff) / 2047.f;
    };
    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    constexpr float kC0 = 0.28209479177387814f;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* cr = chunk.data.data() + (i / 256) * chunk.stride;
        auto cg = [&](const Prop* p) { return (float)readAs(cr + p->off, p->type); };
        const uint8_t* vr = vert.data.data() + i * vert.stride;
        auto vg = [&](const Prop* p) { return (uint32_t)readAs(vr + p->off, p->type); };
        float t[3];
        u111011(vg(V[0]), t);
        for (int a = 0; a < 3; ++a) s.pos[i * 3 + a] = lerp(cg(C[a]), cg(C[3 + a]), t[a]);
        float sc[3];
        u111011(vg(V[2]), t);
        for (int a = 0; a < 3; ++a) sc[a] = std::exp(lerp(cg(C[6 + a]), cg(C[9 + a]), t[a]));
        const uint32_t rv = vg(V[1]);
        const float norm = 1.f / (std::sqrt(2.f) * 0.5f);
        const float ra = ((float)((rv >> 20) & 0x3ff) / 1023.f - 0.5f) * norm;
        const float rb = ((float)((rv >> 10) & 0x3ff) / 1023.f - 0.5f) * norm;
        const float rc = ((float)(rv & 0x3ff) / 1023.f - 0.5f) * norm;
        const float rm = std::sqrt(std::max(0.f, 1.f - (ra * ra + rb * rb + rc * rc)));
        float q[4];  // rot_0..rot_3 (w, x, y, z)
        switch (rv >> 30) {
            case 0: q[0] = rm; q[1] = ra; q[2] = rb; q[3] = rc; break;
            case 1: q[0] = ra; q[1] = rm; q[2] = rb; q[3] = rc; break;
            case 2: q[0] = ra; q[1] = rb; q[2] = rm; q[3] = rc; break;
            default: q[0] = ra; q[1] = rb; q[2] = rc; q[3] = rm; break;
        }
        covFrom(sc[0], sc[1], sc[2], q[0], q[1], q[2], q[3], &s.cov[i * 6]);
        const uint32_t col = vg(V[3]);
        float rgb[3] = {(float)(col >> 24) / 255.f, (float)((col >> 16) & 0xff) / 255.f, (float)((col >> 8) & 0xff) / 255.f};
        if (hasColorRange) for (int a = 0; a < 3; ++a) rgb[a] = lerp(cg(CC[a]), cg(CC[3 + a]), rgb[a]);
        float* sh = &s.sh[i * K * 3];
        for (int a = 0; a < 3; ++a) sh[a] = (rgb[a] - 0.5f) / kC0;
        s.opac[i] = (float)(col & 0xff) / 255.f;
        if (K > 1) {
            const uint8_t* sr = shEl->data.data() + i * shEl->stride;
            for (int kk = 1; kk < K; ++kk)
                for (int ch = 0; ch < 3; ++ch) {
                    const Prop* p = rest[ch * restPer + (kk - 1)];
                    const double v = readAs(sr + p->off, p->type);
                    const float nv = v == 0 ? 0.f : v >= 255 ? 1.f : (float)((v + 0.5) / 256.0);
                    sh[kk * 3 + ch] = (nv - 0.5f) * 8.f;
                }
        }
    }
    return true;
}

bool loadPly(std::ifstream& f, HostScene& s, std::string& err) {
    std::string line;
    std::getline(f, line);
    if (line.rfind("ply", 0) != 0) { err = "nao e um arquivo PLY"; return false; }
    bool binLE = false;
    std::vector<Elem> elems;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string k;
        ss >> k;
        if (k == "format") { std::string fm; ss >> fm; binLE = fm == "binary_little_endian"; }
        else if (k == "element") {
            Elem e;
            ss >> e.name >> e.count;
            elems.push_back(e);
        } else if (k == "property") {
            if (elems.empty()) { err = "PLY invalido"; return false; }
            std::string t, name; ss >> t;
            if (t == "list") { err = "PLY com listas nao suportado (nao parece gaussian splats)"; return false; }
            ss >> name;
            const int ty = typeOf(t);
            if (ty < 0) { err = "tipo de propriedade desconhecido: " + t; return false; }
            Elem& e = elems.back();
            e.props.push_back({name, ty, e.stride});
            e.stride += sizeOf(ty);
        } else if (k == "end_header") break;
    }
    if (!binLE) { err = "so PLY binario (little endian) e suportado"; return false; }
    const Elem* vert = nullptr;
    const Elem* chunk = nullptr;
    const Elem* shEl = nullptr;
    for (auto& e : elems) {
        const size_t bytes = e.count * e.stride;
        e.data.resize(bytes);
        f.read((char*)e.data.data(), (std::streamsize)bytes);
        if ((size_t)f.gcount() != bytes) { err = "arquivo PLY truncado"; return false; }
        if (e.name == "vertex") vert = &e;
        else if (e.name == "chunk") chunk = &e;
        else if (e.name == "sh") shEl = &e;
    }
    if (!vert || vert->count == 0) { err = "PLY sem gaussianas"; return false; }
    if (findProp(*vert, "packed_position")) {
        if (!chunk) { err = "PLY comprimido sem o elemento chunk"; return false; }
        return decodeCompressedPly(*chunk, *vert, shEl, s, err);
    }
    const char* need[] = {"x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity",
                          "f_dc_0", "f_dc_1", "f_dc_2"};
    const Prop* P[14];
    for (int i = 0; i < 14; ++i) {
        P[i] = findProp(*vert, need[i]);
        if (!P[i]) { err = std::string("PLY sem a propriedade ") + need[i] + " (nao parece um arquivo de gaussian splats)"; return false; }
    }
    int nRest = 0;
    while (findProp(*vert, "f_rest_" + std::to_string(nRest))) ++nRest;
    const int restPer = nRest / 3;
    const int K = restPer >= 15 ? 16 : restPer >= 8 ? 9 : restPer >= 3 ? 4 : 1;
    s.deg = K == 16 ? 3 : K == 9 ? 2 : K == 4 ? 1 : 0;
    std::vector<const Prop*> rest(nRest);
    for (int i = 0; i < nRest; ++i) rest[i] = findProp(*vert, "f_rest_" + std::to_string(i));
    const size_t n = vert->count;
    s.pos.resize(n * 3); s.cov.resize(n * 6); s.opac.resize(n); s.sh.assign(n * K * 3, 0.f);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* r = vert->data.data() + i * vert->stride;
        auto g = [&](const Prop* p) { return (float)readAs(r + p->off, p->type); };
        s.pos[i * 3] = g(P[0]); s.pos[i * 3 + 1] = g(P[1]); s.pos[i * 3 + 2] = g(P[2]);
        covFrom(std::exp(g(P[3])), std::exp(g(P[4])), std::exp(g(P[5])), g(P[6]), g(P[7]), g(P[8]), g(P[9]), &s.cov[i * 6]);
        s.opac[i] = 1.f / (1.f + std::exp(-g(P[10])));
        float* sh = &s.sh[i * K * 3];
        sh[0] = g(P[11]); sh[1] = g(P[12]); sh[2] = g(P[13]);
        for (int kk = 1; kk < K; ++kk)
            for (int ch = 0; ch < 3; ++ch) sh[kk * 3 + ch] = g(rest[ch * restPer + (kk - 1)]);
    }
    return true;
}

// .spz (Niantic / Scaniverse): gzip com cabecalho de 16 bytes e os atributos quantizados, um bloco por atributo.
bool loadSpz(std::ifstream& f, size_t bytes, HostScene& s, std::string& err) {
    std::vector<uint8_t> gz(bytes), raw;
    f.read((char*)gz.data(), (std::streamsize)bytes);
    if ((size_t)f.gcount() != bytes) { err = "arquivo .spz truncado"; return false; }
    if (bytes >= 4 && gz[0] == 'N' && gz[1] == 'G' && gz[2] == 'S' && gz[3] == 'P') {
        err = ".spz versao 4 (zstd) ainda nao suportado: exporte como .spz v3, .ply ou .splat";
        return false;
    }
    if (!splatGunzip(gz, raw, err)) return false;
    gz.clear();
    gz.shrink_to_fit();
    if (raw.size() < 16) { err = "arquivo .spz invalido"; return false; }
    uint32_t magic, version, n;
    memcpy(&magic, raw.data(), 4);
    memcpy(&version, raw.data() + 4, 4);
    memcpy(&n, raw.data() + 8, 4);
    const int shDeg = raw[12], frac = raw[13];
    if (magic != 0x5053474e) { err = "arquivo .spz invalido (assinatura)"; return false; }
    if (version < 2 || version > 3) { err = "versao de .spz nao suportada: " + std::to_string(version); return false; }
    if (shDeg > 3) { err = "grau de harmonicos esfericos invalido no .spz"; return false; }
    const int shDim = shDeg == 1 ? 3 : shDeg == 2 ? 8 : shDeg == 3 ? 15 : 0;
    const size_t rotBytes = version >= 3 ? 4 : 3;
    const size_t need = 16 + (size_t)n * (9 + 1 + 3 + 3 + rotBytes + (size_t)shDim * 3);
    if (n == 0 || raw.size() < need) { err = "arquivo .spz truncado"; return false; }
    const uint8_t* pos = raw.data() + 16;
    const uint8_t* alp = pos + (size_t)n * 9;
    const uint8_t* col = alp + n;
    const uint8_t* scl = col + (size_t)n * 3;
    const uint8_t* rot = scl + (size_t)n * 3;
    const uint8_t* shp = rot + (size_t)n * rotBytes;
    const int K = (shDeg + 1) * (shDeg + 1);
    s.deg = shDeg;
    s.pos.resize((size_t)n * 3); s.cov.resize((size_t)n * 6); s.opac.resize(n); s.sh.assign((size_t)n * K * 3, 0.f);
    const float fscale = 1.f / (float)(1 << frac);
    for (size_t i = 0; i < n; ++i) {
        for (int a = 0; a < 3; ++a) {
            const uint8_t* p = pos + (i * 3 + a) * 3;
            int32_t v = p[0] | (p[1] << 8) | (p[2] << 16);
            if (v & 0x800000) v |= (int32_t)0xff000000;
            s.pos[i * 3 + a] = (float)v * fscale;
        }
        s.opac[i] = alp[i] / 255.f;
        float* sh = &s.sh[i * K * 3];
        for (int a = 0; a < 3; ++a) sh[a] = (col[i * 3 + a] / 255.f - 0.5f) / 0.15f;
        float sc[3];
        for (int a = 0; a < 3; ++a) sc[a] = std::exp(scl[i * 3 + a] / 16.f - 10.f);
        float q[4];  // x, y, z, w
        if (version >= 3) {
            const uint8_t* r = rot + i * 4;
            uint32_t comp = r[0] | (r[1] << 8) | (r[2] << 16) | ((uint32_t)r[3] << 24);
            const uint32_t mask = (1u << 9) - 1u;
            const int largest = (int)(comp >> 30);
            float sum = 0.f;
            for (int k = 3; k >= 0; --k) {
                if (k == largest) continue;
                const uint32_t mag = comp & mask, neg = (comp >> 9) & 1u;
                comp >>= 10;
                q[k] = 0.70710678f * (float)mag / (float)mask;
                if (neg) q[k] = -q[k];
                sum += q[k] * q[k];
            }
            q[largest] = std::sqrt(std::max(0.f, 1.f - sum));
        } else {
            const uint8_t* r = rot + i * 3;
            for (int a = 0; a < 3; ++a) q[a] = r[a] / 127.5f - 1.f;
            q[3] = std::sqrt(std::max(0.f, 1.f - (q[0] * q[0] + q[1] * q[1] + q[2] * q[2])));
        }
        covFrom(sc[0], sc[1], sc[2], q[3], q[0], q[1], q[2], &s.cov[i * 6]);
        // harmonicos: por gaussiana, coeficiente a coeficiente, RGB juntos
        const uint8_t* hs = shp + i * (size_t)shDim * 3;
        for (int kk = 1; kk < K; ++kk)
            for (int ch = 0; ch < 3; ++ch) sh[kk * 3 + ch] = (hs[(kk - 1) * 3 + ch] - 128.f) / 128.f;
    }
    return true;
}

bool loadSplat(std::ifstream& f, size_t bytes, HostScene& s, std::string& err) {
    const size_t n = bytes / 32;
    if (n == 0) { err = "arquivo .splat vazio"; return false; }
    s.deg = 0;
    s.pos.resize(n * 3); s.cov.resize(n * 6); s.opac.resize(n); s.sh.resize(n * 3);
    std::vector<uint8_t> buf(n * 32);
    f.read((char*)buf.data(), (std::streamsize)buf.size());
    if ((size_t)f.gcount() != buf.size()) { err = "arquivo .splat truncado"; return false; }
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* r = buf.data() + i * 32;
        float v[6];
        memcpy(v, r, 24);
        s.pos[i * 3] = v[0]; s.pos[i * 3 + 1] = v[1]; s.pos[i * 3 + 2] = v[2];
        const uint8_t* col = r + 24;
        const uint8_t* q = r + 28;
        covFrom(v[3], v[4], v[5], (q[0] - 128) / 128.f, (q[1] - 128) / 128.f, (q[2] - 128) / 128.f, (q[3] - 128) / 128.f, &s.cov[i * 6]);
        for (int c = 0; c < 3; ++c) s.sh[i * 3 + c] = (col[c] / 255.f - 0.5f) / 0.28209479f;
        s.opac[i] = col[3] / 255.f;
    }
    return true;
}

}  // namespace

SplatRenderer::~SplatRenderer() {
    void* ptrs[] = {means_, cov3d_, opac_, sh_, depth_, xy_, conicO_, rgb_, rect_, touched_, offsets_, keysA_, keysB_, valsA_, valsB_,
                    temp_, ranges_};
    for (void* p : ptrs) if (p) cudaFree(p);
    if (hostTotal_) cudaFreeHost(hostTotal_);
}

void SplatRenderer::ensure(void** p, size_t& cap, size_t bytes) {
    if (bytes <= cap && *p) return;
    if (*p) cudaFree(*p);
    cap = std::max<size_t>(bytes + bytes / 2, 1 << 16);
    if (cudaMalloc(p, cap) != cudaSuccess) { *p = nullptr; cap = 0; }
}

bool SplatRenderer::load(const std::string& path, std::string& err) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) { err = "nao foi possivel abrir o arquivo"; return false; }
    f.seekg(0, std::ios::end);
    const size_t bytes = (size_t)f.tellg();
    f.seekg(0);
    std::string ext = path.size() > 6 ? path.substr(path.size() - 6) : path;
    for (auto& ch : ext) ch = (char)tolower((unsigned char)ch);
    HostScene s;
    const bool isSpz = ext.size() >= 4 && ext.substr(ext.size() - 4) == ".spz";
    const bool ok = ext == ".splat" ? loadSplat(f, bytes, s, err) : isSpz ? loadSpz(f, bytes, s, err) : loadPly(f, s, err);
    if (!ok) return false;
    n_ = (int)s.opac.size();
    deg_ = s.deg;
    shK_ = (deg_ + 1) * (deg_ + 1);
    // centro = mediana de cada eixo; raio = 80% das gaussianas dentro dele (ignora pontos soltos longe)
    {
        const size_t step = std::max<size_t>(1, (size_t)n_ / 200000);
        std::vector<float> ax;
        for (int a = 0; a < 3; ++a) {
            ax.clear();
            for (size_t i = 0; i < (size_t)n_; i += step) ax.push_back(s.pos[i * 3 + a]);
            std::nth_element(ax.begin(), ax.begin() + ax.size() / 2, ax.end());
            center_[a] = ax[ax.size() / 2];
        }
        ax.clear();
        for (size_t i = 0; i < (size_t)n_; i += step) {
            const float dx = s.pos[i * 3] - center_[0], dy = s.pos[i * 3 + 1] - center_[1], dz = s.pos[i * 3 + 2] - center_[2];
            ax.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        const size_t k = ax.size() * 8 / 10;
        std::nth_element(ax.begin(), ax.begin() + k, ax.end());
        radius_ = std::max(1e-3f, ax[k]);
    }
    auto up = [&](void** d, const std::vector<float>& h) {
        if (cudaMalloc(d, h.size() * sizeof(float)) != cudaSuccess) return false;
        return cudaMemcpy(*d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!up((void**)&means_, s.pos) || !up((void**)&cov3d_, s.cov) || !up((void**)&opac_, s.opac) || !up((void**)&sh_, s.sh)) {
        err = "memoria da GPU insuficiente para a cena";
        return false;
    }
    const size_t N = (size_t)n_;
    bool okAlloc = cudaMalloc(&depth_, N * 4) == cudaSuccess && cudaMalloc(&xy_, N * 8) == cudaSuccess &&
                   cudaMalloc(&conicO_, N * 16) == cudaSuccess && cudaMalloc(&rgb_, N * 12) == cudaSuccess &&
                   cudaMalloc(&rect_, N * 16) == cudaSuccess && cudaMalloc(&touched_, N * 4) == cudaSuccess &&
                   cudaMalloc(&offsets_, N * 4) == cudaSuccess && cudaMallocHost(&hostTotal_, 4) == cudaSuccess;
    if (!okAlloc) { err = "memoria da GPU insuficiente para a cena"; return false; }
    return true;
}

void SplatRenderer::render(const SplatCam& cam, uint8_t* out, size_t pitch, int xOff, cudaStream_t st) {
    if (n_ <= 0) return;
    const int gx = (cam.w + kTile - 1) / kTile, gy = (cam.h + kTile - 1) / kTile;
    const int nTiles = gx * gy;
    kPreprocess<<<(n_ + 255) / 256, 256, 0, st>>>(n_, deg_, shK_, means_, cov3d_, opac_, sh_, cam, gx, gy, depth_, xy_, conicO_,
                                                  rgb_, rect_, touched_);
    size_t scanBytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scanBytes, touched_, offsets_, n_, st);
    ensure(&temp_, tempCap_, scanBytes);
    cub::DeviceScan::InclusiveSum(temp_, scanBytes, touched_, offsets_, n_, st);
    cudaMemcpyAsync(hostTotal_, offsets_ + (n_ - 1), 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    const uint32_t total = *hostTotal_;

    ensure((void**)&ranges_, rangesCap_, (size_t)nTiles * sizeof(uint2));
    cudaMemsetAsync(ranges_, 0, (size_t)nTiles * sizeof(uint2), st);
    const uint32_t* sortedVals = nullptr;
    if (total > 0) {
        ensure(&keysA_, keysCap_, (size_t)total * 8);
        ensure(&keysB_, keysBCap_, (size_t)total * 8);
        ensure(&valsA_, valsCap_, (size_t)total * 4);
        ensure(&valsB_, valsBCap_, (size_t)total * 4);
        if (!keysA_ || !keysB_ || !valsA_ || !valsB_) return;
        kDuplicate<<<(n_ + 255) / 256, 256, 0, st>>>(n_, offsets_, touched_, depth_, rect_, gx, (unsigned long long*)keysA_,
                                                     (uint32_t*)valsA_);
        int bits = 1;
        while ((1 << bits) <= nTiles) ++bits;
        size_t sortBytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, (unsigned long long*)keysA_, (unsigned long long*)keysB_,
                                        (uint32_t*)valsA_, (uint32_t*)valsB_, (int)total, 0, 32 + bits, st);
        ensure(&temp_, tempCap_, sortBytes);
        cub::DeviceRadixSort::SortPairs(temp_, sortBytes, (unsigned long long*)keysA_, (unsigned long long*)keysB_,
                                        (uint32_t*)valsA_, (uint32_t*)valsB_, (int)total, 0, 32 + bits, st);
        kRanges<<<(total + 255) / 256, 256, 0, st>>>(total, (const unsigned long long*)keysB_, ranges_);
        sortedVals = (const uint32_t*)valsB_;
    } else {
        ensure(&valsB_, valsBCap_, 4);
        sortedVals = (const uint32_t*)valsB_;
    }
    kRender<<<dim3(gx, gy), dim3(kTile, kTile), 0, st>>>(ranges_, sortedVals, xy_, conicO_, rgb_, cam.w, cam.h, gx,
                                                         make_float3(cam.bg[0], cam.bg[1], cam.bg[2]), out, pitch, xOff);
}
