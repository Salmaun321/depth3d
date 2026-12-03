#include "subtitles.h"
#include "kernels.h"
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <string>

SubtitleOverlay::~SubtitleOverlay() { cudaFree(dev_); }

static std::wstring widen(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    // remove tags HTML simples do SRT (<i>, </b>, <font ...>)
    std::wstring o;
    bool tag = false;
    for (wchar_t c : w) {
        if (c == L'<') { tag = true; continue; }
        if (c == L'>' && tag) { tag = false; continue; }
        if (!tag && c != L'\r') o += c;
    }
    return o;
}

bool SubtitleOverlay::renderText(const std::string& utf8, int fontPx, int maxW) {
    std::wstring text = widen(utf8);
    if (text.empty()) return false;
    HDC dc = CreateCompatibleDC(nullptr);
    HFONT font = CreateFontW(-fontPx, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS,
                             CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    HGDIOBJ oldFont = SelectObject(dc, font);
    RECT rc{0, 0, maxW, 0};
    const UINT fl = DT_CENTER | DT_WORDBREAK | DT_NOPREFIX;
    DrawTextW(dc, text.c_str(), (int)text.size(), &rc, fl | DT_CALCRECT);
    const int pad = std::max(3, fontPx / 10);
    const int w = std::min(maxW, (int)(rc.right - rc.left)) + 2 * pad;
    const int h = (int)(rc.bottom - rc.top) + 2 * pad;
    if (w <= 2 * pad || h <= 2 * pad) {
        SelectObject(dc, oldFont); DeleteObject(font); DeleteDC(dc);
        return false;
    }
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(bi.bmiHeader);
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h;  // de cima para baixo
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ oldBmp = SelectObject(dc, bmp);
    memset(bits, 0, (size_t)w * h * 4);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(255, 255, 255));
    RECT dr{pad, pad, w - pad, h - pad};
    DrawTextW(dc, text.c_str(), (int)text.size(), &dr, fl);
    GdiFlush();

    // cobertura do texto e contorno (dilatacao separavel) para ler em qualquer fundo
    const uint32_t* px = (const uint32_t*)bits;
    std::vector<uint8_t> cov((size_t)w * h), tmp((size_t)w * h), out((size_t)w * h);
    for (size_t i = 0; i < cov.size(); ++i) {
        uint32_t c = px[i];
        cov[i] = (uint8_t)std::max({c & 255, (c >> 8) & 255, (c >> 16) & 255});
    }
    const int r = std::max(2, fontPx / 14);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t m = 0;
            for (int k = std::max(0, x - r); k <= std::min(w - 1, x + r); ++k) m = std::max(m, cov[(size_t)y * w + k]);
            tmp[(size_t)y * w + x] = m;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t m = 0;
            for (int k = std::max(0, y - r); k <= std::min(h - 1, y + r); ++k) m = std::max(m, tmp[(size_t)k * w + x]);
            out[(size_t)y * w + x] = m;
        }
    img_.assign((size_t)w * h, 0);
    for (size_t i = 0; i < img_.size(); ++i) {
        uint32_t c = cov[i];
        uint32_t a = std::max<uint32_t>(c, out[i] * 220 / 255);
        img_[i] = c | (c << 8) | (c << 16) | (a << 24);  // branco pre-multiplicado sobre contorno preto
    }
    w_ = w;
    h_ = h;
    SelectObject(dc, oldBmp);
    DeleteObject(bmp);
    SelectObject(dc, oldFont);
    DeleteObject(font);
    DeleteDC(dc);
    return true;
}

bool SubtitleOverlay::update(const VideoSource::SubEvent* ev, float4 vrect, int eyeW, int eyeH, float sizePct,
                             cudaStream_t s) {
    if (!ev) { visible_ = false; serial_ = 0; return false; }
    if (ev->serial == serial_ && sizePct == sizeShown_) return visible_;
    serial_ = ev->serial;
    sizeShown_ = sizePct;
    visible_ = false;
    const float vx = vrect.x * eyeW, vy = vrect.y * eyeH;
    const float vw = (vrect.z - vrect.x) * eyeW, vh = (vrect.w - vrect.y) * eyeH;
    if (vw < 16 || vh < 16) return false;

    if (!ev->bgra.empty()) {
        // bitmap: reamostra para o tamanho que ele ocupa no canvas
        int tw = std::max(1, (int)lroundf(ev->bsx * vw)), th = std::max(1, (int)lroundf(ev->bsy * vh));
        tw = std::min(tw, eyeW);
        th = std::min(th, eyeH);
        img_.assign((size_t)tw * th, 0);
        for (int y = 0; y < th; ++y) {
            float fy = (y + 0.5f) * ev->bh / th - 0.5f;
            int y0 = std::clamp((int)floorf(fy), 0, ev->bh - 1), y1 = std::min(y0 + 1, ev->bh - 1);
            float ay = std::clamp(fy - y0, 0.f, 1.f);
            for (int x = 0; x < tw; ++x) {
                float fx = (x + 0.5f) * ev->bw / tw - 0.5f;
                int x0 = std::clamp((int)floorf(fx), 0, ev->bw - 1), x1 = std::min(x0 + 1, ev->bw - 1);
                float ax = std::clamp(fx - x0, 0.f, 1.f);
                uint32_t q[4] = {ev->bgra[(size_t)y0 * ev->bw + x0], ev->bgra[(size_t)y0 * ev->bw + x1],
                                 ev->bgra[(size_t)y1 * ev->bw + x0], ev->bgra[(size_t)y1 * ev->bw + x1]};
                float wq[4] = {(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay};
                uint32_t o = 0;
                for (int c = 0; c < 4; ++c) {
                    float v = 0;
                    for (int k = 0; k < 4; ++k) v += ((q[k] >> (8 * c)) & 255) * wq[k];
                    o |= (uint32_t)std::min(255.f, v + 0.5f) << (8 * c);
                }
                img_[(size_t)y * tw + x] = o;
            }
        }
        w_ = tw;
        h_ = th;
        x_ = (int)(vx + ev->bx * vw);
        y_ = (int)(vy + ev->by * vh);
    } else {
        const int fontPx = std::max(14, (int)(vh * 0.052f * sizePct));
        if (!renderText(ev->text, fontPx, (int)(vw * 0.9f))) return false;
        x_ = (int)(vx + (vw - w_) * 0.5f);
        y_ = (int)(vy + vh - vh * 0.05f - h_);
    }
    const size_t need = img_.size() * sizeof(uchar4);
    if (need > devCap_) {
        cudaFree(dev_);
        dev_ = nullptr;
        if (cudaMalloc(&dev_, need) != cudaSuccess) { devCap_ = 0; return false; }
        devCap_ = need;
    }
    // copia sincrona do host comum (rara: so quando a legenda muda)
    cudaMemcpyAsync(dev_, img_.data(), need, cudaMemcpyHostToDevice, s);
    cudaStreamSynchronize(s);
    visible_ = true;
    return true;
}

void SubtitleOverlay::draw(uint8_t* dst, size_t pitch, int eyeW, int h, bool stereo, int shift, cudaStream_t s) const {
    if (!visible_ || !dev_) return;
    launchOverlay(dst, pitch, dev_, w_, h_, x_, y_, eyeW, h, stereo, shift, s);
}
