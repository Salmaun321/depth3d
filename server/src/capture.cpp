#include "capture.h"
#include <cstdio>
#include <cwchar>

bool DesktopCapture::init(int outputIndex) {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;

    int global = 0;
    for (UINT a = 0; !adapter_; ++a) {
        ComPtr<IDXGIAdapter1> ad;
        if (factory->EnumAdapters1(a, &ad) == DXGI_ERROR_NOT_FOUND) break;
        for (UINT o = 0;; ++o) {
            ComPtr<IDXGIOutput> out;
            if (ad->EnumOutputs(o, &out) == DXGI_ERROR_NOT_FOUND) break;
            if (global++ == outputIndex) {
                adapter_ = ad;
                out.As(&output_);
                break;
            }
        }
    }
    if (!adapter_ || !output_) {
        printf("Monitor %d nao encontrado.\n", outputIndex);
        return false;
    }

    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
    HRESULT hr = D3D11CreateDevice(adapter_.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                                   D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl, 1,
                                   D3D11_SDK_VERSION, &dev_, nullptr, &ctx_);
    if (FAILED(hr)) { printf("D3D11CreateDevice falhou 0x%08lx\n", hr); return false; }

    DXGI_OUTPUT_DESC od;
    output_->GetDesc(&od);
    w_ = od.DesktopCoordinates.right - od.DesktopCoordinates.left;
    h_ = od.DesktopCoordinates.bottom - od.DesktopCoordinates.top;

    ComPtr<IDXGIOutput6> out6;
    if (SUCCEEDED(output_.As(&out6))) {
        DXGI_OUTPUT_DESC1 d1;
        if (SUCCEEDED(out6->GetDesc1(&d1))) hdr_ = d1.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    }
    if (hdr_) querySdrWhite();
    if (!createTextures()) return false;

    printf("Capturando monitor %d: %dx%d%s\n", outputIndex, w_, h_, hdr_ ? " (HDR -> SDR automatico)" : "");
    if (hdr_) printf("HDR: branco do SDR do Windows = %.0f nits\n", sdrWhite_);
    return createDuplication();
}

bool DesktopCapture::createTextures() {
    copy_.Reset();
    clean_.Reset();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w_;
    td.Height = h_;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = hdr_ ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &copy_))) return false;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &clean_))) return false;
    return true;
}

// Brilho do conteudo SDR escolhido no Windows (Configuracoes > Video > HDR): vira o "branco" do tone mapping.
void DesktopCapture::querySdrWhite() {
    DXGI_OUTPUT_DESC od;
    output_->GetDesc(&od);
    UINT32 np = 0, nm = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &np, &nm) != ERROR_SUCCESS) return;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(np);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(nm);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &np, paths.data(), &nm, modes.data(), nullptr) != ERROR_SUCCESS) return;
    for (UINT32 i = 0; i < np; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME sn{};
        sn.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        sn.header.size = sizeof(sn);
        sn.header.adapterId = paths[i].sourceInfo.adapterId;
        sn.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&sn.header) != ERROR_SUCCESS) continue;
        if (wcscmp(sn.viewGdiDeviceName, od.DeviceName) != 0) continue;
        DISPLAYCONFIG_SDR_WHITE_LEVEL wl{};
        wl.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        wl.header.size = sizeof(wl);
        wl.header.adapterId = paths[i].targetInfo.adapterId;
        wl.header.id = paths[i].targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&wl.header) == ERROR_SUCCESS && wl.SDRWhiteLevel > 0)
            sdrWhite_ = wl.SDRWhiteLevel / 1000.f * 80.f;
        return;
    }
}

bool DesktopCapture::createDuplication() {
    dup_.Reset();
    // HDR ligado: pede FP16 (scRGB) e faz o tone mapping na GPU (fica melhor que a conversao do Windows).
    HRESULT hr = E_FAIL;
    ComPtr<IDXGIOutput5> out5;
    if (SUCCEEDED(output_.As(&out5))) {
        const DXGI_FORMAT fmts[] = {hdr_ ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM};
        hr = out5->DuplicateOutput1(dev_.Get(), 0, 1, fmts, &dup_);
    }
    if (FAILED(hr)) hr = output_->DuplicateOutput(dev_.Get(), &dup_);
    if (FAILED(hr)) {
        printf("DuplicateOutput falhou 0x%08lx\n", hr);
        return false;
    }
    formatChecked_ = false;
    return true;
}

bool DesktopCapture::acquire(int timeoutMs, bool& newFrame) {
    newFrame = false;
    if (!dup_ && !createDuplication()) { Sleep(100); return true; }

    DXGI_OUTDUPL_FRAME_INFO info;
    ComPtr<IDXGIResource> res;
    HRESULT hr = dup_->AcquireNextFrame(timeoutMs, &info, &res);
    if (hr == DXGI_ERROR_WAIT_TIMEOUT) return true;
    if (hr == DXGI_ERROR_ACCESS_LOST) { dup_.Reset(); return true; }  // troca de modo, UAC, etc.
    if (FAILED(hr)) { printf("AcquireNextFrame 0x%08lx\n", hr); return false; }

    updateCursor(info);
    if (info.LastPresentTime.QuadPart != 0) {
        ComPtr<ID3D11Texture2D> tex;
        res.As(&tex);
        if (!formatChecked_) {  // confere o formato real do frame entregue
            D3D11_TEXTURE2D_DESC fd;
            tex->GetDesc(&fd);
            const DXGI_FORMAT want = hdr_ ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM;
            if (fd.Format == want) printf("Captura em %s OK.\n", hdr_ ? "FP16 (HDR)" : "BGRA 8 bits");
            else printf("AVISO: frame capturado em formato %d; a imagem pode sair preta.\n", (int)fd.Format);
            if ((int)fd.Width != w_ || (int)fd.Height != h_)
                printf("AVISO: frame %ux%u diferente da textura %dx%d (escala do Windows?); a imagem pode sair preta.\n",
                       fd.Width, fd.Height, w_, h_);
            formatChecked_ = true;
        }
        ctx_->CopyResource(clean_.Get(), tex.Get());
        newFrame = true;
    }
    dup_->ReleaseFrame();
    ctx_->CopyResource(copy_.Get(), clean_.Get());  // o cursor e desenhado por cima desta copia
    return true;
}

void DesktopCapture::updateCursor(const DXGI_OUTDUPL_FRAME_INFO& info) {
    if (info.LastMouseUpdateTime.QuadPart != 0) {
        curVisible_ = info.PointerPosition.Visible != FALSE;
        curX_ = info.PointerPosition.Position.x;
        curY_ = info.PointerPosition.Position.y;
    }
    if (info.PointerShapeBufferSize == 0) return;

    shapeBuf_.resize(info.PointerShapeBufferSize);
    UINT req = 0;
    DXGI_OUTDUPL_POINTER_SHAPE_INFO si{};
    if (FAILED(dup_->GetFramePointerShape((UINT)shapeBuf_.size(), shapeBuf_.data(), &req, &si))) return;

    const bool mono = si.Type == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MONOCHROME;
    const int w = (int)si.Width, h = mono ? (int)si.Height / 2 : (int)si.Height;
    if (w <= 0 || h <= 0 || w > 256 || h > 256) return;
    cur_.assign((size_t)w * h, 0);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint32_t out = 0;
            if (mono) {
                const uint8_t bit = 0x80 >> (x % 8);
                const bool andM = (shapeBuf_[y * si.Pitch + x / 8] & bit) != 0;
                const bool xorM = (shapeBuf_[(y + h) * si.Pitch + x / 8] & bit) != 0;
                if (!andM) out = xorM ? 0xFFFFFFFFu : 0xFF000000u;  // branco / preto
                else if (xorM) out = 0x01000000u;                    // inverter
            } else {
                const uint32_t p = *(const uint32_t*)&shapeBuf_[y * si.Pitch + x * 4];
                if (si.Type == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_COLOR) {
                    const uint32_t a = p >> 24;
                    out = a < 2 ? (a ? (p & 0xFFFFFFu) | 0x02000000u : 0) : p;
                } else {  // MASKED_COLOR: alpha 0 = cor opaca, 0xFF = XOR
                    if ((p >> 24) == 0) out = (p & 0xFFFFFFu) | 0xFF000000u;
                    else if (p & 0xFFFFFFu) out = 0x01000000u;
                }
            }
            cur_[(size_t)y * w + x] = out;
        }
    }
    curW_ = w;
    curH_ = h;
    curDirty_ = true;
}
