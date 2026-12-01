#include "capture.h"
#include <cstdio>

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

    D3D11_TEXTURE2D_DESC td{};
    td.Width = w_;
    td.Height = h_;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &copy_))) return false;

    printf("Capturando monitor %d: %dx%d\n", outputIndex, w_, h_);
    return createDuplication();
}

bool DesktopCapture::createDuplication() {
    dup_.Reset();
    HRESULT hr = output_->DuplicateOutput(dev_.Get(), &dup_);
    if (FAILED(hr)) {
        printf("DuplicateOutput falhou 0x%08lx\n", hr);
        return false;
    }
    DXGI_OUTDUPL_DESC d;
    dup_->GetDesc(&d);
    if (d.ModeDesc.Format != DXGI_FORMAT_B8G8R8A8_UNORM)
        printf("AVISO: formato do desktop = %d. Desative o HDR do Windows para este monitor.\n",
               (int)d.ModeDesc.Format);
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

    if (info.LastPresentTime.QuadPart != 0) {
        ComPtr<ID3D11Texture2D> tex;
        res.As(&tex);
        ctx_->CopyResource(copy_.Get(), tex.Get());
        newFrame = true;
    }
    dup_->ReleaseFrame();
    return true;
}
