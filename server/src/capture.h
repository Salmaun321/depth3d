#pragma once
#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

// Captura do monitor via DXGI Desktop Duplication (zero copia, tudo na GPU).
class DesktopCapture {
public:
    bool init(int outputIndex);
    // false = erro fatal. newFrame = true se o desktop mudou desde a ultima chamada.
    bool acquire(int timeoutMs, bool& newFrame);

    ID3D11Device*    device()  const { return dev_.Get(); }
    IDXGIAdapter1*   adapter() const { return adapter_.Get(); }
    ID3D11Texture2D* texture() const { return copy_.Get(); }   // textura estavel, registrada no CUDA
    int width()  const { return w_; }
    int height() const { return h_; }

private:
    bool createDuplication();

    ComPtr<IDXGIAdapter1>          adapter_;
    ComPtr<IDXGIOutput1>           output_;
    ComPtr<ID3D11Device>           dev_;
    ComPtr<ID3D11DeviceContext>    ctx_;
    ComPtr<IDXGIOutputDuplication> dup_;
    ComPtr<ID3D11Texture2D>        copy_;
    int w_ = 0, h_ = 0;
};
