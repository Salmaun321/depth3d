#pragma once
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdint>
#include <vector>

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
    // HDR ligado no Windows: a textura e scRGB FP16 (linear) e precisa de tone mapping.
    bool hdr() const { return hdr_; }
    float sdrWhiteNits() const { return sdrWhite_; }
    int height() const { return h_; }

    // Cursor do mouse convertido para BGRA (alpha 0 = transparente, 1 = inverter, 2..255 = mistura).
    bool cursorVisible() const { return curVisible_ && curW_ > 0; }
    bool takeCursorShapeDirty() { bool d = curDirty_; curDirty_ = false; return d; }
    const std::vector<uint32_t>& cursorPixels() const { return cur_; }
    int cursorW() const { return curW_; }
    int cursorH() const { return curH_; }
    int cursorX() const { return curX_; }
    int cursorY() const { return curY_; }

private:
    bool createDuplication();
    void updateCursor(const DXGI_OUTDUPL_FRAME_INFO& info);
    std::vector<uint8_t> shapeBuf_;
    std::vector<uint32_t> cur_;
    int curW_ = 0, curH_ = 0, curX_ = 0, curY_ = 0;
    bool curVisible_ = false, curDirty_ = false, formatChecked_ = false;

    ComPtr<IDXGIAdapter1>          adapter_;
    ComPtr<IDXGIOutput1>           output_;
    ComPtr<ID3D11Device>           dev_;
    ComPtr<ID3D11DeviceContext>    ctx_;
    ComPtr<IDXGIOutputDuplication> dup_;
    ComPtr<ID3D11Texture2D>        copy_;
    ComPtr<ID3D11Texture2D>        clean_;  // desktop sem cursor
    int w_ = 0, h_ = 0;
    bool hdr_ = false;
    float sdrWhite_ = 200.f;
    bool createTextures();
    void querySdrWhite();
};
