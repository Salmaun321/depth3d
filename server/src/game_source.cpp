#include "game_source.h"
#include <cuda_d3d11_interop.h>
#include <d3dcompiler.h>
#include <cstdio>

static const char* kShader = R"(
Texture2D<float4> C : register(t0);
Texture2D<float> D : register(t1);
RWTexture2D<unorm float4> OC : register(u0);
RWTexture2D<float> OD : register(u1);
cbuffer P : register(b0) { uint w, h, dw, dh; uint hdr, p0, p1, p2; };
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= w || id.y >= h) return;
    float4 c = C[id.xy];
    if (hdr) {  // scRGB (linear, 1.0 = 80 nits): tone mapping simples + sRGB
        float3 x = max(c.rgb * 0.8, 0.0);
        x = x / (1.0 + x);
        c.rgb = (x <= 0.0031308) ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
    }
    OC[id.xy] = float4(c.b, c.g, c.r, 1.0);  // bytes na ordem B,G,R,A (o que os kernels CUDA esperam)
    OD[id.xy] = D[uint2(id.x * dw / w, id.y * dh / h)];
}
)";

// Formato de visualizacao para cada formato "sem tipo" vindo do add-on
static DXGI_FORMAT colorView(uint32_t f, bool& hdr) {
    hdr = false;
    switch (f) {
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_B8G8R8X8_TYPELESS: return DXGI_FORMAT_B8G8R8X8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: hdr = true; return DXGI_FORMAT_R16G16B16A16_FLOAT;
        default: return (DXGI_FORMAT)f;
    }
}
static DXGI_FORMAT depthView(uint32_t f) {
    switch (f) {
        case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
        default: return (DXGI_FORMAT)f;
    }
}

bool GameSource::init(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    dev_ = dev;
    ctx_ = ctx;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&dev1_)))) return false;
    ComPtr<ID3DBlob> code, err;
    if (FAILED(D3DCompile(kShader, strlen(kShader), "depth3d_game", nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &err))) {
        printf("Jogo: erro no shader: %s\n", err ? (const char*)err->GetBufferPointer() : "?");
        return false;
    }
    dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &cs_);
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = 32;
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    dev->CreateBuffer(&bd, nullptr, &cb_);
    return cs_ && cb_;
}

void GameSource::closeTextures() {
    if (texC_) cudaDestroyTextureObject(texC_);
    if (texD_) cudaDestroyTextureObject(texD_);
    texC_ = texD_ = 0;
    if (resC_) cudaGraphicsUnregisterResource(resC_);
    if (resD_) cudaGraphicsUnregisterResource(resD_);
    resC_ = resD_ = nullptr;
    for (int i = 0; i < gameshare::kSlots; ++i) { srcC_[i].Reset(); srcD_[i].Reset(); srvC_[i].Reset(); srvD_[i].Reset(); }
    outC_.Reset(); outD_.Reset(); uavC_.Reset(); uavD_.Reset();
    open_ = false;
}

bool GameSource::openTextures() {
    closeTextures();
    HANDLE proc = OpenProcess(PROCESS_DUP_HANDLE, FALSE, sh_->pid);
    if (!proc) { printf("Jogo: sem permissao para acessar o processo do jogo (rode os dois no mesmo nivel de admin).\n"); return false; }
    auto openOne = [&](uint64_t h, ComPtr<ID3D11Texture2D>& tex, const char* what, int i) {
        HANDLE mine = nullptr;
        if (!h) { printf("Jogo: %s[%d] sem handle.\n", what, i); return false; }
        if (!DuplicateHandle(proc, (HANDLE)(uintptr_t)h, GetCurrentProcess(), &mine, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
            printf("Jogo: DuplicateHandle(%s[%d]) falhou, erro %lu.\n", what, i, GetLastError());
            return false;
        }
        HRESULT hr = dev1_->OpenSharedResource1(mine, IID_PPV_ARGS(&tex));
        CloseHandle(mine);
        if (FAILED(hr)) printf("Jogo: OpenSharedResource1(%s[%d], formato %u) falhou: 0x%08lx.\n", what, i,
                               what[0] == 'i' ? sh_->colorFormat : sh_->depthFormat, (unsigned long)hr);
        return SUCCEEDED(hr);
    };
    bool ok = true;
    for (int i = 0; i < gameshare::kSlots && ok; ++i)
        ok = openOne(sh_->color[i], srcC_[i], "imagem", i) && openOne(sh_->depth[i], srcD_[i], "depth", i);
    CloseHandle(proc);
    if (!ok) {
        printf("Jogo: nao foi possivel abrir as texturas do jogo; tentarei de novo quando o jogo recria-las.\n");
        failedGeneration_ = sh_->generation;
        closeTextures();
        return false;
    }

    w_ = (int)sh_->width; h_ = (int)sh_->height; dw_ = (int)sh_->depthWidth; dh_ = (int)sh_->depthHeight;
    const DXGI_FORMAT cv = colorView(sh_->colorFormat, hdr_), dv = depthView(sh_->depthFormat);
    for (int i = 0; i < gameshare::kSlots; ++i) {
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 1;
        sd.Format = cv;
        if (FAILED(dev_->CreateShaderResourceView(srcC_[i].Get(), &sd, &srvC_[i]))) ok = false;
        sd.Format = dv;
        if (FAILED(dev_->CreateShaderResourceView(srcD_[i].Get(), &sd, &srvD_[i]))) ok = false;
    }
    if (!ok) { printf("Jogo: formato nao suportado (imagem %u, depth %u).\n", sh_->colorFormat, sh_->depthFormat); closeTextures(); return false; }

    D3D11_TEXTURE2D_DESC td{};
    td.Width = w_; td.Height = h_; td.MipLevels = 1; td.ArraySize = 1; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dev_->CreateTexture2D(&td, nullptr, &outC_);
    td.Format = DXGI_FORMAT_R32_FLOAT;
    dev_->CreateTexture2D(&td, nullptr, &outD_);
    dev_->CreateUnorderedAccessView(outC_.Get(), nullptr, &uavC_);
    dev_->CreateUnorderedAccessView(outD_.Get(), nullptr, &uavD_);
    if (cudaGraphicsD3D11RegisterResource(&resC_, outC_.Get(), cudaGraphicsRegisterFlagsNone) != cudaSuccess ||
        cudaGraphicsD3D11RegisterResource(&resD_, outD_.Get(), cudaGraphicsRegisterFlagsNone) != cudaSuccess) {
        printf("Jogo: falha no registro CUDA.\n");
        closeTextures();
        return false;
    }
    generation_ = sh_->generation;
    open_ = true;
    static const char* apis[] = {"?", "D3D9", "D3D10", "D3D11", "D3D12"};
    const uint32_t a = sh_->api >> 12;
    printf("Jogo conectado (%s): imagem %dx%d (formato %u%s), depth %dx%d (formato %u)\n", a >= 9 && a <= 12 ? apis[a - 8] : "outra API",
           w_, h_, sh_->colorFormat, hdr_ ? ", HDR" : "", dw_, dh_, sh_->depthFormat);
    return true;
}

const char* GameSource::reason() {
    if (!sh_) return "o add-on Depth3D nao esta carregado em nenhum jogo (confira a aba Add-ons do ReShade).";
    switch (sh_->reserved[0]) {
        case 100: return "add-on carregado, aguardando o primeiro frame do ReShade.";
        case 3: return "o add-on nao encontra a textura Depth3D_Out: copie o Depth3D.fx novo e ligue a tecnica Depth3D.";
        case 4: return "a tecnica Depth3D parece desligada no ReShade.";
        case 2: return "o jogo usa MSAA no back buffer/depth (nao suportado).";
        case 6: return "o add-on nao conseguiu criar as texturas compartilhadas (veja o ReShade.log).";
        case 0: return sh_->frame < 3 ? "iniciando..." : "o jogo parou de enviar frames (pausado/minimizado?).";
        default: return "estado desconhecido (veja o ReShade.log).";
    }
}

bool GameSource::available() {
    if (!sh_) {
        map_ = OpenFileMappingA(FILE_MAP_READ, FALSE, DEPTH3D_SHARE_NAME);
        if (!map_) return false;
        sh_ = (const gameshare::Header*)MapViewOfFile(map_, FILE_MAP_READ, 0, 0, sizeof(gameshare::Header));
        if (!sh_) { CloseHandle(map_); map_ = nullptr; return false; }
    }
    if (sh_->version != gameshare::kVersion) return false;
    if (sh_->magic != gameshare::kMagic || sh_->frame < 3) {
        if (open_) closeTextures();
        return false;
    }
    // jogo parado/fechado ha mais de 2 s: considera indisponivel
    const ULONGLONG now = GetTickCount64();
    if (sh_->frame != lastFrame_) { lastFrame_ = sh_->frame; lastFrameTick_ = now; }
    if (now - lastFrameTick_ > 2000) {
        if (open_) closeTextures();
        UnmapViewOfFile(sh_); CloseHandle(map_); sh_ = nullptr; map_ = nullptr;
        return false;
    }
    if (!open_ || sh_->generation != generation_) {
        if (sh_->generation == failedGeneration_) return false;  // ja falhou para estas texturas: nao insiste
        return openTextures();
    }
    return true;
}

bool GameSource::acquire(cudaStream_t s, cudaTextureObject_t& color, cudaTextureObject_t& depth) {
    if (!open_) return false;
    // le o slot anterior ao mais recente: a copia do jogo para ele ja terminou
    const uint32_t slot = (sh_->latest + gameshare::kSlots - 1) % gameshare::kSlots;
    const uint32_t cbData[8] = {(uint32_t)w_, (uint32_t)h_, (uint32_t)dw_, (uint32_t)dh_, hdr_ ? 1u : 0u, 0, 0, 0};
    ctx_->UpdateSubresource(cb_.Get(), 0, nullptr, cbData, 0, 0);
    ID3D11ShaderResourceView* srvs[2] = {srvC_[slot].Get(), srvD_[slot].Get()};
    ID3D11UnorderedAccessView* uavs[2] = {uavC_.Get(), uavD_.Get()};
    ctx_->CSSetShader(cs_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 2, srvs);
    ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    ctx_->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
    ctx_->Dispatch((w_ + 15) / 16, (h_ + 15) / 16, 1);
    ID3D11ShaderResourceView* nullS[2] = {};
    ID3D11UnorderedAccessView* nullU[2] = {};
    ctx_->CSSetShaderResources(0, 2, nullS);
    ctx_->CSSetUnorderedAccessViews(0, 2, nullU, nullptr);

    cudaGraphicsResource* res[2] = {resC_, resD_};
    if (cudaGraphicsMapResources(2, res, s) != cudaSuccess) return false;
    cudaArray_t aC, aD;
    cudaGraphicsSubResourceGetMappedArray(&aC, resC_, 0, 0);
    cudaGraphicsSubResourceGetMappedArray(&aD, resD_, 0, 0);
    auto mk = [](cudaArray_t a, bool normalized) {
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = a;
        cudaTextureDesc td{};
        td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear;
        td.readMode = normalized ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
        td.normalizedCoords = 1;
        cudaTextureObject_t t = 0;
        cudaCreateTextureObject(&t, &rd, &td, nullptr);
        return t;
    };
    texC_ = mk(aC, true);
    texD_ = mk(aD, false);
    color = texC_;
    depth = texD_;
    return true;
}

void GameSource::release(cudaStream_t s) {
    if (texC_) cudaDestroyTextureObject(texC_);
    if (texD_) cudaDestroyTextureObject(texD_);
    texC_ = texD_ = 0;
    cudaGraphicsResource* res[2] = {resC_, resD_};
    cudaGraphicsUnmapResources(2, res, s);
}

GameSource::~GameSource() {
    closeTextures();
    if (sh_) UnmapViewOfFile(sh_);
    if (map_) CloseHandle(map_);
}
