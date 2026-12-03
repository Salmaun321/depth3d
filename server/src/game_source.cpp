#include "game_source.h"
#include "kernels.h"
#include <cstdio>

bool GameSource::init(IDXGIAdapter1* adapter) {
    // Dispositivo D3D12 na mesma placa: so para abrir os handles e saber o tamanho das alocacoes.
    if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d12_)))) {
        printf("Jogo: nao foi possivel criar o dispositivo D3D12.\n");
        return false;
    }
    return true;
}

void GameSource::closeTextures() {
    auto freeOne = [](Imported& im) {
        if (im.tex) cudaDestroyTextureObject(im.tex);
        if (im.mip) cudaFreeMipmappedArray(im.mip);
        if (im.mem) cudaDestroyExternalMemory(im.mem);
        im = Imported{};
    };
    for (int i = 0; i < gameshare::kSlots; ++i) { freeOne(color_[i]); freeOne(depth_[i]); }
    if (sem_) { cudaDestroyExternalSemaphore(sem_); sem_ = nullptr; }
    if (canvasTex_) cudaDestroyTextureObject(canvasTex_);
    if (canvasSurf_) cudaDestroySurfaceObject(canvasSurf_);
    if (canvas_) cudaFreeArray(canvas_);
    canvasTex_ = 0; canvasSurf_ = 0; canvas_ = nullptr;
    open_ = false;
}

// Formato CUDA de cada formato DXGI (sem tipo) vindo do add-on. colorKind: 0 RGBA8, 1 BGRA8, 2 RGB10A2, 3 RGBA16F.
static bool cudaFormat(uint32_t f, bool depth, cudaChannelFormatDesc& cd, int& kind) {
    if (depth) {
        if (f == DXGI_FORMAT_R32_TYPELESS || f == DXGI_FORMAT_R32_FLOAT) { cd = cudaCreateChannelDesc<float>(); return true; }
        return false;
    }
    switch (f) {
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
            cd = cudaCreateChannelDesc<uchar4>(); kind = 0; return true;
        case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        case DXGI_FORMAT_B8G8R8X8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_UNORM:
            cd = cudaCreateChannelDesc<uchar4>(); kind = 1; return true;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM:
            cd = cudaCreateChannelDesc<unsigned int>(); kind = 2; return true;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
            cd = cudaCreateChannelDescHalf4(); kind = 3; return true;
        default: return false;
    }
}

bool GameSource::import(uint64_t handle, uint32_t format, int w, int h, bool depth, Imported& out, const char* what, int i) {
    HANDLE mine = nullptr;
    if (!handle || !DuplicateHandle(proc_, (HANDLE)(uintptr_t)handle, GetCurrentProcess(), &mine, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
        printf("Jogo: DuplicateHandle(%s[%d]) falhou, erro %lu.\n", what, i, GetLastError());
        return false;
    }
    // tamanho exato da alocacao (o CUDA exige)
    ComPtr<ID3D12Resource> res;
    HRESULT hr = d3d12_->OpenSharedHandle(mine, IID_PPV_ARGS(&res));
    if (FAILED(hr)) { printf("Jogo: OpenSharedHandle(%s[%d]) falhou: 0x%08lx.\n", what, i, (unsigned long)hr); CloseHandle(mine); return false; }
    const D3D12_RESOURCE_DESC rd = res->GetDesc();
    const D3D12_RESOURCE_ALLOCATION_INFO ai = d3d12_->GetResourceAllocationInfo(0, 1, &rd);

    cudaExternalMemoryHandleDesc md{};
    md.type = sh_->api == 0xc000 ? cudaExternalMemoryHandleTypeD3D12Resource : cudaExternalMemoryHandleTypeD3D11Resource;
    md.handle.win32.handle = mine;
    md.size = ai.SizeInBytes;
    md.flags = cudaExternalMemoryDedicated;
    cudaError_t e = cudaImportExternalMemory(&out.mem, &md);
    CloseHandle(mine);
    if (e != cudaSuccess) { printf("Jogo: cudaImportExternalMemory(%s[%d]) falhou: %s.\n", what, i, cudaGetErrorString(e)); return false; }

    cudaChannelFormatDesc cd{};
    int kind = 0;
    if (!cudaFormat(format, depth, cd, kind)) { printf("Jogo: formato %u de %s nao suportado.\n", format, what); return false; }
    if (!depth) colorFmt_ = kind;
    cudaExternalMemoryMipmappedArrayDesc ad{};
    ad.offset = 0;
    ad.formatDesc = cd;
    ad.extent = make_cudaExtent(w, h, 0);
    ad.numLevels = 1;
    e = cudaExternalMemoryGetMappedMipmappedArray(&out.mip, out.mem, &ad);
    if (e != cudaSuccess) { printf("Jogo: mapeamento CUDA de %s[%d] falhou: %s.\n", what, i, cudaGetErrorString(e)); return false; }
    cudaGetMipmappedArrayLevel(&out.arr, out.mip, 0);

    cudaResourceDesc rsd{};
    rsd.resType = cudaResourceTypeArray;
    rsd.res.array.array = out.arr;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    if (depth) {  // depth: coordenadas normalizadas, interpolado
        td.filterMode = cudaFilterModeLinear;
        td.readMode = cudaReadModeElementType;
        td.normalizedCoords = 1;
    } else {      // imagem: lida pixel a pixel no kernel de conversao
        td.filterMode = cudaFilterModePoint;
        td.readMode = (kind == 0 || kind == 1) ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
        td.normalizedCoords = 0;
    }
    cudaCreateTextureObject(&out.tex, &rsd, &td, nullptr);
    return true;
}

bool GameSource::openTextures() {
    closeTextures();
    proc_ = OpenProcess(PROCESS_DUP_HANDLE, FALSE, sh_->pid);
    if (!proc_) { printf("Jogo: sem permissao para acessar o processo do jogo (rode os dois no mesmo nivel de admin).\n"); return false; }
    w_ = (int)sh_->width; h_ = (int)sh_->height; dw_ = (int)sh_->depthWidth; dh_ = (int)sh_->depthHeight;
    bool ok = true;
    for (int i = 0; i < gameshare::kSlots && ok; ++i)
        ok = import(sh_->color[i], sh_->colorFormat, w_, h_, false, color_[i], "imagem", i) &&
             import(sh_->depth[i], sh_->depthFormat, dw_, dh_, true, depth_[i], "depth", i);
    if (ok && sh_->reserved[7]) {
        const uint64_t fh = (uint64_t)sh_->reserved[2] | ((uint64_t)sh_->reserved[3] << 32);
        HANDLE mine = nullptr;
        if (fh && DuplicateHandle(proc_, (HANDLE)(uintptr_t)fh, GetCurrentProcess(), &mine, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
            cudaExternalSemaphoreHandleDesc sd{};
            sd.type = sh_->api == 0xc000 ? cudaExternalSemaphoreHandleTypeD3D12Fence : cudaExternalSemaphoreHandleTypeD3D11Fence;
            sd.handle.win32.handle = mine;
            if (cudaImportExternalSemaphore(&sem_, &sd) != cudaSuccess) { sem_ = nullptr; cudaGetLastError(); }
            CloseHandle(mine);
        }
    }
    CloseHandle(proc_);
    proc_ = nullptr;
    if (ok) {
        // canvas BGRA (o formato que o resto do pipeline usa)
        cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
        ok = cudaMallocArray(&canvas_, &cd, w_, h_, cudaArraySurfaceLoadStore) == cudaSuccess;
        if (ok) {
            cudaResourceDesc rsd{};
            rsd.resType = cudaResourceTypeArray;
            rsd.res.array.array = canvas_;
            cudaCreateSurfaceObject(&canvasSurf_, &rsd);
            cudaTextureDesc td{};
            td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
            td.filterMode = cudaFilterModeLinear;
            td.readMode = cudaReadModeNormalizedFloat;
            td.normalizedCoords = 1;
            cudaCreateTextureObject(&canvasTex_, &rsd, &td, nullptr);
        }
    }
    if (!ok) {
        printf("Jogo: nao foi possivel abrir as texturas do jogo; tentarei de novo quando o jogo recria-las.\n");
        failedGeneration_ = sh_->generation;
        closeTextures();
        return false;
    }
    generation_ = sh_->generation;
    open_ = true;
    static const char* kinds[] = {"RGBA8", "BGRA8", "RGB10A2", "RGBA16F (HDR)"};
    printf("Jogo conectado (%s%s): imagem %dx%d %s, depth %dx%d\n", sh_->api == 0xc000 ? "D3D12" : sh_->api == 0xb000 ? "D3D11" : "outra API",
           sem_ ? ", fence: frame mais novo" : ", sem fence: 1 frame de atraso (atualize o add-on)", w_, h_, kinds[colorFmt_], dw_, dh_);
    return true;
}

const char* GameSource::reason() {
    if (!sh_) return "o add-on Depth3D nao esta carregado em nenhum jogo (confira a aba Add-ons do ReShade).";
    if (failedGeneration_ && sh_->generation == failedGeneration_) return "as texturas do jogo nao puderam ser abertas (veja a mensagem acima).";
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
    if (!d3d12_) return false;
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
    const ULONGLONG now = GetTickCount64();
    if (sh_->frame != lastFrame_) { lastFrame_ = sh_->frame; lastFrameTick_ = now; }
    if (now - lastFrameTick_ > 2000) {  // jogo fechado/parado
        if (open_) closeTextures();
        UnmapViewOfFile(sh_); CloseHandle(map_); sh_ = nullptr; map_ = nullptr;
        failedGeneration_ = 0;
        return false;
    }
    if (!open_ || sh_->generation != generation_) {
        if (sh_->generation == failedGeneration_) return false;
        return openTextures();
    }
    return true;
}

bool GameSource::acquire(cudaStream_t s, cudaTextureObject_t& color, cudaTextureObject_t& depth) {
    if (!open_) return false;
    if (sem_ && !sh_->reserved[7]) { cudaDestroyExternalSemaphore(sem_); sem_ = nullptr; }
    uint32_t slot;
    if (sem_) {
        // frame mais novo: a GPU do CUDA espera o fence do jogo (copia desse slot terminada)
        slot = sh_->latest % gameshare::kSlots;
        cudaExternalSemaphoreWaitParams wp{};
        wp.params.fence.value = sh_->reserved[4 + slot];
        cudaWaitExternalSemaphoresAsync(&sem_, &wp, 1, s);
    } else {
        slot = (sh_->latest + gameshare::kSlots - 1) % gameshare::kSlots;  // ja copiado pelo jogo
    }
    launchGameColor(color_[slot].tex, colorFmt_, canvasSurf_, w_, h_, s);
    color = canvasTex_;
    depth = depth_[slot].tex;
    return true;
}

GameSource::~GameSource() {
    closeTextures();
    if (sh_) UnmapViewOfFile(sh_);
    if (map_) CloseHandle(map_);
}
