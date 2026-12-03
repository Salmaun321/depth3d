// Add-on do ReShade: a cada frame copia a imagem final e o depth buffer do jogo para texturas
// compartilhadas na GPU, que o servidor Depth3D abre diretamente (sem passar pela CPU).
#include <windows.h>
#include <reshade.hpp>
#include <cstring>
#include "game_share.h"

using namespace reshade::api;

extern "C" __declspec(dllexport) const char* NAME = "Depth3D";
extern "C" __declspec(dllexport) const char* DESCRIPTION =
    "Envia a imagem e o depth buffer do jogo para o streamer Depth3D (3D estereo no Pico 4). "
    "Requer o efeito Depth3D.fx ligado.";

static HANDLE g_map = nullptr;
static gameshare::Header* g_sh = nullptr;

struct State {
    device* dev = nullptr;
    resource color[gameshare::kSlots] = {};
    resource depth[gameshare::kSlots] = {};
    resource_desc cdesc{}, ddesc{};
    bool ok = false;
    uint32_t frame = 0, generation = 0;
    fence fnc = {};       // sinalizado pela GPU do jogo quando a copia do slot termina
    uint64_t fenceValue = 0;
};
static State g;

static void destroyCopies(effect_runtime* rt) {
    if (!g.dev) return;
    if (rt) rt->get_command_queue()->wait_idle();
    for (int i = 0; i < gameshare::kSlots; ++i) {
        if (g.color[i].handle) g.dev->destroy_resource(g.color[i]);
        if (g.depth[i].handle) g.dev->destroy_resource(g.depth[i]);
        g.color[i] = {};
        g.depth[i] = {};
        if (g_sh) { g_sh->color[i] = 0; g_sh->depth[i] = 0; }
    }
    if (g.fnc.handle) { g.dev->destroy_fence(g.fnc); g.fnc = {}; }
    if (g_sh) g_sh->reserved[7] = 0;
    g.ok = false;
}

static bool sameDesc(const resource_desc& a, const resource_desc& b) {
    return a.texture.width == b.texture.width && a.texture.height == b.texture.height && a.texture.format == b.texture.format;
}

static bool createCopy(device* dev, const resource_desc& src, resource* out, uint64_t* handleOut) {
    resource_desc d(src.texture.width, src.texture.height, 1, 1, format_to_typeless(src.texture.format), 1,
                    memory_heap::gpu_only, resource_usage::copy_dest | resource_usage::shader_resource,
                    resource_flags::shared | resource_flags::shared_nt_handle);
    void* h = nullptr;
    if (!dev->create_resource(d, nullptr, resource_usage::general, out, &h)) return false;
    *handleOut = (uint64_t)(uintptr_t)h;
    return true;
}

static bool ensureCopies(effect_runtime* rt, device* dev, const resource_desc& cd, const resource_desc& dd) {
    if (g.ok && g.dev == dev && sameDesc(cd, g.cdesc) && sameDesc(dd, g.ddesc)) return true;
    destroyCopies(rt);
    g.dev = dev;
    g.cdesc = cd;
    g.ddesc = dd;
    for (int i = 0; i < gameshare::kSlots; ++i) {
        if (!createCopy(dev, cd, &g.color[i], &g_sh->color[i]) || !createCopy(dev, dd, &g.depth[i], &g_sh->depth[i])) {
            reshade::log::message(reshade::log::level::error, "Depth3D: nao foi possivel criar texturas compartilhadas.");
            destroyCopies(rt);
            return false;
        }
    }
    g_sh->width = cd.texture.width;
    g_sh->height = cd.texture.height;
    g_sh->colorFormat = (uint32_t)format_to_typeless(cd.texture.format);
    g_sh->depthWidth = dd.texture.width;
    g_sh->depthHeight = dd.texture.height;
    g_sh->depthFormat = (uint32_t)format_to_typeless(dd.texture.format);
    g_sh->api = (uint32_t)dev->get_api();
    // Fence compartilhado: o servidor espera na GPU a copia do frame mais novo terminar e le esse frame
    // (sem ele, le o frame anterior por seguranca = 1 frame a mais de atraso).
    g_sh->reserved[7] = 0;
    if (dev->check_capability(device_caps::shared_fence_nt_handle)) {
        void* fh = nullptr;
        if (dev->create_fence(0, fence_flags::shared | fence_flags::shared_nt_handle, &g.fnc, &fh) && fh) {
            g.fenceValue = 0;
            g_sh->reserved[2] = (uint32_t)((uint64_t)(uintptr_t)fh & 0xffffffffu);
            g_sh->reserved[3] = (uint32_t)((uint64_t)(uintptr_t)fh >> 32);
            g_sh->reserved[7] = 1;
        } else {
            g.fnc = {};
        }
    }
    g_sh->pid = GetCurrentProcessId();
    g_sh->generation = ++g.generation;
    g_sh->magic = gameshare::kMagic;
    g_sh->version = gameshare::kVersion;
    g.ok = true;
    reshade::log::message(reshade::log::level::info, "Depth3D: texturas compartilhadas criadas.");
    return true;
}

// Registra no ReShade.log o motivo de nao enviar frames (uma vez por motivo).
static void why(int code, const char* msg) {
    static int last = -1;
    if (code == last) return;
    last = code;
    reshade::log::message(code == 0 ? reshade::log::level::info : reshade::log::level::warning, msg);
    if (g_sh) g_sh->reserved[0] = (uint32_t)code;  // o servidor tambem mostra
}

static void onFinishEffects(effect_runtime* rt, command_list* cmd, resource_view, resource_view) {
    if (!g_sh) { why(1, "Depth3D: memoria compartilhada indisponivel."); return; }
    device* dev = rt->get_device();
    const resource bb = rt->get_current_back_buffer();
    const resource_desc cd = dev->get_resource_desc(bb);
    if (cd.texture.samples > 1) { why(2, "Depth3D: back buffer com MSAA nao suportado."); return; }

    // depth do jogo ja copiado pelo efeito Depth3D.fx para uma textura R32F (formato que pode ser compartilhado
    // entre DirectX 12 e 11, ao contrario dos formatos de depth/stencil dos jogos)
    const effect_texture_variable var = rt->find_texture_variable("Depth3D.fx", "Depth3D_Out");
    if (!var.handle) {
        why(3, "Depth3D: textura Depth3D_Out nao encontrada. Use o Depth3D.fx novo (pasta reshade do pacote) e "
               "ligue a tecnica Depth3D. Se 'Carregar apenas efeitos ligados' estiver ativo, a tecnica precisa estar ligada.");
        g_sh->reserved[1] = g_sh->reserved[1] + 1;
        return;
    }
    resource_view srv{};
    rt->get_texture_binding(var, &srv, nullptr);
    if (!srv.handle) { why(4, "Depth3D: Depth3D_Out ainda sem dados (tecnica Depth3D desligada?)."); return; }
    const resource depth = dev->get_resource_from_view(srv);
    if (!depth.handle) { why(5, "Depth3D: recurso de Depth3D_Out invalido."); return; }
    const resource_desc dd = dev->get_resource_desc(depth);
    if (dd.texture.samples > 1) { why(2, "Depth3D: textura com MSAA nao suportada."); return; }
    if (!ensureCopies(rt, dev, cd, dd)) { why(6, "Depth3D: falha ao criar as texturas compartilhadas."); return; }
    why(0, "Depth3D: enviando imagem e depth ao streamer.");

    const uint32_t slot = (g.frame + 1) % gameshare::kSlots;
    cmd->barrier(g.color[slot], resource_usage::general, resource_usage::copy_dest);
    cmd->barrier(g.depth[slot], resource_usage::general, resource_usage::copy_dest);
    cmd->barrier(bb, resource_usage::render_target, resource_usage::copy_source);
    cmd->copy_resource(bb, g.color[slot]);
    cmd->barrier(bb, resource_usage::copy_source, resource_usage::render_target);
    cmd->barrier(depth, resource_usage::shader_resource, resource_usage::copy_source);
    cmd->copy_resource(depth, g.depth[slot]);
    cmd->barrier(depth, resource_usage::copy_source, resource_usage::shader_resource);
    cmd->barrier(g.color[slot], resource_usage::copy_dest, resource_usage::general);
    cmd->barrier(g.depth[slot], resource_usage::copy_dest, resource_usage::general);

    if (g.fnc.handle) {
        command_queue* q = rt->get_command_queue();
        q->flush_immediate_command_list();
        if (q->signal(g.fnc, ++g.fenceValue)) g_sh->reserved[4 + slot] = (uint32_t)g.fenceValue;
        else g_sh->reserved[7] = 0;
    }
    MemoryBarrier();
    g.frame++;
    g_sh->latest = slot;
    g_sh->frame = g.frame;
}

static void onDestroyRuntime(effect_runtime* rt) {
    if (g.dev == rt->get_device()) destroyCopies(rt);
}

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
    switch (reason) {
        case DLL_PROCESS_ATTACH:
            if (!reshade::register_addon(module)) return FALSE;
            g_map = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(gameshare::Header),
                                       DEPTH3D_SHARE_NAME);
            if (g_map) {
                g_sh = (gameshare::Header*)MapViewOfFile(g_map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(gameshare::Header));
                if (g_sh) {
                    memset(g_sh, 0, sizeof(*g_sh));
                    g_sh->version = gameshare::kVersion;
                    g_sh->pid = GetCurrentProcessId();
                    g_sh->reserved[0] = 100;  // carregado, aguardando o primeiro frame
                }
            }
            reshade::register_event<reshade::addon_event::reshade_finish_effects>(onFinishEffects);
            reshade::register_event<reshade::addon_event::destroy_effect_runtime>(onDestroyRuntime);
            break;
        case DLL_PROCESS_DETACH:
            reshade::unregister_addon(module);
            if (g_sh) { g_sh->magic = 0; UnmapViewOfFile(g_sh); }
            if (g_map) CloseHandle(g_map);
            break;
    }
    return TRUE;
}
