#include "tray.h"
#include <commdlg.h>
#include <shellapi.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

namespace {
constexpr UINT kTrayMsg = WM_APP + 1;
constexpr UINT kNotifyMsg = WM_APP + 2;
Tray* gTray = nullptr;

std::wstring toW(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}
std::string toU8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

// Icone 32x32 desenhado aqui: dois quadrados sobrepostos (olho esquerdo ciano, direito rosa).
HICON makeIcon() {
    const int S = 32;
    BITMAPV5HEADER bi{};
    bi.bV5Size = sizeof(bi);
    bi.bV5Width = S;
    bi.bV5Height = -S;
    bi.bV5Planes = 1;
    bi.bV5BitCount = 32;
    bi.bV5Compression = BI_BITFIELDS;
    bi.bV5RedMask = 0x00FF0000;
    bi.bV5GreenMask = 0x0000FF00;
    bi.bV5BlueMask = 0x000000FF;
    bi.bV5AlphaMask = 0xFF000000;
    void* bits = nullptr;
    HDC dc = GetDC(nullptr);
    HBITMAP color = CreateDIBSection(dc, (BITMAPINFO*)&bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    ReleaseDC(nullptr, dc);
    uint32_t* px = (uint32_t*)bits;
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) {
            uint32_t c = 0;
            const bool l = x >= 2 && x < 20 && y >= 7 && y < 25, r = x >= 12 && x < 30 && y >= 7 && y < 25;
            if (l && r) c = 0xFFB07BE0;       // sobreposicao
            else if (l) c = 0xFF4FC3E8;       // ciano
            else if (r) c = 0xFFE85A9A;       // rosa
            px[y * S + x] = c;
        }
    HBITMAP mask = CreateBitmap(S, S, 1, 1, nullptr);
    ICONINFO ii{TRUE, 0, 0, mask, color};
    HICON ic = CreateIconIndirect(&ii);
    DeleteObject(color);
    DeleteObject(mask);
    return ic;
}

enum : UINT {
    ID_INPUT = 100,     // +0..3
    ID_2D = 110,
    ID_RES = 120,       // +indice do preset
    ID_MBPS = 140,      // +indice
    ID_AUTO = 160,
    ID_OPEN = 170,
    ID_DESKTOP = 171,
    ID_PLAYPAUSE = 172,
    ID_CONSOLE = 180,
    ID_STARTUP = 181,
    ID_HIDDEN = 182,
    ID_FOLDER = 183,
    ID_QUIT = 190,
};
struct ResPreset { int w, h, fps; const wchar_t* label; };
const ResPreset kRes[] = {
    {7680, 2160, 60, L"7680x2160 @ 60 fps  (desktop e filmes)"},
    {5120, 1440, 90, L"5120x1440 @ 90 fps  (jogos)"},
    {5120, 1440, 60, L"5120x1440 @ 60 fps"},
    {3840, 1080, 90, L"3840x1080 @ 90 fps  (mais leve)"},
    {3840, 1080, 60, L"3840x1080 @ 60 fps"},
};
const int kMbps[] = {60, 80, 100, 120, 150, 180, 200, 250, 300};
}  // namespace

bool Tray::start() {
    gTray = this;
    run_ = true;
    th_ = std::thread(&Tray::loop, this);
    return true;
}

void Tray::stop() {
    if (!run_) return;
    run_ = false;
    if (hwnd_) PostMessageW(hwnd_, WM_CLOSE, 0, 0);
    if (th_.joinable()) th_.join();
}

void Tray::setState(const TrayState& s) {
    bool tipChanged;
    {
        std::lock_guard<std::mutex> lk(mx_);
        tipChanged = s.connected != state_.connected || s.player != state_.player || s.w != state_.w;
        state_ = s;
    }
    if (tipChanged && hwnd_) PostMessageW(hwnd_, kNotifyMsg, 0, 0);
}

bool Tray::pop(TrayCmd& c) {
    std::lock_guard<std::mutex> lk(mx_);
    if (q_.empty()) return false;
    c = q_.front();
    q_.pop_front();
    return true;
}

void Tray::push(const TrayCmd& c) {
    std::lock_guard<std::mutex> lk(mx_);
    q_.push_back(c);
}

void Tray::notify(const std::wstring& title, const std::wstring& text) {
    if (!hwnd_) return;
    NOTIFYICONDATAW n = nid_;
    n.uFlags = NIF_INFO;
    wcsncpy_s(n.szInfoTitle, title.c_str(), _TRUNCATE);
    wcsncpy_s(n.szInfo, text.c_str(), _TRUNCATE);
    n.dwInfoFlags = NIIF_NONE | NIIF_NOSOUND;
    Shell_NotifyIconW(NIM_MODIFY, &n);
}

LRESULT CALLBACK Tray::wndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    Tray* t = gTray;
    if (t && m == t->taskbarMsg_ && t->taskbarMsg_) {  // Explorer reiniciou: recoloca o icone
        Shell_NotifyIconW(NIM_ADD, &t->nid_);
        return 0;
    }
    switch (m) {
        case kTrayMsg:
            if (LOWORD(l) == WM_RBUTTONUP || LOWORD(l) == WM_CONTEXTMENU || LOWORD(l) == WM_LBUTTONUP) t->showMenu();
            else if (LOWORD(l) == WM_LBUTTONDBLCLK) {
                HWND con = GetConsoleWindow();
                if (con) ShowWindow(con, IsWindowVisible(con) ? SW_HIDE : SW_SHOW);
            }
            return 0;
        case kNotifyMsg: {
            TrayState s;
            {
                std::lock_guard<std::mutex> lk(t->mx_);
                s = t->state_;
            }
            wchar_t tip[128];
            swprintf_s(tip, L"Depth3D - %s%s", s.connected ? L"Pico conectado" : L"aguardando o Pico",
                       s.player ? L" (player)" : L"");
            wcsncpy_s(t->nid_.szTip, tip, _TRUNCATE);
            t->nid_.uFlags = NIF_TIP | NIF_ICON | NIF_MESSAGE;
            Shell_NotifyIconW(NIM_MODIFY, &t->nid_);
            return 0;
        }
        case WM_CLOSE:
            DestroyWindow(h);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

void Tray::showMenu() {
    TrayState s;
    {
        std::lock_guard<std::mutex> lk(mx_);
        s = state_;
    }
    auto flag = [](bool on) { return MF_STRING | (on ? MF_CHECKED : 0); };
    HMENU menu = CreatePopupMenu();
    wchar_t title[96];
    swprintf_s(title, L"Depth3D  -  %s", s.connected ? L"Pico conectado" : L"aguardando o Pico...");
    AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, title);
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);

    HMENU mode = CreatePopupMenu();
    const wchar_t* inputs[4] = {L"Tela 2D convertida em 3D (IA)", L"Tela já em lado a lado (SBS)", L"Tela já em cima/embaixo (OU)",
                                L"Jogo (profundidade do ReShade)"};
    for (int i = 0; i < 4; ++i) AppendMenuW(mode, flag(!s.player && s.input == i) | (s.player ? MF_GRAYED : 0), ID_INPUT + i, inputs[i]);
    AppendMenuW(mode, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(mode, flag(s.mode2d), ID_2D, L"Sem 3D (2D)");
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)mode, L"Modo");

    HMENU res = CreatePopupMenu();
    bool known = false;
    for (int i = 0; i < (int)(sizeof(kRes) / sizeof(kRes[0])); ++i) {
        const bool cur = kRes[i].w == s.w && kRes[i].h == s.h && kRes[i].fps == s.fps;
        known |= cur;
        AppendMenuW(res, flag(cur), ID_RES + i, kRes[i].label);
    }
    if (!known && s.w) {
        wchar_t cur[64];
        swprintf_s(cur, L"%dx%d @ %d fps (atual)", s.w, s.h, s.fps);
        AppendMenuW(res, MF_STRING | MF_CHECKED | MF_GRAYED, 0, cur);
    }
    AppendMenuW(res, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(res, MF_STRING | MF_GRAYED, 0, L"(o stream recomeça sozinho em alguns segundos)");
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)res, L"Resolução e fps");

    HMENU rate = CreatePopupMenu();
    AppendMenuW(rate, flag(s.autoRate), ID_AUTO, L"Automático (até o máximo)");
    AppendMenuW(rate, MF_SEPARATOR, 0, nullptr);
    for (int i = 0; i < (int)(sizeof(kMbps) / sizeof(kMbps[0])); ++i) {
        wchar_t t[48];
        swprintf_s(t, L"%d Mbps", kMbps[i]);
        AppendMenuW(rate, flag(s.mbps == kMbps[i]), ID_MBPS + i, t);
    }
    wchar_t rateTitle[64];
    if (s.autoRate && s.curMbps) swprintf_s(rateTitle, L"Bitrate (máx. %d, agora %d)", s.mbps, s.curMbps);
    else swprintf_s(rateTitle, L"Bitrate (%d Mbps)", s.mbps);
    AppendMenuW(menu, MF_POPUP, (UINT_PTR)rate, rateTitle);

    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, ID_OPEN, L"Abrir vídeo...");
    if (s.player) {
        AppendMenuW(menu, MF_STRING, ID_PLAYPAUSE, L"Play / pausa");
        AppendMenuW(menu, MF_STRING, ID_DESKTOP, L"Voltar para a área de trabalho");
    }
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    HWND con = GetConsoleWindow();
    AppendMenuW(menu, flag(con && IsWindowVisible(con)), ID_CONSOLE, L"Mostrar console (log)");
    AppendMenuW(menu, flag(startupEnabled()), ID_STARTUP, L"Iniciar com o Windows");
    AppendMenuW(menu, flag(iniGet("start_hidden") == "1"), ID_HIDDEN, L"Iniciar com o console oculto");
    AppendMenuW(menu, MF_STRING, ID_FOLDER, L"Abrir pasta do programa");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, ID_QUIT, L"Sair");

    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(hwnd_);
    const UINT id = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY, pt.x, pt.y, 0, hwnd_, nullptr);
    PostMessageW(hwnd_, WM_NULL, 0, 0);
    DestroyMenu(menu);  // destroi os submenus junto

    if (id >= ID_INPUT && id < ID_INPUT + 4) push({TrayCmd::Input, (int)(id - ID_INPUT)});
    else if (id == ID_2D) push({TrayCmd::Toggle2D});
    else if (id >= ID_RES && id < ID_RES + (sizeof(kRes) / sizeof(kRes[0]))) {
        const ResPreset& p = kRes[id - ID_RES];
        push({TrayCmd::Resolution, p.w, p.h, p.fps});
    } else if (id >= ID_MBPS && id < ID_MBPS + (sizeof(kMbps) / sizeof(kMbps[0]))) push({TrayCmd::Mbps, kMbps[id - ID_MBPS]});
    else if (id == ID_AUTO) push({TrayCmd::AutoRate, s.autoRate ? 0 : 1});
    else if (id == ID_PLAYPAUSE) push({TrayCmd::PlayPause});
    else if (id == ID_DESKTOP) push({TrayCmd::Desktop});
    else if (id == ID_OPEN) {
        wchar_t file[MAX_PATH * 4] = L"";
        OPENFILENAMEW of{};
        of.lStructSize = sizeof(of);
        of.hwndOwner = hwnd_;
        of.lpstrFilter = L"Vídeos\0*.mkv;*.mp4;*.m4v;*.mov;*.avi;*.ts;*.m2ts;*.webm;*.wmv\0Todos os arquivos\0*.*\0";
        of.lpstrFile = file;
        of.nMaxFile = (DWORD)(sizeof(file) / sizeof(file[0]));
        of.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (GetOpenFileNameW(&of)) {
            TrayCmd c{TrayCmd::OpenFile};
            c.path = toU8(file);
            push(c);
        }
    } else if (id == ID_CONSOLE) {
        if (con) ShowWindow(con, IsWindowVisible(con) ? SW_HIDE : SW_SHOW);
    } else if (id == ID_STARTUP) setStartup(!startupEnabled());
    else if (id == ID_HIDDEN) iniSet("start_hidden", iniGet("start_hidden") == "1" ? "0" : "1");
    else if (id == ID_FOLDER) ShellExecuteW(nullptr, L"open", exeDir().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    else if (id == ID_QUIT) push({TrayCmd::Quit});
}

void Tray::loop() {
    WNDCLASSW wc{};
    wc.lpfnWndProc = wndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"Depth3DTray";
    RegisterClassW(&wc);
    hwnd_ = CreateWindowExW(0, wc.lpszClassName, L"Depth3D", 0, 0, 0, 0, 0, nullptr, nullptr, wc.hInstance, nullptr);
    taskbarMsg_ = RegisterWindowMessageW(L"TaskbarCreated");
    icon_ = makeIcon();
    nid_.cbSize = sizeof(nid_);
    nid_.hWnd = hwnd_;
    nid_.uID = 1;
    nid_.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    nid_.uCallbackMessage = kTrayMsg;
    nid_.hIcon = icon_;
    wcsncpy_s(nid_.szTip, L"Depth3D - aguardando o Pico", _TRUNCATE);
    Shell_NotifyIconW(NIM_ADD, &nid_);
    MSG msg;
    while (run_ && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    Shell_NotifyIconW(NIM_DELETE, &nid_);
    if (icon_) DestroyIcon(icon_);
    hwnd_ = nullptr;
}

// ---------------------------------------------------------------- configuracao

std::wstring exeDir() {
    wchar_t p[MAX_PATH * 4];
    GetModuleFileNameW(nullptr, p, (DWORD)(sizeof(p) / sizeof(p[0])));
    std::wstring s(p);
    return s.substr(0, s.find_last_of(L"\\/"));
}

static std::wstring iniPath() { return exeDir() + L"\\depth3d.ini"; }

static std::vector<std::pair<std::string, std::string>> iniRead() {
    std::vector<std::pair<std::string, std::string>> kv;
    std::ifstream f(iniPath());
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() >= 3 && (unsigned char)line[0] == 0xEF) line = line.substr(3);  // BOM
        const size_t k = line.find_first_not_of(" \t");
        if (k == std::string::npos || line[k] == '#' || line[k] == ';') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            const size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
            return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
        };
        kv.push_back({trim(line.substr(0, eq)), trim(line.substr(eq + 1))});
    }
    return kv;
}

std::string iniGet(const std::string& key, const std::string& def) {
    for (auto& p : iniRead()) if (p.first == key) return p.second;
    return def;
}

void iniSet(const std::string& key, const std::string& value) {
    std::vector<std::string> lines;
    {
        std::ifstream f(iniPath());
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(line);
        }
    }
    bool done = false;
    for (auto& l : lines) {
        const size_t eq = l.find('=');
        if (eq == std::string::npos || l.empty() || l[0] == '#' || l[0] == ';') continue;
        std::string k = l.substr(0, eq);
        k.erase(k.find_last_not_of(" \t") + 1);
        if (k == key) { l = key + "=" + value; done = true; }
    }
    if (!done) lines.push_back(key + "=" + value);
    std::ofstream f(iniPath(), std::ios::trunc);
    for (auto& l : lines) f << l << "\r\n";
}

std::vector<std::string> iniArgs() {
    static const char* kFlags[] = {"8bit", "2d", "no-audio", "loop", "no-flow", "no-focus", "fixed-rate", "no-passthrough",
                                   "no-outpaint", "depth-reversed", "depth-flip"};
    std::vector<std::string> a;
    for (auto& p : iniRead()) {
        const std::string& k = p.first;
        if (k == "trt" || k == "start_hidden" || p.second.empty()) continue;
        const bool isFlag = std::find_if(std::begin(kFlags), std::end(kFlags), [&](const char* f) { return k == f; }) != std::end(kFlags);
        if (isFlag) {
            if (p.second == "1" || p.second == "true") a.push_back("--" + k);
        } else {
            a.push_back("--" + k);
            a.push_back(p.second);
        }
    }
    return a;
}

static const wchar_t* kRunKey = L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";

bool startupEnabled() {
    HKEY k;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, kRunKey, 0, KEY_READ, &k) != ERROR_SUCCESS) return false;
    const bool ok = RegQueryValueExW(k, L"Depth3D", nullptr, nullptr, nullptr, nullptr) == ERROR_SUCCESS;
    RegCloseKey(k);
    return ok;
}

void setStartup(bool on) {
    HKEY k;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, kRunKey, 0, KEY_SET_VALUE, &k) != ERROR_SUCCESS) return;
    if (on) {
        wchar_t p[MAX_PATH * 4];
        GetModuleFileNameW(nullptr, p, (DWORD)(sizeof(p) / sizeof(p[0])));
        std::wstring cmd = L"\"" + std::wstring(p) + L"\" --hidden";
        RegSetValueExW(k, L"Depth3D", 0, REG_SZ, (const BYTE*)cmd.c_str(), (DWORD)((cmd.size() + 1) * sizeof(wchar_t)));
    } else {
        RegDeleteValueW(k, L"Depth3D");
    }
    RegCloseKey(k);
}
