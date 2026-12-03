#pragma once
#include <windows.h>
#include <shellapi.h>
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Icone na bandeja do Windows: menu para trocar modo, resolucao e bitrate, abrir video, iniciar com o Windows etc.
// Roda numa thread propria; as escolhas viram comandos que o loop principal busca com pop().
struct TrayState {
    bool connected = false;
    bool player = false;   // tocando um video
    bool mode2d = false;
    int input = 0;         // 0 = 2D->3D (IA), 1 = SBS, 2 = cima/baixo, 3 = jogo
    int w = 0, h = 0, fps = 0;
    int mbps = 0, curMbps = 0;
    bool autoRate = true;
};

struct TrayCmd {
    enum Type { Input, Toggle2D, Resolution, Mbps, AutoRate, OpenFile, Desktop, PlayPause, Quit } type;
    int a = 0, b = 0, c = 0;
    std::string path;
};

class Tray {
public:
    ~Tray() { stop(); }
    bool start();
    void stop();
    void setState(const TrayState& s);
    bool pop(TrayCmd& c);
    void notify(const std::wstring& title, const std::wstring& text);

private:
    void loop();
    void showMenu();
    void push(const TrayCmd& c);
    static LRESULT CALLBACK wndProc(HWND, UINT, WPARAM, LPARAM);
    std::thread th_;
    std::atomic<bool> run_{false};
    HWND hwnd_ = nullptr;
    HICON icon_ = nullptr;
    UINT taskbarMsg_ = 0;
    NOTIFYICONDATAW nid_{};
    std::mutex mx_;
    TrayState state_;
    std::deque<TrayCmd> q_;
};

// ---- configuracao persistente (depth3d.ini na pasta do programa) ----
// Cada linha "chave=valor" vira "--chave valor" (ou so "--chave" para valor 1 em opcoes sem argumento).
// Chaves especiais: trt (pasta do TensorRT), start_hidden (1 = console oculto ao iniciar).
std::wstring exeDir();
std::string iniGet(const std::string& key, const std::string& def = "");
void iniSet(const std::string& key, const std::string& value);
std::vector<std::string> iniArgs();
bool startupEnabled();
void setStartup(bool on);
