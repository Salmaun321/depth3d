#pragma once
#include <winsock2.h>
#include <ws2tcpip.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <map>
#include <memory>
#include "protocol.h"

// Servidor UDP: descobre o Pico pelo HELLO dele, envia frames fatiados com
// paridade XOR (FEC) e espalha o envio ao longo de paceMs para nao estourar o Wi-Fi.
class UdpServer {
public:
    ~UdpServer() { stop(); }
    bool start(uint16_t port, double linkMbps);
    void stop();
    bool hasClient() const { return hasClient_; }
    bool takeIdrRequest() { return idrReq_.exchange(false); }
    void setStreamSize(int w, int h) { streamW_ = (uint16_t)w; streamH_ = (uint16_t)h; }
    void setMono(bool m) { mono_ = m; }
    // Formato do video (FLAG_H264 / FLAG_OU / FLAG_FILE / FLAG_HALF); 0 = HEVC do NVENC.
    void setVideoFlags(uint8_t f) { vflags_ = f; }
    // Envia um bloco de audio PCM s16 intercalado (thread-safe).
    void sendAudio(const int16_t* samples, int frames, int channels, int rate);

    // Comandos vindos do Pico (lidos e zerados pelo laco principal).
    std::atomic<int> cmdToggle2d{0}, cmdPlayPause{0}, cmdSeek{0}, cmdDesktop{0};
    std::atomic<int64_t> cmdSubList{-1};  // id do pedido de lista de legendas (-1 = nenhum)
    std::atomic<int> cmdSubSet{-2};       // faixa pedida (-2 = nenhum pedido, -1 = desligar)
    std::atomic<int> cmdResume{0};
    std::atomic<int> cmdInputMode{-1};
    std::atomic<int> cmdGlobe{0};  // ultimo estado do globo informado pelo Pico (CMD_GLOBE)
    // Texto do item "Continuar" no navegador do Pico (vazio = sem video para continuar).
    void setResumeLabel(const std::string& l) { std::lock_guard<std::mutex> lk(openMx_); resumeLabel_ = l; }
    void sendChunks(uint8_t type, uint32_t id, const std::string& data);
    // Arquivo pedido pelo Pico (caminho real, UTF-8). Vazio = nenhum.
    std::string takeOpenRequest();

    // Pastas de midia que o Pico pode navegar (caminhos UTF-8, podem ser \\servidor\pasta).
    void setMediaRoots(const std::vector<std::string>& roots) { roots_ = roots; }
    void sendStatus(uint32_t posMs, uint32_t durMs, uint8_t flags, const std::string& name);
    // Cores das bordas (kAmbW x kAmbH RGB) + retangulo do conteudo (0..65535).
    void sendAmbient(const uint8_t* rgb, const uint16_t rect[4]);
    void submit(std::vector<uint8_t>&& au, uint32_t frameId, bool key, bool recovery, uint16_t captureMs);
    // Frame perdido de vez no Pico (-1 = nenhum).
    int64_t takeLoss() { return lostFrame_.exchange(-1); }
    // Ultimas estatisticas do Pico (valid=false se ainda nao chegaram).
    bool clientStats(proto::ClientStats& st);
    void sendSrvStats(const std::string& text);
    std::atomic<uint32_t> retransSent{0};
    // Ajustes 3D / stream feitos no Pico (true = chegou um novo desde a ultima chamada)
    bool takeCfg(proto::StreamCfg& c);
    void sendCfg(const proto::StreamCfg& c);
    bool takeVideoMode(proto::VideoMode& v);  // nova resolucao/fps pedida pelo Pico
    uint32_t splatInput(float sticks[4]);     // modo splat: analogicos atuais; retorna os botoes desde a ultima chamada
    bool pic(proto::PicCfg& p);  // ajustes de imagem atuais do Pico (false = ainda nao chegaram)

private:
    struct Item {
        std::shared_ptr<std::vector<uint8_t>> data; uint32_t id; bool key, recovery; uint16_t capMs;
        uint16_t w, h; uint8_t fmtFlags;
    };
    void sendPacket(const Item& it, int idx, bool retrans, const sockaddr_in& to);
    void handleNack(const uint8_t* payload, int len, uint32_t frameId);
    std::mutex histMx_;
    std::map<uint32_t, Item> history_;  // ultimos frames enviados (para reenvio)
    std::atomic<int64_t> lostFrame_{-1};
    std::mutex statsMx_;
    proto::ClientStats cstats_{};
    bool cstatsValid_ = false;
    void recvLoop();
    void sendLoop();
    void sendFrame(const Item& it);
    void handleList(uint32_t reqId, const std::string& path);
    bool resolvePath(const std::string& rel, std::string& real);
    std::vector<std::string> roots_;
    std::mutex openMx_;
    std::string openReq_;
    std::string resumeLabel_;
    std::atomic<uint32_t> ambSeq_{0};
    std::mutex cfgMx_;
    proto::StreamCfg cfgIn_{};
    bool cfgNew_ = false;
    proto::PicCfg pic_{};
    bool picValid_ = false;
    proto::VideoMode vmode_{};
    float splatStick_[4] = {0, 0, 0, 0};
    unsigned long long splatT_ = 0;
    uint32_t splatBtn_ = 0;
    bool vmodeNew_ = false;

    SOCKET sock_ = INVALID_SOCKET;
    sockaddr_in client_{};
    std::mutex clientMx_;
    std::atomic<bool> hasClient_{false}, idrReq_{false}, run_{false};
    std::atomic<unsigned long long> lastHelloMs_{0};

    std::deque<Item> q_;
    std::mutex qMx_;
    std::condition_variable qCv_;
    std::thread recvTh_, sendTh_;
    double linkMbps_ = 450.0;
    uint16_t streamW_ = 7680, streamH_ = 2160;
    std::atomic<bool> mono_{false};
    std::atomic<uint8_t> vflags_{0};
    std::atomic<uint32_t> audioSeq_{0};
};
