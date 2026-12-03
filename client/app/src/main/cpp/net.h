#pragma once
#include <netinet/in.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <string>
#include <vector>
#include "audio.h"
#include "protocol.h"

// Recebe os pacotes UDP, remonta os frames HEVC e recupera perdas com a paridade XOR.
class Receiver {
public:
    ~Receiver() { stop(); }
    bool start();
    void stop();
    struct Frame {
        std::vector<uint8_t> au; bool key = false, recovery = false; uint16_t capMs = 0;
        uint16_t w = 0, h = 0; uint8_t fmt = 0;  // tamanho e formato do stream deste frame
    };
    bool pop(Frame& f, int timeoutMs);
    // Medicoes vindas de outras threads (decodificador, Wi-Fi)
    void reportDecoded(uint16_t capMs, float decodeMs);
    void reportFreeze(uint32_t ms) { freezeMs_ += ms; }
    void setWifi(int linkMbps, int rssi, int freqMHz) { wifiLink_ = linkMbps; wifiRssi_ = rssi; wifiFreq_ = freqMHz; }
    // Ultimo resumo (para a sobreposicao de estatisticas no Pico)
    proto::ClientStats lastStats();
    std::string serverStats();
    void requestIdr();
    bool takeLoss() { return loss_.exchange(false); }
    bool mono() const { return mono_; }
    int reconnects() const { return reconnects_; }  // aumenta a cada reconexao/reinicio do servidor
    uint8_t format() const { return fmt_; }  // FLAG_MONO | FLAG_H264 | FLAG_OU | FLAG_FILE | FLAG_HALF do stream atual
    // Ajustes 3D/stream atuais do servidor (false = ainda nao chegaram). seq muda a cada pacote.
    bool cfg(proto::StreamCfg& c, uint32_t& seq);
    // Nova tela do outpaint (IA) desde a ultima chamada? rgb side*side*3, rect = conteudo dentro dela.
    bool takeOutpaint(std::vector<uint8_t>& rgb, float rect[4], int& side);
    void sendCommand(uint16_t cmd, int32_t arg = 0, const std::string& payload = std::string());

    struct Status { bool valid = false; uint32_t posMs = 0, durMs = 0; uint8_t flags = 0; std::string name; uint32_t seq = 0; };
    Status status();
    // Nova imagem ambiente desde a ultima chamada? (rgb kAmbW*kAmbH*3, rect 0..65535)
    bool takeAmbient(std::vector<uint8_t>& rgb, uint16_t rect[4]);
    // Listagem de pasta completa recebida?
    bool takeListing(uint32_t& id, std::string& text);
    bool takeSubtitle(uint32_t& id, std::string& blob);
    bool takeSubTracks(uint32_t& id, std::string& text);
    int streamW() const { return streamW_; }
    int streamH() const { return streamH_; }

private:
    struct Pending {
        uint32_t bytes = 0;
        int dataCount = 0;
        bool key = false;
        int got = 0;
        bool recovery = false;
        uint16_t capMs = 0, w = 0, h = 0;
        uint8_t fmt = 0;
        int64_t firstUs = 0, lastUs = 0, nackUs = 0;
        int nacks = 0;
        std::vector<uint8_t> data;
        std::vector<uint8_t> have;
        std::vector<std::vector<uint8_t>> parity;
    };
    void loop();
    void onPacket(const uint8_t* p, int n, const sockaddr_in& from);
    void tryRecover(Pending& f, int g);
    void service();
    void deliver(uint32_t id, Pending& f);
    void declareLost(uint32_t id);
    void sendNack(uint32_t id, Pending& f);
    void sendPing();
    void sendStats();
    // estatisticas (thread de rede, exceto as atomicas)
    uint32_t stRxPkts_ = 0, stRxBytes_ = 0, stLost_ = 0, stFec_ = 0, stNack_ = 0, stRetrans_ = 0, stOk_ = 0, stLostFrames_ = 0;
    std::atomic<uint32_t> freezeMs_{0};
    std::atomic<int> wifiLink_{0}, wifiRssi_{0}, wifiFreq_{0};
    std::atomic<float> latencyMs_{0}, decodeMs_{0};
    float rttMs_ = 0, jitterMs_ = 0;
    double offsetMs_ = 0;  // relogio do servidor - relogio do Pico
    bool offsetValid_ = false;
    double bestRtt_ = 1e9;
    int64_t lastPingUs_ = 0, lastStatsUs_ = 0, lastTransit_ = 0;
    bool haveTransit_ = false;
    proto::ClientStats last_{};
    std::string srvText_;

    int sock_ = -1;
    std::thread th_;
    std::atomic<bool> run_{false};
    sockaddr_in server_{};
    std::atomic<bool> haveServer_{false};
    int64_t lastSrvRxUs_ = 0;
    bool waitKey_ = false;
    std::atomic<int> reconnects_{0};
    void resetStream(const char* why);

    std::map<uint32_t, Pending> pend_;
    uint32_t lastDelivered_ = 0;
    bool anyDelivered_ = false;

    std::deque<Frame> q_;
    std::mutex qMx_;
    std::condition_variable qCv_;
    std::atomic<int64_t> lastIdrMs_{0};
    std::atomic<bool> loss_{false};
    std::atomic<int> streamW_{0}, streamH_{0};
    std::atomic<bool> mono_{false};
    std::atomic<uint8_t> fmt_{0};
    proto::StreamCfg cfg_{};
    bool cfgValid_ = false;
    uint32_t cfgSeq_ = 0;
    AudioPlayer audio_;
    void onAmbient(const proto::Header& h, const uint8_t* payload);
    void onList(const proto::Header& h, const uint8_t* payload);
    std::mutex infoMx_;
    Status status_;
    uint32_t ambSeq_ = 0, ambMask_ = 0;
    std::vector<uint8_t> ambBuf_ = std::vector<uint8_t>(proto::kAmbW * proto::kAmbH * 3), ambReady_;
    uint16_t ambRect_[4] = {0, 0, 65535, 65535}, ambReadyRect_[4] = {};
    bool ambNew_ = false;
    uint32_t listId_ = 0xffffffff;
    std::vector<std::string> listParts_;
    int listGot_ = 0;
    bool listNew_ = false;
    uint32_t listReadyId_ = 0;
    std::string listReady_;
    // Montagem generica de mensagens em fatias (legenda, faixas)
    struct Assembler {
        uint32_t id = 0xffffffff;
        std::vector<std::string> parts;
        std::vector<bool> have;
        int got = 0;
        bool ready = false;
        uint32_t readyId = 0;
        std::string out;
        void add(const proto::Header& h, const uint8_t* payload);
    };
    Assembler subAsm_, tracksAsm_, srvAsm_, opAsm_;
};
