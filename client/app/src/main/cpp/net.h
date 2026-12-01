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
    bool pop(std::vector<uint8_t>& au, bool& key, int timeoutMs);
    void requestIdr();
    bool takeLoss() { return loss_.exchange(false); }
    bool mono() const { return mono_; }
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
        std::vector<uint8_t> data;
        std::vector<uint8_t> have;
        std::vector<std::vector<uint8_t>> parity;
    };
    void loop();
    void onPacket(const uint8_t* p, int n, const sockaddr_in& from);
    void tryRecover(Pending& f, int g);

    int sock_ = -1;
    std::thread th_;
    std::atomic<bool> run_{false};
    sockaddr_in server_{};
    std::atomic<bool> haveServer_{false};

    std::map<uint32_t, Pending> pend_;
    uint32_t lastDelivered_ = 0;
    bool anyDelivered_ = false;

    std::deque<std::pair<std::vector<uint8_t>, bool>> q_;
    std::mutex qMx_;
    std::condition_variable qCv_;
    std::atomic<int64_t> lastIdrMs_{0};
    std::atomic<bool> loss_{false};
    std::atomic<int> streamW_{0}, streamH_{0};
    std::atomic<bool> mono_{false};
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
    Assembler subAsm_, tracksAsm_;
};
