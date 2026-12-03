#pragma once
#include <netinet/in.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "audio.h"
#include "protocol.h"

// Recebe os pacotes UDP, remonta os frames HEVC e recupera perdas com a paridade XOR.
class Receiver {
public:
    ~Receiver() { stop(); }
    bool start();
    void stop();
    bool pop(std::vector<uint8_t>& au, bool& key, uint16_t& capMs, int timeoutMs);
    // Relogio do PC estimado pelo ping (ms); false enquanto nao ha medida.
    bool serverMs(uint32_t& out) const;
    int rttMs() const { return rtt_; }
    int framesReceived() { return framesRx_.exchange(0); }
    void requestIdr();
    bool takeLoss() { return loss_.exchange(false); }
    bool mono() const { return mono_; }
    void sendCommand(uint16_t cmd, int32_t arg = 0, const void* payload = nullptr, int len = 0);
    bool connected() const { return haveServer_; }

    // Dados auxiliares do servidor (cada um com numero de sequencia; 0 = nada recebido ainda).
    uint32_t ambient(std::vector<uint8_t>& out);    // AmbientHdr + RGB
    uint32_t listing(std::string& out);
    uint32_t subTracks(std::string& out);
    uint32_t status(proto::StatusMsg& out);
    int streamW() const { return streamW_; }
    int streamH() const { return streamH_; }

private:
    struct Pending {
        uint32_t bytes = 0;
        int dataCount = 0;
        bool key = false;
        uint16_t capMs = 0;
        int got = 0;
        std::vector<uint8_t> data;
        std::vector<uint8_t> have;
        std::vector<std::vector<uint8_t>> parity;
    };
    void loop();
    void onPacket(const uint8_t* p, int n, const sockaddr_in& from);
    void tryRecover(Pending& f, int g);
    struct Chunked {  // montagem de dados em fatias
        uint32_t seq = 0;
        int count = 0, got = 0;
        std::vector<uint8_t> data, have;
        std::vector<uint8_t> done;
        uint32_t doneSeq = 0;
    };
    void onChunk(Chunked& c, const proto::Header& h, const uint8_t* payload);
    std::mutex auxMx_;
    Chunked amb_, list_, subs_;
    proto::StatusMsg status_{};
    uint32_t statusSeq_ = 0;

    int sock_ = -1;
    std::thread th_;
    std::atomic<bool> run_{false};
    sockaddr_in server_{};
    std::atomic<bool> haveServer_{false};

    std::map<uint32_t, Pending> pend_;
    uint32_t lastDelivered_ = 0;
    bool anyDelivered_ = false;

    struct Au { std::vector<uint8_t> data; bool key; uint16_t capMs; };
    std::deque<Au> q_;
    std::atomic<int64_t> offset_{0};   // relogio do PC - relogio do Pico (ms)
    std::atomic<int> rtt_{-1};
    std::atomic<int> framesRx_{0};
    int64_t bestRttT_ = 0;
    int bestRtt_ = 1 << 30;
    std::mutex qMx_;
    std::condition_variable qCv_;
    std::atomic<int64_t> lastIdrMs_{0};
    std::atomic<bool> loss_{false};
    std::atomic<int> streamW_{0}, streamH_{0};
    std::atomic<bool> mono_{false};
    AudioPlayer audio_;
};
