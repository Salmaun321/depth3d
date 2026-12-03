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

#include "protocol.h"

// Servidor UDP: descobre o Pico pelo HELLO dele, envia frames fatiados com
// paridade XOR (FEC) e espalha o envio para nao estourar o Wi-Fi.
// Pacotes auxiliares (ambiente, listagens) sao intercalados entre os grupos de video, nunca em rajada.
// Relogio do PC em ms (QueryPerformanceCounter), usado nos carimbos de captura e no ping.
inline uint32_t nowMs32() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (uint32_t)(t.QuadPart * 1000 / f.QuadPart);
}

class UdpServer {
public:
    ~UdpServer() { stop(); }
    bool start(uint16_t port, double linkMbps);
    void stop();
    bool hasClient() const { return hasClient_; }
    bool takeIdrRequest() { return idrReq_.exchange(false); }
    int takeIdrCount() { return idrCount_.exchange(0); }  // pedidos de keyframe do Pico (perdas)
    void requestIdr() { idrReq_ = true; }
    // Envia um bloco de audio PCM s16 intercalado (thread-safe).
    void sendAudio(const int16_t* samples, int frames, int channels, int rate);
    void sendStatus(const proto::StatusMsg& st);
    // Dados em fatias, intercalados com o video (thread-safe).
    void sendChunked(uint8_t type, const void* data, size_t bytes);

    struct Cmd { uint16_t id; int32_t arg; std::string payload; };
    // Comandos vindos do Pico (lidos pelo laco principal).
    bool popCmd(Cmd& c);
    bool takePic(proto::PicCfg& p);

    void submit(std::vector<uint8_t>&& au, uint32_t frameId, bool key, int w, int h, bool mono, uint16_t capMs);

private:
    struct Item { std::vector<uint8_t> data; uint32_t id; bool key; uint16_t w, h; bool mono; uint16_t capMs; };
    void recvLoop();
    void sendLoop();
    void sendFrame(const Item& it);
    bool sendAux(int maxPkts);
    bool clientAddr(sockaddr_in& to);

    SOCKET sock_ = INVALID_SOCKET;
    sockaddr_in client_{};
    std::mutex clientMx_;
    std::atomic<bool> hasClient_{false}, idrReq_{false}, run_{false};
    std::atomic<unsigned long long> lastHelloMs_{0};
    std::atomic<int> idrCount_{0};

    std::deque<Item> q_;
    std::mutex qMx_;
    std::condition_variable qCv_;
    std::thread recvTh_, sendTh_;
    double linkMbps_ = 450.0;
    std::atomic<uint32_t> audioSeq_{0};

    std::deque<std::vector<uint8_t>> aux_;  // pacotes prontos
    std::mutex auxMx_;
    uint32_t chunkSeq_ = 0;

    std::deque<Cmd> cmds_;
    std::mutex cmdMx_;
    proto::PicCfg pic_{};
    bool picNew_ = false;
};
