#pragma once
#include <winsock2.h>
#include <ws2tcpip.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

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
    // Envia um bloco de audio PCM s16 intercalado (thread-safe).
    void sendAudio(const int16_t* samples, int frames, int channels, int rate);

    // Comandos vindos do Pico (lidos e zerados pelo laco principal).
    std::atomic<int> cmdToggle2d{0}, cmdPlayPause{0}, cmdSeek{0};
    void submit(std::vector<uint8_t>&& au, uint32_t frameId, bool key);

private:
    struct Item { std::vector<uint8_t> data; uint32_t id; bool key; };
    void recvLoop();
    void sendLoop();
    void sendFrame(const Item& it);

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
    std::atomic<uint32_t> audioSeq_{0};
};
