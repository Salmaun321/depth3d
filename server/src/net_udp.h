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
};
