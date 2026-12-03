#pragma once
#include <atomic>
#include <thread>

class UdpServer;

// Captura o som que esta tocando no Windows (WASAPI loopback) e envia ao Pico como PCM s16 estereo.
class AudioLoopback {
public:
    ~AudioLoopback() { stop(); }
    void start(UdpServer* net);
    void stop();
    bool running() const { return run_; }

private:
    void run();
    UdpServer* net_ = nullptr;
    std::thread th_;
    std::atomic<bool> run_{false};
};
