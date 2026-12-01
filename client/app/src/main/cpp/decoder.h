#pragma once
#include <android/native_window.h>
#include <media/NdkMediaCodec.h>
#include <atomic>
#include <thread>

class Receiver;

// Decodifica HEVC em hardware (MediaCodec) direto para a Surface do AImageReader.
class Decoder {
public:
    ~Decoder() { stop(); }
    bool start(ANativeWindow* window, Receiver* rx);
    void stop();

private:
    void run();
    bool configure(const uint8_t* csd, size_t n);
    void drain();

    ANativeWindow* win_ = nullptr;
    Receiver* rx_ = nullptr;
    AMediaCodec* codec_ = nullptr;
    std::thread th_;
    std::atomic<bool> run_{false};
    bool needKey_ = true;
};
