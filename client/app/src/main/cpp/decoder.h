#pragma once
#include <android/native_window.h>
#include <media/NdkMediaCodec.h>
#include <media/NdkImageReader.h>
#include <atomic>
#include <thread>

class Receiver;

// Decodifica HEVC em hardware (MediaCodec) direto para a Surface do AImageReader.
class Decoder {
public:
    ~Decoder() { stop(); }
    bool start(Receiver* rx);
    // Leitor atual dos frames decodificados (troca quando a resolucao do stream muda).
    AImageReader* reader() const { return reader_.load(); }
    int width() const { return w_; }
    int height() const { return h_; }
    bool mono() const { return mono_; }
    void stop();

private:
    void run();
    bool configure(const uint8_t* csd, size_t n, int w, int h);
    void drain();

    std::atomic<AImageReader*> reader_{nullptr};
    std::atomic<int> w_{0}, h_{0};
    std::atomic<bool> mono_{false};
    Receiver* rx_ = nullptr;
    AMediaCodec* codec_ = nullptr;
    std::thread th_;
    std::atomic<bool> run_{false};
    bool needKey_ = true;
    int64_t freezeStartUs_ = 0;
    int64_t pts_ = 0;
    struct PtsInfo { int64_t pts; uint16_t capMs; int64_t inUs; };
    PtsInfo ptsRing_[16] = {};
};
