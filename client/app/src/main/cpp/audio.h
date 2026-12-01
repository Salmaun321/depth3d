#pragma once
#include <aaudio/AAudio.h>
#include <cstdint>
#include <deque>
#include <mutex>

// Toca o audio PCM s16 estereo recebido do PC, com um pequeno buffer contra variacao do Wi-Fi.
class AudioPlayer {
public:
    ~AudioPlayer() { close(); }
    void push(const int16_t* samples, int frames, int channels, int rate);
    void close();

private:
    static aaudio_data_callback_result_t callback(AAudioStream* s, void* user, void* data, int32_t frames);
    bool open(int rate);

    AAudioStream* stream_ = nullptr;
    int rate_ = 0;
    std::mutex mx_;
    std::deque<int16_t> buf_;  // intercalado L,R
    bool primed_ = false;
};
