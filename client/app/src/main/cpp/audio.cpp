#include "audio.h"
#include <android/log.h>
#include <cstring>

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)

static constexpr int kStartMs = 40;   // comeca a tocar com 40 ms no buffer
static constexpr int kMaxMs = 150;    // acima disso descarta o excesso (evita atraso crescente)
static constexpr int kTrimToMs = 60;

bool AudioPlayer::open(int rate) {
    close();
    AAudioStreamBuilder* b = nullptr;
    if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) return false;
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
    AAudioStreamBuilder_setChannelCount(b, 2);
    AAudioStreamBuilder_setSampleRate(b, rate);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setSharingMode(b, AAUDIO_SHARING_MODE_SHARED);
    AAudioStreamBuilder_setDataCallback(b, &AudioPlayer::callback, this);
    aaudio_result_t r = AAudioStreamBuilder_openStream(b, &stream_);
    AAudioStreamBuilder_delete(b);
    if (r != AAUDIO_OK) { LOG("AAudio falhou: %d", r); stream_ = nullptr; return false; }
    AAudioStream_requestStart(stream_);
    rate_ = rate;
    LOG("Audio: %d Hz estereo", rate);
    return true;
}

void AudioPlayer::close() {
    if (stream_) {
        AAudioStream_requestStop(stream_);
        AAudioStream_close(stream_);
        stream_ = nullptr;
    }
    std::lock_guard<std::mutex> lk(mx_);
    buf_.clear();
    primed_ = false;
}

void AudioPlayer::push(const int16_t* s, int frames, int channels, int rate) {
    if (rate != rate_ || !stream_) {
        if (!open(rate)) return;
    }
    std::lock_guard<std::mutex> lk(mx_);
    for (int i = 0; i < frames; ++i) {
        buf_.push_back(s[i * channels]);
        buf_.push_back(channels > 1 ? s[i * channels + 1] : s[i * channels]);
    }
    const size_t maxS = (size_t)rate_ * kMaxMs / 1000 * 2;
    if (buf_.size() > maxS) {
        const size_t keep = (size_t)rate_ * kTrimToMs / 1000 * 2;
        buf_.erase(buf_.begin(), buf_.begin() + (buf_.size() - keep));
    }
}

aaudio_data_callback_result_t AudioPlayer::callback(AAudioStream*, void* user, void* data, int32_t frames) {
    auto* self = (AudioPlayer*)user;
    int16_t* out = (int16_t*)data;
    const size_t need = (size_t)frames * 2;
    std::lock_guard<std::mutex> lk(self->mx_);
    if (!self->primed_ && self->buf_.size() >= (size_t)self->rate_ * kStartMs / 1000 * 2) self->primed_ = true;
    if (!self->primed_ || self->buf_.size() < need) {
        memset(out, 0, need * 2);
        if (self->buf_.size() < need) self->primed_ = false;  // esvaziou: espera encher de novo
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    for (size_t i = 0; i < need; ++i) out[i] = self->buf_[i];
    self->buf_.erase(self->buf_.begin(), self->buf_.begin() + need);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}
