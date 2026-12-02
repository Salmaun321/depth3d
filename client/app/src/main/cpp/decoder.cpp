#include "decoder.h"
#include "net.h"
#include "protocol.h"
#include <android/log.h>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <vector>

static int64_t usNow() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)

// Extrai VPS/SPS/PPS (NAL 32/33/34) do access unit para usar como csd-0.
static std::vector<uint8_t> extractParamSets(const std::vector<uint8_t>& d) {
    std::vector<size_t> starts;  // posicao do primeiro byte de cada NAL
    for (size_t i = 0; i + 3 <= d.size(); ++i)
        if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) { starts.push_back(i + 3); i += 2; }
    std::vector<uint8_t> csd;
    for (size_t k = 0; k < starts.size(); ++k) {
        size_t s = starts[k];
        size_t e = (k + 1 < starts.size()) ? starts[k + 1] - 3 : d.size();
        while (e > s && d[e - 1] == 0) --e;  // remove zero extra de start code de 4 bytes
        if (s >= d.size()) continue;
        int type = (d[s] >> 1) & 0x3f;
        if (type >= 32 && type <= 34) {
            const uint8_t sc[4] = {0, 0, 0, 1};
            csd.insert(csd.end(), sc, sc + 4);
            csd.insert(csd.end(), d.begin() + s, d.begin() + e);
        }
    }
    return csd;
}

bool Decoder::start(Receiver* rx) {
    rx_ = rx;
    run_ = true;
    th_ = std::thread(&Decoder::run, this);
    return true;
}

void Decoder::stop() {
    if (!run_.exchange(false)) return;
    if (th_.joinable()) th_.join();
    if (codec_) {
        AMediaCodec_stop(codec_);
        AMediaCodec_delete(codec_);
        codec_ = nullptr;
    }
}

bool Decoder::configure(const uint8_t* csd, size_t n, int w, int h) {
    if (codec_) {  // resolucao mudou: recria tudo
        AMediaCodec_stop(codec_);
        AMediaCodec_delete(codec_);
        codec_ = nullptr;
    }
    // O leitor antigo nao e apagado para nao disputar com a thread de render (troca e rara).
    AImageReader* reader = nullptr;
    if (AImageReader_newWithUsage(w, h, AIMAGE_FORMAT_PRIVATE, AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE, 4,
                                  &reader) != AMEDIA_OK) {
        LOG("Falha ao criar AImageReader %dx%d", w, h);
        return false;
    }
    ANativeWindow* win = nullptr;
    AImageReader_getWindow(reader, &win);
    codec_ = AMediaCodec_createDecoderByType("video/hevc");
    if (!codec_) { LOG("Sem decodificador HEVC"); return false; }
    AMediaFormat* fmt = AMediaFormat_new();
    AMediaFormat_setString(fmt, AMEDIAFORMAT_KEY_MIME, "video/hevc");
    AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_WIDTH, w);
    AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_HEIGHT, h);
    AMediaFormat_setBuffer(fmt, "csd-0", csd, n);
    AMediaFormat_setInt32(fmt, "low-latency", 1);
    AMediaFormat_setInt32(fmt, "vendor.qti-ext-dec-low-latency.enable", 1);  // Qualcomm (XR2)
    AMediaFormat_setInt32(fmt, "vendor.qti-ext-dec-picture-order.enable", 1);
    AMediaFormat_setInt32(fmt, "priority", 0);
    // frames de jogo a 150+ Mbps passam de 1 MB (IDR): buffer de entrada grande para nunca cortar um frame
    AMediaFormat_setInt32(fmt, AMEDIAFORMAT_KEY_MAX_INPUT_SIZE, 6 * 1024 * 1024);
    AMediaFormat_setInt32(fmt, "operating-rate", 120);
    media_status_t st = AMediaCodec_configure(codec_, fmt, win, nullptr, 0);
    AMediaFormat_delete(fmt);
    if (st != AMEDIA_OK) {
        LOG("AMediaCodec_configure falhou: %d", st);
        AMediaCodec_delete(codec_);
        codec_ = nullptr;
        return false;
    }
    AMediaCodec_start(codec_);
    w_ = w;
    h_ = h;
    reader_ = reader;
    LOG("Decodificador HEVC %dx%d iniciado", w, h);
    return true;
}

void Decoder::drain() {
    AMediaCodecBufferInfo info;
    for (;;) {
        ssize_t ob = AMediaCodec_dequeueOutputBuffer(codec_, &info, 0);
        if (ob >= 0) {
            // latencia ponta a ponta: horario da captura no servidor -> saida do decodificador
            for (auto& p : ptsRing_)
                if (p.pts == info.presentationTimeUs && p.inUs) {
                    rx_->reportDecoded(p.capMs, (usNow() - p.inUs) / 1000.f);
                    p.inUs = 0;
                    break;
                }
            AMediaCodec_releaseOutputBuffer(codec_, ob, true);  // renderiza na Surface
        } else if (ob == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED || ob == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED) continue;
        else break;
    }
}

void Decoder::run() {
    Receiver::Frame fr;
    while (run_) {
        if (!rx_->pop(fr, 20)) {
            if (codec_) drain();
            continue;
        }
        std::vector<uint8_t>& au = fr.au;
        const bool key = fr.key;
        const int sw = rx_->streamW(), sh = rx_->streamH();
        const bool mono = rx_->mono();
        if (!codec_ || sw != w_ || sh != h_ || mono != mono_) {
            std::vector<uint8_t> csd = extractParamSets(au);
            if (csd.empty() || !key || sw <= 0 || sh <= 0) { rx_->requestIdr(); continue; }
            if (!configure(csd.data(), csd.size(), sw, sh)) continue;
            mono_ = mono;
            needKey_ = true;
        }
        // Depois de uma perda, congela no ultimo frame bom ate chegar um frame de recuperacao
        // (que so referencia frames validos) ou um IDR.
        if (rx_->takeLoss() && !needKey_) { needKey_ = true; freezeStartUs_ = usNow(); }
        if (needKey_) {
            if (!key && !fr.recovery) {
                if (freezeStartUs_ && usNow() - freezeStartUs_ > 400000) rx_->requestIdr();  // recuperacao nao veio
                drain();
                continue;
            }
            needKey_ = false;
            if (freezeStartUs_) { rx_->reportFreeze((uint32_t)((usNow() - freezeStartUs_) / 1000)); freezeStartUs_ = 0; }
        }
        // Decodificador ocupado (frames pesados): espera um pouco mais, devolvendo frames prontos enquanto isso,
        // em vez de tratar como perda (que pedia um IDR e derrubava a qualidade).
        ssize_t ib = -1;
        for (int tries = 0; tries < 8 && ib < 0 && run_; ++tries) {
            ib = AMediaCodec_dequeueInputBuffer(codec_, 10000);
            if (ib < 0) drain();
        }
        if (ib >= 0) {
            size_t cap = 0;
            uint8_t* p = AMediaCodec_getInputBuffer(codec_, ib, &cap);
            size_t n = std::min(cap, au.size());
            if (n < au.size()) {
                LOG("Buffer de entrada pequeno (%zu < %zu): frame descartado", cap, au.size());
                AMediaCodec_queueInputBuffer(codec_, ib, 0, 0, pts_, 0);
                needKey_ = true;
                freezeStartUs_ = usNow();
                rx_->requestIdr();
                drain();
                continue;
            }
            memcpy(p, au.data(), n);
            pts_ += 16666;
            ptsRing_[(pts_ / 16666) % 16] = {pts_, fr.capMs, usNow()};
            AMediaCodec_queueInputBuffer(codec_, ib, 0, n, pts_, 0);
        } else {
            needKey_ = true;
            freezeStartUs_ = usNow();
            rx_->requestIdr();
        }
        drain();
    }
}
