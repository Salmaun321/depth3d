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

// Extrai os parameter sets do access unit: HEVC = VPS/SPS/PPS (NAL 32/33/34) juntos em csd-0;
// H.264 = SPS (7) em csd-0 e PPS (8) em csd-1.
static std::vector<uint8_t> extractParamSets(const std::vector<uint8_t>& d, bool h264 = false,
                                             std::vector<uint8_t>* pps = nullptr) {
    std::vector<size_t> starts;  // posicao do primeiro byte de cada NAL
    for (size_t i = 0; i + 3 <= d.size(); ++i)
        if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) { starts.push_back(i + 3); i += 2; }
    std::vector<uint8_t> csd;
    for (size_t k = 0; k < starts.size(); ++k) {
        size_t s = starts[k];
        size_t e = (k + 1 < starts.size()) ? starts[k + 1] - 3 : d.size();
        while (e > s && d[e - 1] == 0) --e;  // remove zero extra de start code de 4 bytes
        if (s >= d.size()) continue;
        const uint8_t sc[4] = {0, 0, 0, 1};
        if (h264) {
            const int type = d[s] & 0x1f;
            std::vector<uint8_t>* dst = type == 7 ? &csd : (type == 8 ? pps : nullptr);
            if (dst && (dst != &csd || csd.empty()) && (dst != pps || pps->empty())) {
                dst->insert(dst->end(), sc, sc + 4);
                dst->insert(dst->end(), d.begin() + s, d.begin() + e);
            }
            continue;
        }
        int type = (d[s] >> 1) & 0x3f;
        if (type >= 32 && type <= 34) {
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

bool Decoder::configure(const uint8_t* csd, size_t n, const uint8_t* csd1, size_t n1, int w, int h, uint8_t fmt) {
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
    const bool h264 = (fmt & proto::FLAG_H264) != 0;
    const bool file = (fmt & proto::FLAG_FILE) != 0;
    const char* mime = h264 ? "video/avc" : "video/hevc";
    codec_ = AMediaCodec_createDecoderByType(mime);
    if (!codec_) { LOG("Sem decodificador %s", mime); return false; }
    AMediaFormat* mf = AMediaFormat_new();
    AMediaFormat_setString(mf, AMEDIAFORMAT_KEY_MIME, mime);
    AMediaFormat_setInt32(mf, AMEDIAFORMAT_KEY_WIDTH, w);
    AMediaFormat_setInt32(mf, AMEDIAFORMAT_KEY_HEIGHT, h);
    AMediaFormat_setBuffer(mf, "csd-0", csd, n);
    if (csd1 && n1) AMediaFormat_setBuffer(mf, "csd-1", csd1, n1);
    if (!file) {
        // stream do NVENC (sem B-frames): saida na ordem de decodificacao, sem esperar
        AMediaFormat_setInt32(mf, "low-latency", 1);
        AMediaFormat_setInt32(mf, "vendor.qti-ext-dec-low-latency.enable", 1);  // Qualcomm (XR2)
        AMediaFormat_setInt32(mf, "vendor.qti-ext-dec-picture-order.enable", 1);
    }
    AMediaFormat_setInt32(mf, "priority", 0);
    // frames de jogo a 150+ Mbps (e IDRs de arquivos UHD) passam de 1 MB: buffer de entrada grande
    AMediaFormat_setInt32(mf, AMEDIAFORMAT_KEY_MAX_INPUT_SIZE, 10 * 1024 * 1024);
    AMediaFormat_setInt32(mf, "operating-rate", 120);
    media_status_t st = AMediaCodec_configure(codec_, mf, win, nullptr, 0);
    AMediaFormat_delete(mf);
    if (st != AMEDIA_OK) {
        LOG("AMediaCodec_configure falhou: %d", st);
        AMediaCodec_delete(codec_);
        codec_ = nullptr;
        return false;
    }
    AMediaCodec_start(codec_);
    w_ = w;
    h_ = h;
    fmt_ = fmt;
    reader_ = reader;
    LOG("Decodificador %s %dx%d iniciado%s", h264 ? "H.264" : "HEVC", w, h, file ? " (video original do arquivo)" : "");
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
        const int sw = fr.w ? fr.w : rx_->streamW(), sh = fr.h ? fr.h : rx_->streamH();
        const uint8_t fmt = fr.w ? fr.fmt : rx_->format();
        const bool mono = (fmt & proto::FLAG_MONO) != 0;
        if (!codec_ || sw != w_ || sh != h_ || mono != mono_ || fmt != fmt_) {
            const bool h264 = (fmt & proto::FLAG_H264) != 0;
            std::vector<uint8_t> pps;
            std::vector<uint8_t> csd = extractParamSets(au, h264, &pps);
            if (csd.empty() || (h264 && pps.empty()) || !key || sw <= 0 || sh <= 0) { rx_->requestIdr(); continue; }
            if (!configure(csd.data(), csd.size(), pps.data(), pps.size(), sw, sh, fmt)) continue;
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
