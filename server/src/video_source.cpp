#include "video_source.h"
#include "kernels.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstring>

const char* layoutName(SrcLayout l) {
    switch (l) {
        case SrcLayout::SBS: return "3D lado a lado (SBS)";
        case SrcLayout::HalfSBS: return "3D lado a lado comprimido (Half-SBS)";
        case SrcLayout::OU: return "3D em cima/embaixo (OU)";
        case SrcLayout::HalfOU: return "3D em cima/embaixo comprimido (Half-OU)";
        default: return "2D (convertido para 3D)";
    }
}

// Detecta o formato 3D pelo nome do arquivo (tokens como SBS, HSBS, OU, TAB) e pela proporcao.
static SrcLayout detectLayout(const std::string& path, int w, int h) {
    std::string name = path.substr(path.find_last_of("/\\") + 1);
    std::vector<std::string> tok;
    std::string cur;
    for (char ch : name) {
        if (isalnum((unsigned char)ch)) cur += (char)toupper((unsigned char)ch);
        else { if (!cur.empty()) tok.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) tok.push_back(cur);
    auto has = [&](std::initializer_list<const char*> l) {
        for (auto& t : tok) for (const char* s : l) if (t == s) return true;
        return false;
    };
    const float ar = (float)w / h;
    if (has({"HSBS", "HALFSBS"})) return SrcLayout::HalfSBS;
    if (has({"HOU", "HTB", "HTAB", "HALFOU"})) return SrcLayout::HalfOU;
    if (has({"SBS", "LR"})) return ar > 2.5f ? SrcLayout::SBS : SrcLayout::HalfSBS;
    if (has({"OU", "TB", "TAB"})) return ar < 1.2f ? SrcLayout::OU : SrcLayout::HalfOU;
    if (ar > 3.0f) return SrcLayout::SBS;  // ex.: 3840x1080 sem nome
    return SrcLayout::Mono2D;
}

static AVPixelFormat pickFormat(AVCodecContext*, const AVPixelFormat* fmts) {
    for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p)
        if (*p == AV_PIX_FMT_CUDA) return *p;
    return fmts[0];
}

bool VideoSource::open(const std::string& path, CUcontext ctx, int eyeW, int eyeH, const std::string& layoutOpt) {
    path_ = path;
    eyeW_ = eyeW;
    av_log_set_level(AV_LOG_ERROR);  // avisos de analise (ex.: PGS "unspecified size") sao normais
    eyeH_ = eyeH;
    if (avformat_open_input(&fmt_, path.c_str(), nullptr, nullptr) < 0) {
        printf("Nao consegui abrir o video: %s\n", path.c_str());
        return false;
    }
    avformat_find_stream_info(fmt_, nullptr);

    const AVCodec* vc = nullptr;
    vidx_ = av_find_best_stream(fmt_, AVMEDIA_TYPE_VIDEO, -1, -1, &vc, 0);
    if (vidx_ < 0) { printf("O arquivo nao tem video.\n"); return false; }
    AVStream* vs = fmt_->streams[vidx_];
    vdec_ = avcodec_alloc_context3(vc);
    avcodec_parameters_to_context(vdec_, vs->codecpar);

    // NVDEC no mesmo contexto CUDA do resto do pipeline (sem copias pela CPU).
    hwdev_ = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    auto* hw = (AVHWDeviceContext*)hwdev_->data;
    ((AVCUDADeviceContext*)hw->hwctx)->cuda_ctx = ctx;
    if (av_hwdevice_ctx_init(hwdev_) == 0) {
        vdec_->hw_device_ctx = av_buffer_ref(hwdev_);
        vdec_->get_format = pickFormat;
    }
    vdec_->thread_count = 0;
    if (avcodec_open2(vdec_, vc, nullptr) < 0) { printf("Falha ao abrir o decodificador de video.\n"); return false; }

    vtb_ = av_q2d(vs->time_base);
    AVRational fr = av_guess_frame_rate(fmt_, vs, nullptr);
    fps_ = fr.num > 0 && fr.den > 0 ? av_q2d(fr) : 30.0;
    duration_ = fmt_->duration > 0 ? fmt_->duration / (double)AV_TIME_BASE : 0.0;

    // Formato 3D
    if (layoutOpt == "2d") layout_ = SrcLayout::Mono2D;
    else if (layoutOpt == "sbs") layout_ = SrcLayout::SBS;
    else if (layoutOpt == "hsbs") layout_ = SrcLayout::HalfSBS;
    else if (layoutOpt == "ou") layout_ = SrcLayout::OU;
    else if (layoutOpt == "hou") layout_ = SrcLayout::HalfOU;
    else layout_ = detectLayout(path, vdec_->width, vdec_->height);

    // Audio
    const AVCodec* ac = nullptr;
    aidx_ = av_find_best_stream(fmt_, AVMEDIA_TYPE_AUDIO, -1, vidx_, &ac, 0);
    if (aidx_ >= 0) {
        adec_ = avcodec_alloc_context3(ac);
        avcodec_parameters_to_context(adec_, fmt_->streams[aidx_]->codecpar);
        if (avcodec_open2(adec_, ac, nullptr) < 0) {
            avcodec_free_context(&adec_);
        } else {
            atb_ = av_q2d(fmt_->streams[aidx_]->time_base);
            AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
            if (swr_alloc_set_opts2(&swr_, &stereo, AV_SAMPLE_FMT_S16, kAudioRate, &adec_->ch_layout,
                                    adec_->sample_fmt, adec_->sample_rate, 0, nullptr) < 0 ||
                swr_init(swr_) < 0) {
                avcodec_free_context(&adec_);
            }
        }
    }

    // Canvases (um por olho)
    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    for (int i = 0; i < 2; ++i) {
        cudaMallocArray(&canvas_[i], &cd, eyeW, eyeH, cudaArraySurfaceLoadStore);
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = canvas_[i];
        cudaCreateSurfaceObject(&surf_[i], &rd);
        cudaTextureDesc td{};
        td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear;
        td.readMode = cudaReadModeNormalizedFloat;
        td.normalizedCoords = 1;
        cudaCreateTextureObject(&tex_[i], &rd, &td, nullptr);
    }

    // HDR (PQ / HLG) -> SDR automatico na conversao de cor
    const AVColorTransferCharacteristic trc = vs->codecpar->color_trc;
    transfer_ = trc == AVCOL_TRC_SMPTE2084 ? 1 : (trc == AVCOL_TRC_ARIB_STD_B67 ? 2 : 0);

    // Legendas: faixas do arquivo + arquivos .srt/.ass/.ssa com o mesmo nome na pasta
    for (unsigned i = 0; i < fmt_->nb_streams; ++i) {
        AVStream* st = fmt_->streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_SUBTITLE) continue;
        const AVCodecDescriptor* cd = avcodec_descriptor_get(st->codecpar->codec_id);
        if (!cd || !(cd->props & (AV_CODEC_PROP_TEXT_SUB | AV_CODEC_PROP_BITMAP_SUB))) continue;
        AVDictionaryEntry* lang = av_dict_get(st->metadata, "language", nullptr, 0);
        AVDictionaryEntry* title = av_dict_get(st->metadata, "title", nullptr, 0);
        std::string name = lang ? lang->value : "faixa";
        if (title) name += std::string(" - ") + title->value;
        name += std::string(" (") + (cd->props & AV_CODEC_PROP_BITMAP_SUB ? "imagem" : "texto") + ")";
        if (st->disposition & AV_DISPOSITION_FORCED) name += " [forcada]";
        subTracks_.push_back({name, (int)i, ""});
    }
    try {
        namespace fs = std::filesystem;
        fs::path vp = fs::u8path(path);
        const std::string stem = vp.stem().u8string();
        for (auto& e : fs::directory_iterator(vp.parent_path())) {
            if (!e.is_regular_file()) continue;
            std::string ext = e.path().extension().u8string();
            for (auto& ch : ext) ch = (char)tolower((unsigned char)ch);
            if (ext != ".srt" && ext != ".ass" && ext != ".ssa") continue;
            std::string fn = e.path().filename().u8string();
            if (fn.compare(0, stem.size(), stem) != 0) continue;
            subTracks_.push_back({"Arquivo: " + fn, -1, e.path().u8string()});
        }
    } catch (...) {
    }
    for (int i = 0; i < (int)subTracks_.size(); ++i)
        if (subTracks_[i].stream < 0) { setSubTrack(i); break; }  // externa: liga sozinha

    frame_ = av_frame_alloc();
    aframe_ = av_frame_alloc();
    pkt_ = av_packet_alloc();
    printf("Video: %dx%d @ %.3f fps, %s, decodificacao %s, audio %s%s, %d legenda(s)\n", vdec_->width,
           vdec_->height, fps_, layoutName(layout_), vdec_->hw_device_ctx ? "NVDEC (GPU)" : "software",
           adec_ ? "sim" : "nao", transfer_ == 1 ? ", HDR10 -> SDR" : (transfer_ == 2 ? ", HLG -> SDR" : ""),
           (int)subTracks_.size());
    return true;
}

VideoSource::Result VideoSource::next(double& pts, cudaStream_t s) {
    for (;;) {
        int r = avcodec_receive_frame(vdec_, frame_);
        if (r == 0) {
            int64_t ts = frame_->best_effort_timestamp != AV_NOPTS_VALUE ? frame_->best_effort_timestamp : frame_->pts;
            pts = ts != AV_NOPTS_VALUE ? ts * vtb_ : 0.0;
            bool ok = convertVideo(frame_, s);
            av_frame_unref(frame_);
            if (ok) return Frame;
            continue;
        }
        if (r == AVERROR_EOF) return End;
        if (r != AVERROR(EAGAIN)) return Error;

        // precisa de mais dados
        if (eofSent_) return End;
        int rr = av_read_frame(fmt_, pkt_);
        if (rr < 0) {
            avcodec_send_packet(vdec_, nullptr);  // drena o decodificador
            eofSent_ = true;
            continue;
        }
        if (pkt_->stream_index == vidx_) avcodec_send_packet(vdec_, pkt_);
        else if (pkt_->stream_index == aidx_ && adec_) decodeAudio(pkt_);
        else if (pkt_->stream_index == sidx_ && sdec_) decodeSub(pkt_, subEmb_);
        av_packet_unref(pkt_);
    }
}

bool VideoSource::convertVideo(AVFrame* f, cudaStream_t s) {
    const int w = f->width, h = f->height;
    const uint8_t *y, *uv;
    size_t py, puv;
    bool p010 = false;

    if (f->format == AV_PIX_FMT_CUDA) {
        auto* fc = (AVHWFramesContext*)f->hw_frames_ctx->data;
        p010 = fc->sw_format == AV_PIX_FMT_P010 || fc->sw_format == AV_PIX_FMT_P016;
        if (fc->sw_format != AV_PIX_FMT_NV12 && !p010) {
            printf("Formato de GPU nao suportado (%d)\n", (int)fc->sw_format);
            return false;
        }
        y = f->data[0]; uv = f->data[1];
        py = f->linesize[0]; puv = f->linesize[1];
    } else {
        // software: converte para NV12 na CPU e envia para a GPU
        if (w != swW_ || h != swH_) {
            cudaFree(swY_); cudaFree(swUV_);
            cudaMallocPitch(&swY_, &swPitch_, w, h);
            size_t p2;
            cudaMallocPitch(&swUV_, &p2, w, h / 2);
            hostNv12_.resize((size_t)w * h * 3 / 2);
            swW_ = w; swH_ = h;
        }
        sws_ = sws_getCachedContext(sws_, w, h, (AVPixelFormat)f->format, w, h, AV_PIX_FMT_NV12,
                                    SWS_BILINEAR, nullptr, nullptr, nullptr);
        uint8_t* dst[2] = {hostNv12_.data(), hostNv12_.data() + (size_t)w * h};
        int dstStride[2] = {w, w};
        sws_scale(sws_, f->data, f->linesize, 0, h, dst, dstStride);
        cudaMemcpy2DAsync(swY_, swPitch_, dst[0], w, w, h, cudaMemcpyHostToDevice, s);
        cudaMemcpy2DAsync(swUV_, swPitch_, dst[1], w, w, h / 2, cudaMemcpyHostToDevice, s);
        y = swY_; uv = swUV_;
        py = puv = swPitch_;
    }

    const float sar = (f->sample_aspect_ratio.num > 0 && f->sample_aspect_ratio.den > 0)
                          ? (float)av_q2d(f->sample_aspect_ratio) : 1.f;
    int matrix;
    if (f->colorspace == AVCOL_SPC_BT2020_NCL || f->colorspace == AVCOL_SPC_BT2020_CL) matrix = 2;
    else if (f->colorspace == AVCOL_SPC_BT709) matrix = 1;
    else if (f->colorspace == AVCOL_SPC_UNSPECIFIED) matrix = transfer_ ? 2 : (h >= 720 ? 1 : 0);
    else matrix = 0;
    int transfer = f->color_trc == AVCOL_TRC_SMPTE2084 ? 1 : (f->color_trc == AVCOL_TRC_ARIB_STD_B67 ? 2 : 0);
    if (f->color_trc == AVCOL_TRC_UNSPECIFIED) transfer = transfer_;
    matrix_ = matrix;

    auto region = [&](int i, int x0, int y0, int rw, int rh, float aspect) {
        launchYuvToCanvas(y, py, uv, puv, p010, x0, y0, rw, rh, aspect, matrix, transfer, 1000.f, surf_[i], eyeW_,
                          eyeH_, s);
        if (i == 0) {  // mesmo calculo do kernel: onde a imagem fica no canvas
            float dw = (float)eyeW_, dh = (float)eyeH_;
            if (aspect > (float)eyeW_ / eyeH_) dh = eyeW_ / aspect; else dw = eyeH_ * aspect;
            vrect_ = make_float4((eyeW_ - dw) * 0.5f / eyeW_, (eyeH_ - dh) * 0.5f / eyeH_,
                                 (eyeW_ + dw) * 0.5f / eyeW_, (eyeH_ + dh) * 0.5f / eyeH_);
        }
    };
    switch (layout_) {
        case SrcLayout::Mono2D: region(0, 0, 0, w, h, sar * w / h); break;
        case SrcLayout::SBS:
            region(0, 0, 0, w / 2, h, sar * (w / 2) / h);
            region(1, w / 2, 0, w / 2, h, sar * (w / 2) / h);
            break;
        case SrcLayout::HalfSBS:
            region(0, 0, 0, w / 2, h, sar * w / h);
            region(1, w / 2, 0, w / 2, h, sar * w / h);
            break;
        case SrcLayout::OU:
            region(0, 0, 0, w, h / 2, sar * w / (h / 2));
            region(1, 0, h / 2, w, h / 2, sar * w / (h / 2));
            break;
        case SrcLayout::HalfOU:
            region(0, 0, 0, w, h / 2, sar * w / h);
            region(1, 0, h / 2, w, h / 2, sar * w / h);
            break;
    }
    return true;
}

void VideoSource::decodeAudio(AVPacket* pkt) {
    if (avcodec_send_packet(adec_, pkt) < 0) return;
    while (avcodec_receive_frame(adec_, aframe_) == 0) {
        int64_t ts = aframe_->best_effort_timestamp != AV_NOPTS_VALUE ? aframe_->best_effort_timestamp : aframe_->pts;
        double pts = ts != AV_NOPTS_VALUE ? ts * atb_ : aaccPts_;
        int maxOut = swr_get_out_samples(swr_, aframe_->nb_samples);
        std::vector<int16_t> out((size_t)maxOut * 2 + 16);
        uint8_t* o = (uint8_t*)out.data();
        int n = swr_convert(swr_, &o, maxOut, (const uint8_t**)aframe_->extended_data, aframe_->nb_samples);
        if (n > 0) pushAudioSamples(out.data(), n, pts);
        av_frame_unref(aframe_);
    }
}

void VideoSource::pushAudioSamples(const int16_t* data, int frames, double pts) {
    if (aacc_.empty()) aaccPts_ = pts;
    aacc_.insert(aacc_.end(), data, data + (size_t)frames * 2);
    while ((int)aacc_.size() >= kChunkFrames * 2) {
        AudioChunk c;
        c.pts = aaccPts_;
        c.samples.assign(aacc_.begin(), aacc_.begin() + kChunkFrames * 2);
        aacc_.erase(aacc_.begin(), aacc_.begin() + kChunkFrames * 2);
        aaccPts_ += (double)kChunkFrames / kAudioRate;
        audio_.push_back(std::move(c));
    }
    while (audio_.size() > 2000) audio_.pop_front();  // seguranca (~10 s)
}

bool VideoSource::popAudio(double maxPts, AudioChunk& out) {
    if (audio_.empty() || audio_.front().pts > maxPts) return false;
    out = std::move(audio_.front());
    audio_.pop_front();
    return true;
}

void VideoSource::seek(double seconds) {
    if (seconds < 0) seconds = 0;
    if (duration_ > 0 && seconds > duration_ - 1) seconds = std::max(0.0, duration_ - 1);
    av_seek_frame(fmt_, -1, (int64_t)(seconds * AV_TIME_BASE), AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(vdec_);
    if (adec_) avcodec_flush_buffers(adec_);
    if (swr_) swr_init(swr_);
    audio_.clear();
    aacc_.clear();
    eofSent_ = false;
    subEmb_.clear();
    if (sdec_) avcodec_flush_buffers(sdec_);
}

// ------------------------------------------------------------------ legendas

static bool validUtf8(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        int n = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;
        if (n < 0 || i + n >= s.size() + (n == 0 ? 1 : 0)) return false;
        for (int k = 1; k <= n; ++k)
            if (i + k >= s.size() || ((unsigned char)s[i + k] >> 6) != 2) return false;
        i += n + 1;
    }
    return true;
}

// Texto ASS/SSA: pega o campo de texto da linha de dialogo e remove as tags {...}.
static std::string assToText(const char* ass) {
    std::string a = ass ? ass : "";
    int commas = 0;
    size_t i = 0;
    for (; i < a.size() && commas < 8; ++i)
        if (a[i] == ',') ++commas;
    std::string t = commas == 8 ? a.substr(i) : a;
    std::string out;
    bool tag = false;
    for (size_t k = 0; k < t.size(); ++k) {
        char c = t[k];
        if (c == '{') { tag = true; continue; }
        if (c == '}') { tag = false; continue; }
        if (tag) continue;
        if (c == '\\' && k + 1 < t.size() && (t[k + 1] == 'N' || t[k + 1] == 'n')) { out += '\n'; ++k; continue; }
        if (c == '\\' && k + 1 < t.size() && t[k + 1] == 'h') { out += ' '; ++k; continue; }
        if (c == '\r') continue;
        out += c;
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

void VideoSource::addEvent(std::deque<SubEvent>& dst, SubEvent&& e) {
    for (auto& o : dst)  // eventos sem fim conhecido terminam quando chega o proximo
        if (o.end > e.start && o.end - o.start > 1e6 && o.start < e.start) o.end = e.start;
    if (e.text.empty() && e.bgra.empty()) return;  // so "limpar"
    e.serial = ++subSerial_;
    dst.push_back(std::move(e));
    while (dst.size() > 20000) dst.pop_front();
}

void VideoSource::decodeSub(AVPacket* pkt, std::deque<SubEvent>& dst) {
    AVSubtitle sub{};
    int got = 0;
    if (avcodec_decode_subtitle2(sdec_, &sub, &got, pkt) < 0 || !got) return;
    const double tb = av_q2d(fmt_ && sidx_ >= 0 && &dst == &subEmb_ ? fmt_->streams[sidx_]->time_base : AVRational{1, 1000});
    double base = sub.pts != AV_NOPTS_VALUE ? sub.pts / (double)AV_TIME_BASE
                                            : (pkt->pts != AV_NOPTS_VALUE ? pkt->pts * tb : 0.0);
    SubEvent e;
    e.start = base + sub.start_display_time / 1000.0;
    if (sub.end_display_time > 0 && sub.end_display_time != UINT32_MAX) e.end = base + sub.end_display_time / 1000.0;
    else if (pkt->duration > 0) e.end = e.start + pkt->duration * tb;
    else e.end = e.start + 1e9;
    const int vw = sdec_->width > 0 ? sdec_->width : vdec_->width;
    const int vh = sdec_->height > 0 ? sdec_->height : vdec_->height;
    // varios retangulos: texto juntado; bitmaps juntados numa imagem so (caixa envolvente)
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -1, by1 = -1;
    for (unsigned r = 0; r < sub.num_rects; ++r) {
        AVSubtitleRect* rc = sub.rects[r];
        if (rc->type == SUBTITLE_BITMAP && rc->w > 0 && rc->h > 0) {
            bx0 = std::min(bx0, rc->x); by0 = std::min(by0, rc->y);
            bx1 = std::max(bx1, rc->x + rc->w); by1 = std::max(by1, rc->y + rc->h);
        } else {
            std::string t = rc->type == SUBTITLE_ASS ? assToText(rc->ass) : (rc->text ? rc->text : "");
            if (!t.empty()) e.text += (e.text.empty() ? "" : "\n") + t;
        }
    }
    if (bx1 > bx0 && by1 > by0 && vw > 0 && vh > 0) {
        e.bw = bx1 - bx0; e.bh = by1 - by0;
        e.bgra.assign((size_t)e.bw * e.bh, 0);
        for (unsigned r = 0; r < sub.num_rects; ++r) {
            AVSubtitleRect* rc = sub.rects[r];
            if (rc->type != SUBTITLE_BITMAP) continue;
            const uint32_t* pal = (const uint32_t*)rc->data[1];  // ARGB
            for (int y = 0; y < rc->h; ++y)
                for (int x = 0; x < rc->w; ++x) {
                    uint32_t c = pal[rc->data[0][y * rc->linesize[0] + x]];
                    uint32_t a = c >> 24;
                    uint32_t rr = ((c >> 16) & 255) * a / 255, gg = ((c >> 8) & 255) * a / 255, bb = (c & 255) * a / 255;
                    e.bgra[(size_t)(rc->y - by0 + y) * e.bw + (rc->x - bx0 + x)] = bb | (gg << 8) | (rr << 16) | (a << 24);
                }
        }
        e.bx = (float)bx0 / vw; e.by = (float)by0 / vh;
        e.bsx = (float)e.bw / vw; e.bsy = (float)e.bh / vh;
    }
    avsubtitle_free(&sub);
    addEvent(dst, std::move(e));
}

bool VideoSource::openSubDecoder(int stream) {
    avcodec_free_context(&sdec_);
    sidx_ = -1;
    AVStream* st = fmt_->streams[stream];
    const AVCodec* c = avcodec_find_decoder(st->codecpar->codec_id);
    if (!c) return false;
    sdec_ = avcodec_alloc_context3(c);
    avcodec_parameters_to_context(sdec_, st->codecpar);
    sdec_->pkt_timebase = st->time_base;
    if (sdec_->width <= 0 || sdec_->height <= 0) {  // PGS sem tamanho no cabecalho: usa o do video
        sdec_->width = vdec_->width;
        sdec_->height = vdec_->height;
    }
    if (avcodec_open2(sdec_, c, nullptr) < 0) {
        printf("Legenda: nao consegui abrir o decodificador desta faixa.\n");
        avcodec_free_context(&sdec_);
        return false;
    }
    sidx_ = stream;
    return true;
}

void VideoSource::loadExternal(const std::string& file) {
    subExt_.clear();
    std::string bytes;
    {
        std::ifstream in(std::filesystem::u8path(file), std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), {});
    }
    AVFormatContext* f = nullptr;
    AVDictionary* opt = nullptr;
    if (avformat_open_input(&f, file.c_str(), nullptr, nullptr) < 0) { printf("Legenda: nao abriu %s\n", file.c_str()); return; }
    avformat_find_stream_info(f, nullptr);
    int si = av_find_best_stream(f, AVMEDIA_TYPE_SUBTITLE, -1, -1, nullptr, 0);
    if (si < 0) { avformat_close_input(&f); return; }
    const AVCodec* c = avcodec_find_decoder(f->streams[si]->codecpar->codec_id);
    AVCodecContext* dc = c ? avcodec_alloc_context3(c) : nullptr;
    if (!dc) { avformat_close_input(&f); return; }
    avcodec_parameters_to_context(dc, f->streams[si]->codecpar);
    dc->pkt_timebase = f->streams[si]->time_base;
    if (!validUtf8(bytes)) av_dict_set(&opt, "sub_charenc", "CP1252", 0);  // .srt brasileiro antigo (ANSI)
    if (avcodec_open2(dc, c, &opt) < 0) { av_dict_free(&opt); avcodec_free_context(&dc); avformat_close_input(&f); return; }
    av_dict_free(&opt);
    AVCodecContext* keep = sdec_;
    sdec_ = dc;
    AVPacket* p = av_packet_alloc();
    const double tb = av_q2d(f->streams[si]->time_base);
    while (av_read_frame(f, p) >= 0) {
        if (p->stream_index == si) {
            AVSubtitle sub{};
            int got = 0;
            if (avcodec_decode_subtitle2(dc, &sub, &got, p) >= 0 && got) {
                SubEvent e;
                double base = p->pts != AV_NOPTS_VALUE ? p->pts * tb : 0.0;
                e.start = base + sub.start_display_time / 1000.0;
                e.end = p->duration > 0 ? base + p->duration * tb
                                        : (sub.end_display_time ? base + sub.end_display_time / 1000.0 : e.start + 4);
                for (unsigned r = 0; r < sub.num_rects; ++r) {
                    AVSubtitleRect* rc = sub.rects[r];
                    std::string t = rc->type == SUBTITLE_ASS ? assToText(rc->ass) : (rc->text ? rc->text : "");
                    if (!t.empty()) e.text += (e.text.empty() ? "" : "\n") + t;
                }
                avsubtitle_free(&sub);
                addEvent(subExt_, std::move(e));
            }
        }
        av_packet_unref(p);
    }
    av_packet_free(&p);
    sdec_ = keep;
    avcodec_free_context(&dc);
    avformat_close_input(&f);
    std::sort(subExt_.begin(), subExt_.end(), [](const SubEvent& a, const SubEvent& b) { return a.start < b.start; });
    printf("Legenda externa: %d falas\n", (int)subExt_.size());
}

void VideoSource::setSubTrack(int i) {
    subEmb_.clear();
    subExt_.clear();
    avcodec_free_context(&sdec_);
    sidx_ = -1;
    subSel_ = -1;
    if (i < 0 || i >= (int)subTracks_.size()) { printf("Legendas desligadas\n"); return; }
    const SubTrack& t = subTracks_[i];
    if (t.stream >= 0) { if (!openSubDecoder(t.stream)) return; }
    else loadExternal(t.file);
    subSel_ = i;
    printf("Legenda: %s\n", t.name.c_str());
}

const VideoSource::SubEvent* VideoSource::subtitleAt(double pos) {
    std::deque<SubEvent>& q = subSel_ >= 0 && subTracks_[subSel_].stream < 0 ? subExt_ : subEmb_;
    if (&q == &subEmb_)
        while (!q.empty() && q.front().end < pos - 1.0) q.pop_front();  // ja passou
    const SubEvent* best = nullptr;
    if (&q == &subExt_) {  // lista ordenada: busca binaria
        auto it = std::upper_bound(q.begin(), q.end(), pos, [](double p, const SubEvent& e) { return p < e.start; });
        for (int k = 0; k < 4 && it != q.begin(); ++k) {
            --it;
            if (pos >= it->start && pos < it->end) { best = &*it; break; }
        }
        return best;
    }
    for (auto& e : q)
        if (pos >= e.start && pos < e.end) best = &e;  // a mais recente vence
    return best;
}

VideoSource::~VideoSource() {
    for (int i = 0; i < 2; ++i) {
        if (tex_[i]) cudaDestroyTextureObject(tex_[i]);
        if (surf_[i]) cudaDestroySurfaceObject(surf_[i]);
        if (canvas_[i]) cudaFreeArray(canvas_[i]);
    }
    cudaFree(swY_);
    cudaFree(swUV_);
    av_frame_free(&frame_);
    av_frame_free(&aframe_);
    av_packet_free(&pkt_);
    avcodec_free_context(&vdec_);
    avcodec_free_context(&adec_);
    avcodec_free_context(&sdec_);
    swr_free(&swr_);
    sws_freeContext(sws_);
    av_buffer_unref(&hwdev_);
    avformat_close_input(&fmt_);
}
