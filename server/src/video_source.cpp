#include "video_source.h"
#include "kernels.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/mastering_display_metadata.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cctype>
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
    eyeW_ = eyeW;
    eyeH_ = eyeH;
    av_log_set_level(AV_LOG_ERROR);  // sem avisos de legendas etc.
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

    frame_ = av_frame_alloc();
    aframe_ = av_frame_alloc();
    pkt_ = av_packet_alloc();
    printf("Video: %dx%d @ %.3f fps, %s, decodificacao %s, audio %s\n", vdec_->width, vdec_->height, fps_,
           layoutName(layout_), vdec_->hw_device_ctx ? "NVDEC (GPU)" : "software",
           adec_ ? "sim" : "nao");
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
    const bool bt709 = f->colorspace == AVCOL_SPC_BT709 || (f->colorspace == AVCOL_SPC_UNSPECIFIED && h >= 720);

    // HDR -> SDR automatico (HDR10/PQ e HLG). Pico mostra SDR.
    int hdr = 0;
    if (f->color_trc == AVCOL_TRC_SMPTE2084) hdr = 1;
    else if (f->color_trc == AVCOL_TRC_ARIB_STD_B67) hdr = 2;
    float peak = 1000.f;
    if (hdr == 1) {
        if (AVFrameSideData* sd = av_frame_get_side_data(f, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL)) {
            auto* cll = (AVContentLightMetadata*)sd->data;
            if (cll->MaxCLL > 0) peak = (float)cll->MaxCLL;
        } else if (AVFrameSideData* md = av_frame_get_side_data(f, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA)) {
            auto* m = (AVMasteringDisplayMetadata*)md->data;
            if (m->has_luminance && m->max_luminance.den) peak = (float)av_q2d(m->max_luminance);
        }
        peak = std::min(std::max(peak, 400.f), 4000.f);
    }
    if (hdr != hdrLogged_) {
        if (hdr) printf("Video HDR (%s, pico %.0f nits): convertendo para SDR.\n", hdr == 1 ? "HDR10/PQ" : "HLG", peak);
        hdrLogged_ = hdr;
    }

    auto region = [&](int i, int x0, int y0, int rw, int rh, float aspect) {
        float dw = (float)eyeW_, dh = (float)eyeH_;
        if (aspect > (float)eyeW_ / eyeH_) dh = eyeW_ / aspect; else dw = eyeH_ * aspect;
        rect_[0] = (eyeW_ - dw) * 0.5f / eyeW_;
        rect_[1] = (eyeH_ - dh) * 0.5f / eyeH_;
        rect_[2] = 1.f - rect_[0];
        rect_[3] = 1.f - rect_[1];
        launchYuvToCanvas(y, py, uv, puv, p010, x0, y0, rw, rh, aspect, bt709, surf_[i], eyeW_, eyeH_, s, hdr, peak);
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
    swr_free(&swr_);
    sws_freeContext(sws_);
    av_buffer_unref(&hwdev_);
    avformat_close_input(&fmt_);
}
