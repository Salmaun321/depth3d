#include "video_source.h"
#include "kernels.h"
#include "protocol.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/mastering_display_metadata.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
#include <libavutil/dict.h>
#include <libavcodec/bsf.h>
#include <libavutil/spherical.h>
#include <libavutil/stereo3d.h>
}
#include <filesystem>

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

// Video imersivo (equiretangular): 0 = comum (tela plana), 1 = VR180, 2 = VR360.
// Usa os metadados esfericos do arquivo (sv3d/st3d) e, sem eles, o nome (VR180, 180, LR180, 3DH, VR360, 360, TB360, 3DV...).
static int detectProj(const std::string& path, const AVStream* vs) {
    const AVCodecParameters* p = vs->codecpar;
    if (const AVPacketSideData* sd = av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_SPHERICAL)) {
        const auto* m = (const AVSphericalMapping*)sd->data;
        if (m->projection == AV_SPHERICAL_HALF_EQUIRECTANGULAR) return 1;
        if (m->projection == AV_SPHERICAL_EQUIRECTANGULAR || m->projection == AV_SPHERICAL_EQUIRECTANGULAR_TILE) {
            const double cover = 1.0 - ((double)m->bound_left + (double)m->bound_right) / 4294967296.0;
            return cover < 0.75 ? 1 : 2;
        }
    }
    std::string name = path.substr(path.find_last_of("/\\") + 1);
    std::vector<std::string> tok;
    std::string cur;
    for (char ch : name) {
        if (isalnum((unsigned char)ch)) cur += (char)toupper((unsigned char)ch);
        else { if (!cur.empty()) tok.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) tok.push_back(cur);
    for (auto& t : tok) {
        for (const char* k : {"180", "VR180", "LR180", "SBS180", "180SBS", "180LR", "180X180", "3DH", "TB180", "180TB"})
            if (t == k) return 1;
        for (const char* k : {"360", "VR360", "TB360", "360TB", "OU360", "360OU", "3DV", "MONO360", "360MONO", "LR360", "360LR"})
            if (t == k) return 2;
    }
    return 0;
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
    proj_ = detectProj(path, vs);
    if (layoutOpt.empty() || layoutOpt == "auto") {
        // Formato estereo dos metadados (st3d); senao, videos VR seguem o padrao comum:
        // VR180 lado a lado (2:1), VR360 cima/embaixo quando o quadro e quase quadrado.
        const float ar = (float)vdec_->width / std::max(1, vdec_->height);
        const AVCodecParameters* cp = vs->codecpar;
        const AVPacketSideData* st = av_packet_side_data_get(cp->coded_side_data, cp->nb_coded_side_data, AV_PKT_DATA_STEREO3D);
        if (st && layout_ == SrcLayout::Mono2D) {
            const auto* s3 = (const AVStereo3D*)st->data;
            if (s3->type == AV_STEREO3D_SIDEBYSIDE) layout_ = (proj_ || ar > 2.5f) ? SrcLayout::SBS : SrcLayout::HalfSBS;
            else if (s3->type == AV_STEREO3D_TOPBOTTOM) layout_ = (proj_ || ar < 1.2f) ? SrcLayout::OU : SrcLayout::HalfOU;
        } else if (!st && layout_ == SrcLayout::Mono2D && proj_ == 1 && ar > 1.6f) {
            layout_ = SrcLayout::SBS;
        } else if (!st && layout_ == SrcLayout::Mono2D && proj_ == 2 && ar < 1.3f) {
            layout_ = SrcLayout::OU;
        }
    }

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

    vidW_ = vdec_->width;
    vidH_ = vdec_->height;
    findSubtitles(path);

    frame_ = av_frame_alloc();
    aframe_ = av_frame_alloc();
    pkt_ = av_packet_alloc();
    printf("Video: %dx%d @ %.3f fps, %s%s, decodificacao %s, audio %s\n", vdec_->width, vdec_->height, fps_,
           layoutName(layout_), proj_ == 1 ? ", VR180" : proj_ == 2 ? ", VR360" : "", vdec_->hw_device_ctx ? "NVDEC (GPU)" : "software",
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
        if (pkt_->stream_index == vidx_) {
            if (pass_) pushPass(pkt_);
            avcodec_send_packet(vdec_, pkt_);
        }
        else if (pkt_->stream_index == aidx_ && adec_) decodeAudio(pkt_);
        else if (sdec_ && subSel_ >= 0 && pkt_->stream_index == subTracks_[subSel_].stream)
            decodeSubPacket(pkt_, sdec_, stb_, sdec_->width > 0 ? sdec_->width : vidW_, sdec_->height > 0 ? sdec_->height : vidH_);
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
        if (fill_) aspect = (float)eyeW_ / eyeH_;  // VR: o olho inteiro e a imagem esferica (sem barras)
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
    passQ_.clear();
    if (bsf_) av_bsf_flush(bsf_);
    if (sdec_) {  // legendas embutidas: serao lidas de novo a partir do novo ponto
        avcodec_flush_buffers(sdec_);
        subs_.clear();
    }
}

// ---------------------------------------------------------------- passthrough

bool VideoSource::passEligible(bool mode2d, std::string& why) const {
    if (!fmt_ || vidx_ < 0) { why = "sem video"; return false; }
    const AVCodecParameters* p = fmt_->streams[vidx_]->codecpar;
    const bool mono = layout_ == SrcLayout::Mono2D;
    if (mono && !mode2d) { why = "video 2D em modo 3D (a IA precisa gerar os dois olhos)"; return false; }
    if (!mono && mode2d) { why = "video 3D em modo 2D"; return false; }
    const bool hevc = p->codec_id == AV_CODEC_ID_HEVC, h264 = p->codec_id == AV_CODEC_ID_H264;
    if (!hevc && !h264) { why = std::string("codec ") + avcodec_get_name(p->codec_id) + " (o Pico decodifica HEVC e H.264)"; return false; }
    const AVPixelFormat pf = (AVPixelFormat)p->format;
    if (hevc && pf != AV_PIX_FMT_YUV420P && pf != AV_PIX_FMT_YUV420P10LE && pf != AV_PIX_FMT_NONE) { why = "HEVC fora do 4:2:0"; return false; }
    if (h264 && pf != AV_PIX_FMT_YUV420P && pf != AV_PIX_FMT_YUVJ420P && pf != AV_PIX_FMT_NONE) { why = "H.264 fora do 4:2:0 8 bits"; return false; }
    if (hevc && p->profile != AV_PROFILE_UNKNOWN && p->profile != AV_PROFILE_HEVC_MAIN && p->profile != AV_PROFILE_HEVC_MAIN_10) { why = "perfil HEVC nao suportado"; return false; }
    if (h264 && p->profile != AV_PROFILE_UNKNOWN && (p->profile & ~AV_PROFILE_H264_CONSTRAINED) > AV_PROFILE_H264_HIGH) { why = "perfil H.264 nao suportado"; return false; }
    if (p->color_trc == AVCOL_TRC_SMPTE2084 || p->color_trc == AVCOL_TRC_ARIB_STD_B67) { why = "HDR (o PC converte para SDR)"; return false; }
    if (p->field_order != AV_FIELD_UNKNOWN && p->field_order != AV_FIELD_PROGRESSIVE) { why = "video entrelacado"; return false; }
    const int w = vidW_, h = vidH_;
    if (h264 && (w > 4096 || h > 2304)) { why = "H.264 acima de 4096x2304"; return false; }
    if (w > 7680 || h > 4320) { why = "resolucao acima de 8K"; return false; }
    if ((double)w * h * fps_ > 7680.0 * 2160.0 * 60.0 * 1.02) { why = "pixels por segundo acima do limite do Pico"; return false; }
    // tamanho de cada olho (limite da tela virtual do app: 3840x2160 por olho em 3D, 7680x2160 em 2D)
    int ew = w, eh = h;
    if (layout_ == SrcLayout::SBS || layout_ == SrcLayout::HalfSBS) ew = w / 2;
    if (layout_ == SrcLayout::OU || layout_ == SrcLayout::HalfOU) eh = h / 2;
    if (eh > proto::kMaxH || ew > (mono ? proto::kMaxW : proto::kMaxW / 2)) { why = "olho maior que o limite do app"; return false; }
    return true;
}

uint8_t VideoSource::passFlags() const {
    const AVCodecParameters* p = fmt_->streams[vidx_]->codecpar;
    uint8_t f = proto::FLAG_FILE;
    if (p->codec_id == AV_CODEC_ID_H264) f |= proto::FLAG_H264;
    if (layout_ == SrcLayout::OU || layout_ == SrcLayout::HalfOU) f |= proto::FLAG_OU;
    if (layout_ == SrcLayout::HalfSBS || layout_ == SrcLayout::HalfOU) f |= proto::FLAG_HALF;
    return f;
}

void VideoSource::setPassthrough(bool on) {
    passQ_.clear();
    if (!on) { pass_ = false; return; }
    if (!bsf_) {
        const AVCodecParameters* p = fmt_->streams[vidx_]->codecpar;
        // MP4/MKV guardam o video com prefixo de tamanho: converte para Annex B (start codes), que o Pico le.
        const bool annexB = p->extradata_size < 4 || (p->extradata[0] == 0 && p->extradata[1] == 0 &&
                                                      (p->extradata[2] == 1 || (p->extradata[2] == 0 && p->extradata[3] == 1)));
        if (!annexB) {
            const AVBitStreamFilter* f = av_bsf_get_by_name(p->codec_id == AV_CODEC_ID_H264 ? "h264_mp4toannexb" : "hevc_mp4toannexb");
            if (f && av_bsf_alloc(f, &bsf_) == 0) {
                avcodec_parameters_copy(bsf_->par_in, p);
                bsf_->time_base_in = fmt_->streams[vidx_]->time_base;
                if (av_bsf_init(bsf_) < 0) av_bsf_free(&bsf_);
            }
            if (!bsf_) { printf("Passthrough: falha ao preparar o filtro Annex B.\n"); return; }
        }
        if (!bsfPkt_) bsfPkt_ = av_packet_alloc();
    }
    pass_ = true;
}

void VideoSource::pushPass(AVPacket* pkt) {
    auto add = [&](AVPacket* p) {
        PassPkt pp;
        pp.data.assign(p->data, p->data + p->size);
        const int64_t ts = p->pts != AV_NOPTS_VALUE ? p->pts : p->dts;
        pp.pts = ts != AV_NOPTS_VALUE ? ts * vtb_ : passLastPts_;
        passLastPts_ = pp.pts;
        pp.key = (p->flags & AV_PKT_FLAG_KEY) != 0;
        if (!pp.data.empty()) passQ_.push_back(std::move(pp));
    };
    if (!bsf_) { add(pkt); return; }
    if (av_packet_ref(bsfPkt_, pkt) < 0) return;
    if (av_bsf_send_packet(bsf_, bsfPkt_) < 0) { av_packet_unref(bsfPkt_); return; }
    while (av_bsf_receive_packet(bsf_, bsfPkt_) == 0) {
        add(bsfPkt_);
        av_packet_unref(bsfPkt_);
    }
}

bool VideoSource::popPass(double now, PassPkt& out) {
    if (passQ_.empty()) return false;
    double deadline = 1e18;
    for (const auto& p : passQ_) deadline = std::min(deadline, p.pts);
    if (now < deadline) return false;
    out = std::move(passQ_.front());
    passQ_.pop_front();
    return true;
}

void VideoSource::flushPass(std::vector<PassPkt>& out) {
    while (!passQ_.empty()) { out.push_back(std::move(passQ_.front())); passQ_.pop_front(); }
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
    if (bsf_) av_bsf_free(&bsf_);
    if (bsfPkt_) av_packet_free(&bsfPkt_);
    av_packet_free(&pkt_);
    avcodec_free_context(&vdec_);
    avcodec_free_context(&adec_);
    avcodec_free_context(&sdec_);
    swr_free(&swr_);
    sws_freeContext(sws_);
    av_buffer_unref(&hwdev_);
    avformat_close_input(&fmt_);
}

// ============================================================== legendas

static std::string lower(std::string s) {
    for (auto& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

static std::string langName(const std::string& code) {
    const std::string c = lower(code);
    if (c == "por" || c == "pt" || c == "pob" || c == "pt-br" || c == "ptbr") return "Português";
    if (c == "eng" || c == "en") return "Inglês";
    if (c == "spa" || c == "es") return "Espanhol";
    if (c == "fre" || c == "fra" || c == "fr") return "Francês";
    if (c == "ger" || c == "deu" || c == "de") return "Alemão";
    if (c == "ita" || c == "it") return "Italiano";
    if (c == "jpn" || c == "ja") return "Japonês";
    return code;
}

static bool isPortuguese(const std::string& label) {
    std::string l = lower(label);
    return l.find("portugu") != std::string::npos || l.find("pt-br") != std::string::npos ||
           l.find(".por") != std::string::npos || l.find("pob") != std::string::npos;
}

void VideoSource::findSubtitles(const std::string& path) {
    namespace fs = std::filesystem;
    // Embutidas
    for (unsigned i = 0; i < fmt_->nb_streams; ++i) {
        AVStream* st = fmt_->streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_SUBTITLE) continue;
        const AVCodecDescriptor* d = avcodec_descriptor_get(st->codecpar->codec_id);
        AVDictionaryEntry* lang = av_dict_get(st->metadata, "language", nullptr, 0);
        AVDictionaryEntry* title = av_dict_get(st->metadata, "title", nullptr, 0);
        std::string label = lang ? langName(lang->value) : "Faixa " + std::to_string(subTracks_.size() + 1);
        if (title && *title->value) label += " - " + std::string(title->value);
        if (d) label += std::string(" (") + (st->codecpar->codec_id == AV_CODEC_ID_HDMV_PGS_SUBTITLE ? "PGS" : d->name) + ")";
        if (st->disposition & AV_DISPOSITION_FORCED) label += " [forçada]";
        SubTrack t;
        t.label = label;
        t.stream = (int)i;
        subTracks_.push_back(t);
    }
    // Externas: mesmo nome do video, ex. filme.srt, filme.pt-BR.srt, filme.por.srt
    std::error_code ec;
    fs::path vp = fs::u8path(path);
    const std::string stem = lower(vp.stem().u8string());
    for (fs::directory_iterator it(vp.parent_path(), ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path p = it->path();
        const std::string ext = lower(p.extension().u8string());
        if (ext != ".srt" && ext != ".ass" && ext != ".ssa" && ext != ".vtt") continue;
        const std::string fn = lower(p.stem().u8string());
        if (fn.compare(0, stem.size(), stem) != 0) continue;
        std::string tag = p.stem().u8string().substr(std::min(stem.size(), p.stem().u8string().size()));
        while (!tag.empty() && (tag[0] == '.' || tag[0] == '_' || tag[0] == '-' || tag[0] == ' ')) tag.erase(0, 1);
        SubTrack t;
        t.label = "Arquivo " + (tag.empty() ? std::string("externo") : langName(tag)) + " (" + ext.substr(1) + ")";
        t.extPath = p.u8string();
        subTracks_.push_back(t);
    }
    // Padrao: primeira faixa em portugues (nao forcada), senao desligada
    int pick = -1;
    for (size_t i = 0; i < subTracks_.size() && pick < 0; ++i)
        if (isPortuguese(subTracks_[i].label + " " + subTracks_[i].extPath) &&
            subTracks_[i].label.find("forçada") == std::string::npos)
            pick = (int)i;
    printf("Legendas: %zu faixa(s)%s\n", subTracks_.size(), pick >= 0 ? ", portugues ativada" : "");
    for (size_t i = 0; i < subTracks_.size(); ++i) printf("  [%zu] %s\n", i, subTracks_[i].label.c_str());
    setSubTrack(pick);
}

void VideoSource::setSubTrack(int i) {
    avcodec_free_context(&sdec_);
    subs_.clear();
    subSel_ = (i >= 0 && i < (int)subTracks_.size()) ? i : -1;
    if (subSel_ < 0) return;
    const SubTrack& t = subTracks_[subSel_];
    if (!t.extPath.empty()) { loadExternalSub(t.extPath); return; }
    AVStream* st = fmt_->streams[t.stream];
    const AVCodec* c = avcodec_find_decoder(st->codecpar->codec_id);
    if (!c) return;
    sdec_ = avcodec_alloc_context3(c);
    avcodec_parameters_to_context(sdec_, st->codecpar);
    sdec_->pkt_timebase = st->time_base;
    if (avcodec_open2(sdec_, c, nullptr) < 0) { avcodec_free_context(&sdec_); return; }
    stb_ = av_q2d(st->time_base);
}

static bool isUtf8File(const std::string& path) {
    FILE* f = _wfopen(std::filesystem::u8path(path).wstring().c_str(), L"rb");
    if (!f) return true;
    std::vector<unsigned char> d(1 << 20);
    size_t n = fread(d.data(), 1, d.size(), f);
    fclose(f);
    for (size_t i = 0; i < n;) {
        unsigned char c = d[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!len) return false;
        if (i + len > n) break;
        for (int k = 1; k < len; ++k) if ((d[i + k] & 0xC0) != 0x80) return false;
        i += len;
    }
    return true;
}

void VideoSource::loadExternalSub(const std::string& path) {
    AVFormatContext* f = nullptr;
    if (avformat_open_input(&f, path.c_str(), nullptr, nullptr) < 0) { printf("Legenda externa ilegivel: %s\n", path.c_str()); return; }
    avformat_find_stream_info(f, nullptr);
    int si = av_find_best_stream(f, AVMEDIA_TYPE_SUBTITLE, -1, -1, nullptr, 0);
    if (si >= 0) {
        AVStream* st = f->streams[si];
        const AVCodec* c = avcodec_find_decoder(st->codecpar->codec_id);
        AVCodecContext* ctx = c ? avcodec_alloc_context3(c) : nullptr;
        if (ctx) {
            avcodec_parameters_to_context(ctx, st->codecpar);
            ctx->pkt_timebase = st->time_base;
            // legendas .srt antigas costumam ser Windows-1252
            AVDictionary* opts = nullptr;
            if (!isUtf8File(path)) av_dict_set(&opts, "sub_charenc", "CP1252", 0);
            if (avcodec_open2(ctx, c, &opts) == 0) {
                AVPacket* p = av_packet_alloc();
                while (av_read_frame(f, p) >= 0) {
                    if (p->stream_index == si) decodeSubPacket(p, ctx, av_q2d(st->time_base), vidW_, vidH_);
                    av_packet_unref(p);
                }
                av_packet_free(&p);
            }
            av_dict_free(&opts);
            avcodec_free_context(&ctx);
        }
    }
    avformat_close_input(&f);
    printf("Legenda externa carregada: %zu falas\n", subs_.size());
}

// Remove os codigos de estilo do ASS ({\i1}, \N etc.) e pega so o texto.
static std::string assToText(const char* ass) {
    std::string a = ass;
    int commas = 0;
    size_t i = 0;
    for (; i < a.size() && commas < 8; ++i) if (a[i] == ',') ++commas;  // ReadOrder,Layer,Style,Name,MarL,MarR,MarV,Effect,Text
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
    // tira tags HTML simples (<i>, </b>...)
    std::string clean;
    bool html = false;
    for (char c : out) {
        if (c == '<') { html = true; continue; }
        if (c == '>' && html) { html = false; continue; }
        if (!html) clean += c;
    }
    return clean;
}

void VideoSource::decodeSubPacket(AVPacket* pkt, AVCodecContext* ctx, double tb, int canvasW, int canvasH) {
    AVSubtitle sub;
    int got = 0;
    if (avcodec_decode_subtitle2(ctx, &sub, &got, pkt) < 0 || !got) return;
    double base = sub.pts != AV_NOPTS_VALUE ? sub.pts / (double)AV_TIME_BASE
                                            : (pkt->pts != AV_NOPTS_VALUE ? pkt->pts * tb : 0.0);
    double start = base + sub.start_display_time / 1000.0;
    double end = -1;
    if (sub.end_display_time > 0 && sub.end_display_time != UINT32_MAX) end = base + sub.end_display_time / 1000.0;
    else if (pkt->duration > 0) end = start + pkt->duration * tb;
    if (ctx->width > 0 && ctx->height > 0) { canvasW = ctx->width; canvasH = ctx->height; }

    std::string blob;
    proto::SubHeader h{proto::SUB_NONE, 0, 0};
    std::string text;
    std::string rects;
    int nb = 0;
    for (unsigned r = 0; r < sub.num_rects; ++r) {
        AVSubtitleRect* rc = sub.rects[r];
        if (rc->type == SUBTITLE_ASS && rc->ass) { if (!text.empty()) text += '\n'; text += assToText(rc->ass); }
        else if (rc->type == SUBTITLE_TEXT && rc->text) { if (!text.empty()) text += '\n'; text += rc->text; }
        else if (rc->type == SUBTITLE_BITMAP && rc->w > 0 && rc->h > 0 && nb < 8) {
            auto u16 = [&](int v) { uint16_t x = (uint16_t)std::min(std::max(v, 0), 65535); rects.append((const char*)&x, 2); };
            u16((int)(65535.0 * rc->x / canvasW));
            u16((int)(65535.0 * rc->y / canvasH));
            u16((int)(65535.0 * rc->w / canvasW));
            u16((int)(65535.0 * rc->h / canvasH));
            u16(rc->w);
            u16(rc->h);
            uint8_t pal[256 * 4] = {};
            const uint32_t* src = (const uint32_t*)rc->data[1];  // ARGB
            for (int k = 0; k < std::min(rc->nb_colors, 256); ++k) {
                uint32_t c = src[k];
                pal[k * 4 + 0] = (c >> 16) & 255;
                pal[k * 4 + 1] = (c >> 8) & 255;
                pal[k * 4 + 2] = c & 255;
                pal[k * 4 + 3] = (c >> 24) & 255;
            }
            rects.append((const char*)pal, sizeof(pal));
            for (int y = 0; y < rc->h; ++y) rects.append((const char*)rc->data[0] + (size_t)y * rc->linesize[0], rc->w);
            ++nb;
        }
    }
    if (nb > 0) { h.type = proto::SUB_BITMAP; h.rects = (uint8_t)nb; blob.assign((const char*)&h, sizeof(h)); blob += rects; }
    else if (!text.empty()) { h.type = proto::SUB_TEXT; blob.assign((const char*)&h, sizeof(h)); blob += text; }
    avsubtitle_free(&sub);

    SubEvent e{start, end, blob, subIdNext_++};
    // mantem ordenado pelo inicio
    auto it = std::upper_bound(subs_.begin(), subs_.end(), start, [](double t, const SubEvent& x) { return t < x.start; });
    subs_.insert(it, std::move(e));
}

void VideoSource::subtitleAt(double t, uint32_t& id, std::string& blob) {
    id = 0;
    blob.clear();
    if (subSel_ < 0 || subs_.empty()) return;
    // ultimo evento que ja comecou
    auto it = std::upper_bound(subs_.begin(), subs_.end(), t, [](double v, const SubEvent& x) { return v < x.start; });
    if (it == subs_.begin()) return;
    auto cur = std::prev(it);
    double end = cur->end;
    if (end < 0) end = (it != subs_.end()) ? it->start : t + 1.0;  // PGS: vale ate o proximo evento
    if (t > end || cur->blob.empty()) return;
    id = cur->id;
    blob = cur->blob;
    // libera memoria de falas antigas (legendas embutidas)
    if (subTracks_[subSel_].extPath.empty()) {
        auto old = std::upper_bound(subs_.begin(), subs_.end(), t - 30.0, [](double v, const SubEvent& x) { return v < x.start; });
        if (old - subs_.begin() > 4) subs_.erase(subs_.begin(), old - 2);
    }
}
