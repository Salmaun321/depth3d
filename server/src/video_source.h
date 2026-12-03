#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

struct AVFormatContext;
struct AVCodecContext;
struct AVFrame;
struct AVPacket;
struct AVBufferRef;
struct SwrContext;
struct SwsContext;

// Formato 3D do arquivo de video.
enum class SrcLayout { Mono2D, SBS, HalfSBS, OU, HalfOU };
const char* layoutName(SrcLayout l);

// Le um arquivo de video com FFmpeg (decodificacao NVDEC quando possivel) e entrega:
//  - o video ja convertido em "canvas" BGRA do tamanho do olho (com barras pretas se precisar);
//    para arquivos 3D, um canvas por olho;
//  - o audio em blocos de 5 ms (PCM s16 estereo 48 kHz) com timestamp.
class VideoSource {
public:
    ~VideoSource();
    bool open(const std::string& path, CUcontext ctx, int eyeW, int eyeH, const std::string& layoutOpt);

    enum Result { Frame, End, Error };
    Result next(double& pts, cudaStream_t s);  // decodifica o proximo frame de video
    void seek(double seconds);                  // pula para a posicao (segundos)

    bool stereo() const { return layout_ != SrcLayout::Mono2D; }
    SrcLayout layout() const { return layout_; }
    cudaTextureObject_t texLeft() const { return tex_[0]; }
    cudaTextureObject_t texRight() const { return tex_[1]; }
    double fps() const { return fps_; }
    double duration() const { return duration_; }

    // Retangulo da imagem do video dentro do canvas do olho (0..1), sem as barras do letterbox.
    float4 videoRect() const { return vrect_; }
    bool hdr() const { return transfer_ != 0; }

    // ---- Legendas ----
    struct SubTrack { std::string name; int stream; std::string file; };  // stream -1 = arquivo externo
    const std::vector<SubTrack>& subTracks() const { return subTracks_; }
    int subTrack() const { return subSel_; }
    void setSubTrack(int i);
    struct SubEvent {
        double start = 0, end = 0;
        std::string text;               // UTF-8 (texto / ASS sem tags), linhas separadas por '\n'
        std::vector<uint32_t> bgra;     // bitmap (PGS/DVD), BGRA pre-multiplicado
        int bw = 0, bh = 0;             // tamanho do bitmap
        float bx = 0, by = 0, bsx = 0, bsy = 0;  // posicao/tamanho relativos ao quadro do video (0..1)
        uint32_t serial = 0;
    };
    // Legenda que deve aparecer na posicao pos (segundos), ou nullptr.
    const SubEvent* subtitleAt(double pos);

    struct AudioChunk { double pts; std::vector<int16_t> samples; };  // 240 frames estereo
    // Retira o proximo bloco de audio com pts <= maxPts.
    bool popAudio(double maxPts, AudioChunk& out);
    bool hasAudio() const { return adec_ != nullptr; }
    static constexpr int kAudioRate = 48000;
    static constexpr int kChunkFrames = 240;

private:
    bool convertVideo(AVFrame* f, cudaStream_t s);
    void decodeAudio(AVPacket* pkt);
    void pushAudioSamples(const int16_t* data, int frames, double pts);
    void decodeSub(AVPacket* pkt, std::deque<SubEvent>& dst);
    bool openSubDecoder(int stream);
    void loadExternal(const std::string& file);
    void addEvent(std::deque<SubEvent>& dst, SubEvent&& e);

    AVFormatContext* fmt_ = nullptr;
    AVCodecContext* vdec_ = nullptr;
    AVCodecContext* adec_ = nullptr;
    AVBufferRef* hwdev_ = nullptr;
    SwrContext* swr_ = nullptr;
    SwsContext* sws_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVFrame* aframe_ = nullptr;
    AVPacket* pkt_ = nullptr;
    int vidx_ = -1, aidx_ = -1;
    double vtb_ = 0, atb_ = 0, fps_ = 30, duration_ = 0;
    bool eofSent_ = false;

    SrcLayout layout_ = SrcLayout::Mono2D;
    int eyeW_ = 0, eyeH_ = 0;
    cudaArray_t canvas_[2] = {};
    cudaSurfaceObject_t surf_[2] = {};
    cudaTextureObject_t tex_[2] = {};

    // caminho por software (codecs sem NVDEC)
    uint8_t* swY_ = nullptr;
    uint8_t* swUV_ = nullptr;
    size_t swPitch_ = 0;
    int swW_ = 0, swH_ = 0;
    std::vector<uint8_t> hostNv12_;

    int transfer_ = 0, matrix_ = 1;
    float4 vrect_ = make_float4(0.f, 0.f, 1.f, 1.f);

    std::vector<SubTrack> subTracks_;
    int subSel_ = -1;
    AVCodecContext* sdec_ = nullptr;
    int sidx_ = -1;
    std::deque<SubEvent> subEmb_, subExt_;
    uint32_t subSerial_ = 0;
    std::string path_;

    std::deque<AudioChunk> audio_;
    std::vector<int16_t> aacc_;
    double aaccPts_ = 0;
};
