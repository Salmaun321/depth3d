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
struct AVBSFContext;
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
    // Area util do canvas (sem as barras pretas), normalizada 0..1: u0, v0, u1, v1.
    const float* contentRect() const { return rect_; }
    double duration() const { return duration_; }
    // Video imersivo detectado no arquivo: 0 = comum, 1 = VR180, 2 = VR360.
    int proj() const { return proj_; }
    // VR: estica cada olho para o canvas inteiro (sem barras pretas nem correcao de proporcao).
    void setFill(bool on) { fill_ = on; }

    // ---- Legendas ----
    struct SubTrack { std::string label; int stream = -1; std::string extPath; };
    const std::vector<SubTrack>& subTracks() const { return subTracks_; }
    int subTrack() const { return subSel_; }
    void setSubTrack(int i);  // -1 = desligada
    // Legenda ativa no tempo t: id muda quando o conteudo muda; blob vazio = nenhuma.
    void subtitleAt(double t, uint32_t& id, std::string& blob);

    // ---- Passthrough: o video original do arquivo vai direto ao Pico, sem recodificar ----
    // Possivel quando o Pico decodifica o arquivo e nada precisa ser gerado no PC
    // (arquivo 3D em modo 3D, ou arquivo 2D em modo 2D). why = motivo quando nao for possivel.
    bool passEligible(bool mode2d, std::string& why) const;
    void setPassthrough(bool on);
    bool passthrough() const { return pass_; }
    struct PassPkt { std::vector<uint8_t> data; double pts = 0; bool key = false; };
    // Proximo pacote (ordem de decodificacao) cujo prazo ja chegou: o prazo e o menor pts dele e dos
    // pacotes seguintes (o decodificador precisa dele antes de mostrar qualquer um desses).
    bool popPass(double now, PassPkt& out);
    void flushPass(std::vector<PassPkt>& out);  // fim do arquivo: tudo o que sobrou
    int passW() const { return vidW_; }
    int passH() const { return vidH_; }
    uint8_t passFlags() const;  // FLAG_H264 / FLAG_OU / FLAG_HALF / FLAG_FILE (sem FLAG_MONO)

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
    float rect_[4] = {0, 0, 1, 1};
    int proj_ = 0;
    bool fill_ = false;
    int hdrLogged_ = 0;
    cudaArray_t canvas_[2] = {};
    cudaSurfaceObject_t surf_[2] = {};
    cudaTextureObject_t tex_[2] = {};

    // caminho por software (codecs sem NVDEC)
    uint8_t* swY_ = nullptr;
    uint8_t* swUV_ = nullptr;
    size_t swPitch_ = 0;
    int swW_ = 0, swH_ = 0;
    std::vector<uint8_t> hostNv12_;

    struct SubEvent { double start, end; std::string blob; uint32_t id; };
    void findSubtitles(const std::string& path);
    void openSubDecoder();
    void decodeSubPacket(AVPacket* pkt, AVCodecContext* ctx, double tb, int canvasW, int canvasH);
    void loadExternalSub(const std::string& path);
    std::vector<SubTrack> subTracks_;
    int subSel_ = -1;
    AVCodecContext* sdec_ = nullptr;
    double stb_ = 0;
    std::vector<SubEvent> subs_;
    uint32_t subIdNext_ = 1;
    int vidW_ = 1920, vidH_ = 1080;

    void pushPass(AVPacket* pkt);
    bool pass_ = false;
    AVBSFContext* bsf_ = nullptr;
    AVPacket* bsfPkt_ = nullptr;
    std::deque<PassPkt> passQ_;
    double passLastPts_ = 0;

    std::deque<AudioChunk> audio_;
    std::vector<int16_t> aacc_;
    double aaccPts_ = 0;
};
