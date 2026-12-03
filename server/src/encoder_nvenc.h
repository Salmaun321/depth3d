#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

class UdpServer;

// NVENC HEVC assincrono:
//  - 3 buffers de entrada em rodizio (ARGB na GPU, registrados no NVENC, sem copia);
//  - o laco principal desenha o frame N+1 enquanto o NVENC codifica o frame N;
//  - uma thread envia os frames ao NVENC (modo assincrono com evento de conclusao quando o driver suporta)
//    e outra recolhe o bitstream em ordem e entrega a rede.
class AsyncEncoder {
public:
    static constexpr int kSlots = 3;
    ~AsyncEncoder() { stop(); }
    bool start(CUcontext ctx, int maxW, int maxH, int mbps, bool tenBit, int preset, bool intraRefresh, UdpServer* net);
    void stop();

    // Laco principal: pega um buffer livre (espera ate timeoutMs), desenha nele e chama submit().
    int acquire(int timeoutMs);
    uint8_t* buffer(int slot) const { return buf_[slot]; }
    size_t pitch() const { return pitch_; }
    // Marca o fim do desenho no stream CUDA e entrega o buffer ao codificador (nao bloqueia).
    void submit(int slot, cudaStream_t st, int w, int h, int fps, bool mono, bool forceIdr, uint16_t capMs = 0);
    void release(int slot);  // devolve sem codificar

    // Estatisticas (somadas desde a ultima leitura)
    void takeStats(int& frames, double& encMs, double& bytes);

private:
    struct Job { int slot; int w, h, fps; bool mono, idr; double tSubmit; uint16_t capMs; };
    struct InFlight { Job job; NV_ENC_INPUT_PTR mapped; };
    void encodeLoop();
    void outputLoop();
    bool openSession(int w, int h, int fps);
    void closeSession();
    void freeSlot(int slot);

    CUcontext ctx_ = nullptr;
    UdpServer* net_ = nullptr;
    int mbps_ = 150;
    bool tenBit_ = true;
    int preset_ = 4;
    bool intraRefresh_ = false;
    uint8_t* buf_[kSlots] = {};
    cudaEvent_t ready_[kSlots] = {};
    size_t pitch_ = 0;

    // sessao NVENC
    NV_ENCODE_API_FUNCTION_LIST fn_{NV_ENCODE_API_FUNCTION_LIST_VER};
    bool fnOk_ = false;
    void* enc_ = nullptr;
    bool async_ = false;
    NV_ENC_REGISTERED_PTR reg_[kSlots] = {};
    NV_ENC_OUTPUT_PTR bs_[kSlots] = {};
    void* evt_[kSlots] = {};  // HANDLE
    int w_ = 0, h_ = 0, fps_ = 0;
    uint64_t ts_ = 0;

    std::mutex mx_;
    std::condition_variable cv_;
    std::deque<int> free_;
    std::deque<Job> jobs_;
    std::deque<InFlight> inflight_;
    std::condition_variable outCv_, drainCv_;
    std::thread encTh_, outTh_;
    std::atomic<bool> run_{false};
    uint32_t frameId_ = 0;

    std::mutex stMx_;
    int stFrames_ = 0;
    double stMs_ = 0, stBytes_ = 0;
};
