#include "net_udp.h"
#include "protocol.h"
#include <mstcpip.h>
#ifndef SIO_UDP_CONNRESET
#define SIO_UDP_CONNRESET _WSAIOW(IOC_VENDOR, 12)
#endif
#include <immintrin.h>
#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace proto;

bool UdpServer::start(uint16_t port, double linkMbps) {
    linkMbps_ = linkMbps;
    sock_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock_ == INVALID_SOCKET) return false;

    int sndbuf = 16 * 1024 * 1024;
    setsockopt(sock_, SOL_SOCKET, SO_SNDBUF, (const char*)&sndbuf, sizeof(sndbuf));
    DWORD timeout = 200;
    setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout, sizeof(timeout));
    BOOL noReset = FALSE;  // evita WSAECONNRESET em UDP quando o cliente some
    DWORD ret = 0;
    WSAIoctl(sock_, SIO_UDP_CONNRESET, &noReset, sizeof(noReset), nullptr, 0, &ret, nullptr, nullptr);
    int tos = 0xB8;  // DSCP EF: pede prioridade de video/voz ao roteador (WMM)
    setsockopt(sock_, IPPROTO_IP, IP_TOS, (const char*)&tos, sizeof(tos));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = INADDR_ANY;
    if (bind(sock_, (sockaddr*)&addr, sizeof(addr)) != 0) {
        printf("bind na porta %d falhou. Libere no Firewall do Windows.\n", port);
        return false;
    }
    run_ = true;
    recvTh_ = std::thread(&UdpServer::recvLoop, this);
    sendTh_ = std::thread(&UdpServer::sendLoop, this);
    printf("Aguardando o Pico 4 na porta UDP %d...\n", port);
    return true;
}

void UdpServer::stop() {
    if (!run_.exchange(false)) return;
    qCv_.notify_all();
    if (recvTh_.joinable()) recvTh_.join();
    if (sendTh_.joinable()) sendTh_.join();
    closesocket(sock_);
}

void UdpServer::recvLoop() {
    uint8_t buf[256];
    while (run_) {
        sockaddr_in from{};
        int fl = sizeof(from);
        int n = recvfrom(sock_, (char*)buf, sizeof(buf), 0, (sockaddr*)&from, &fl);
        unsigned long long now = GetTickCount64();
        if (n >= (int)sizeof(Header)) {
            Header h;
            memcpy(&h, buf, sizeof(h));
            if (h.magic != kMagic) continue;
            if (h.type == PKT_HELLO) {
                std::lock_guard<std::mutex> lk(clientMx_);
                bool changed = !hasClient_ || from.sin_addr.s_addr != client_.sin_addr.s_addr ||
                               from.sin_port != client_.sin_port;
                client_ = from;
                lastHelloMs_ = now;
                if (changed) {
                    char ip[32];
                    inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
                    printf("Pico conectado: %s:%d\n", ip, ntohs(from.sin_port));
                    hasClient_ = true;
                    idrReq_ = true;
                }
            } else if (h.type == PKT_IDR_REQ) {
                idrReq_ = true;
            } else if (h.type == PKT_CMD) {
                if (h.idx == CMD_TOGGLE_2D) cmdToggle2d++;
                else if (h.idx == CMD_PLAY_PAUSE) cmdPlayPause++;
                else if (h.idx == CMD_SEEK) cmdSeek += (int32_t)h.frameId;
            }
        }
        if (hasClient_ && now - lastHelloMs_ > 3000) {
            printf("Pico desconectado (sem HELLO ha 3 s).\n");
            hasClient_ = false;
        }
    }
}

void UdpServer::submit(std::vector<uint8_t>&& au, uint32_t frameId, bool key) {
    {
        std::lock_guard<std::mutex> lk(qMx_);
        q_.push_back(Item{std::move(au), frameId, key});
    }
    qCv_.notify_one();
}

void UdpServer::sendLoop() {
    while (run_) {
        Item it;
        {
            std::unique_lock<std::mutex> lk(qMx_);
            qCv_.wait(lk, [&] { return !q_.empty() || !run_; });
            if (!run_) break;
            it = std::move(q_.front());
            q_.pop_front();
        }
        if (hasClient_) sendFrame(it);
    }
}

void UdpServer::sendFrame(const Item& it) {
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    const std::vector<uint8_t>& au = it.data;
    const int P = kPayload, G = kFecGroup;
    const int dataCount = (int)((au.size() + P - 1) / P);
    if (dataCount == 0 || dataCount > 65535) return;
    const int groups = (dataCount + G - 1) / G;
    const int total = dataCount + groups;

    std::vector<uint8_t> pkt(sizeof(Header) + P);
    std::vector<uint8_t> parity(P);
    Header* h = (Header*)pkt.data();

    LARGE_INTEGER freq, t0, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    // ritmo constante: cada pacote leva o tempo que ele ocupa num link de linkMbps_
    const double perPktMs = (sizeof(Header) + P) * 8.0 / (linkMbps_ * 1000.0);
    (void)total;
    int sent = 0;
    auto pace = [&] {
        ++sent;
        const double target = sent * perPktMs;
        for (;;) {
            QueryPerformanceCounter(&t);
            if ((t.QuadPart - t0.QuadPart) * 1000.0 / freq.QuadPart >= target) break;
            _mm_pause();
        }
    };

    for (int g = 0; g < groups; ++g) {
        std::fill(parity.begin(), parity.end(), 0);
        const int first = g * G, last = std::min(first + G, dataCount);
        for (int i = first; i < last; ++i) {
            const size_t off = (size_t)i * P;
            const int len = (int)std::min<size_t>(P, au.size() - off);
            h->magic = kMagic;
            h->type = PKT_VIDEO;
            h->flags = (it.key ? FLAG_KEYFRAME : 0) | (mono_ ? FLAG_MONO : 0);
            h->frameId = it.id;
            h->frameBytes = (uint32_t)au.size();
            h->idx = (uint16_t)i;
            h->dataCount = (uint16_t)dataCount;
            h->len = (uint16_t)len;
            h->streamW = streamW_;
            h->streamH = streamH_;
            h->reserved = 0;
            memcpy(pkt.data() + sizeof(Header), au.data() + off, len);
            for (int k = 0; k < len; ++k) parity[k] ^= au[off + k];
            sendto(sock_, (const char*)pkt.data(), (int)sizeof(Header) + len, 0, (sockaddr*)&to, sizeof(to));
            pace();
        }
        h->type = PKT_PARITY;
        h->idx = (uint16_t)g;
        h->len = (uint16_t)P;
        memcpy(pkt.data() + sizeof(Header), parity.data(), P);
        sendto(sock_, (const char*)pkt.data(), (int)pkt.size(), 0, (sockaddr*)&to, sizeof(to));
        pace();
    }
}

void UdpServer::sendAudio(const int16_t* samples, int frames, int channels, int rate) {
    if (!hasClient_) return;
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    const int bytes = frames * channels * 2;
    if (bytes <= 0 || bytes > kPayload) return;
    uint8_t pkt[sizeof(Header) + kPayload];
    Header h{};
    h.magic = kMagic;
    h.type = PKT_AUDIO;
    h.frameId = audioSeq_++;
    h.frameBytes = (uint32_t)rate;
    h.dataCount = (uint16_t)channels;
    h.len = (uint16_t)bytes;
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), samples, bytes);
    sendto(sock_, (const char*)pkt, (int)sizeof(h) + bytes, 0, (sockaddr*)&to, sizeof(to));
}
