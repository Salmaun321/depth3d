#include "net_udp.h"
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
    // ao reiniciar pelo Pico o processo antigo pode ainda estar saindo: tenta por alguns segundos
    int tries = 0;
    while (bind(sock_, (sockaddr*)&addr, sizeof(addr)) != 0 && ++tries < 40) Sleep(150);
    if (tries >= 40) {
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

bool UdpServer::clientAddr(sockaddr_in& to) {
    if (!hasClient_) return false;
    std::lock_guard<std::mutex> lk(clientMx_);
    to = client_;
    return true;
}

void UdpServer::recvLoop() {
    std::vector<uint8_t> buf(4096);
    while (run_) {
        sockaddr_in from{};
        int fl = sizeof(from);
        int n = recvfrom(sock_, (char*)buf.data(), (int)buf.size(), 0, (sockaddr*)&from, &fl);
        unsigned long long now = GetTickCount64();
        if (n >= (int)sizeof(Header)) {
            Header h;
            memcpy(&h, buf.data(), sizeof(h));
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
            } else if (h.type == PKT_PING) {
                Header r{};
                r.magic = kMagic;
                r.type = PKT_PONG;
                r.frameId = h.frameId;
                r.frameBytes = nowMs32();
                sendto(sock_, (const char*)&r, sizeof(r), 0, (sockaddr*)&from, sizeof(from));
            } else if (h.type == PKT_IDR_REQ) {
                idrReq_ = true;
                ++idrCount_;
            } else if (h.type == PKT_CMD) {
                const int plen = std::min<int>(h.len, n - (int)sizeof(Header));
                const char* pl = (const char*)buf.data() + sizeof(Header);
                if (h.idx == CMD_PIC) {
                    if (plen >= (int)sizeof(PicCfg)) {
                        std::lock_guard<std::mutex> lk(cmdMx_);
                        memcpy(&pic_, pl, sizeof(PicCfg));
                        picNew_ = true;
                    }
                } else {
                    Cmd c{h.idx, (int32_t)h.frameId, std::string(pl, plen > 0 ? plen : 0)};
                    std::lock_guard<std::mutex> lk(cmdMx_);
                    if (cmds_.size() < 64) cmds_.push_back(std::move(c));
                }
            }
        }
        if (hasClient_ && now - lastHelloMs_ > 3000) {
            printf("Pico desconectado (sem HELLO ha 3 s).\n");
            hasClient_ = false;
        }
    }
}

bool UdpServer::popCmd(Cmd& c) {
    std::lock_guard<std::mutex> lk(cmdMx_);
    if (cmds_.empty()) return false;
    c = std::move(cmds_.front());
    cmds_.pop_front();
    return true;
}

bool UdpServer::takePic(PicCfg& p) {
    std::lock_guard<std::mutex> lk(cmdMx_);
    if (!picNew_) return false;
    p = pic_;
    picNew_ = false;
    return true;
}

void UdpServer::submit(std::vector<uint8_t>&& au, uint32_t frameId, bool key, int w, int h, bool mono, uint16_t capMs) {
    {
        std::lock_guard<std::mutex> lk(qMx_);
        q_.push_back(Item{std::move(au), frameId, key, (uint16_t)w, (uint16_t)h, mono, capMs});
        while (q_.size() > 6) q_.pop_front();  // rede travada: nao acumula atraso
    }
    qCv_.notify_one();
}

void UdpServer::sendChunked(uint8_t type, const void* data, size_t bytes) {
    const int P = kPayload;
    const int n = (int)std::max<size_t>(1, (bytes + P - 1) / P);
    if (n > 2048) return;
    std::lock_guard<std::mutex> lk(auxMx_);
    // nao acumula panoramas atrasados: o mais novo substitui os que ainda nao sairam
    if (type == PKT_AMBIENT) {
        aux_.erase(std::remove_if(aux_.begin(), aux_.end(),
                                  [](const std::vector<uint8_t>& p) { return p[2] == PKT_AMBIENT; }),
                   aux_.end());
    }
    const uint32_t seq = ++chunkSeq_;
    for (int i = 0; i < n; ++i) {
        const size_t off = (size_t)i * P;
        const int len = (int)std::min<size_t>(P, bytes > off ? bytes - off : 0);
        std::vector<uint8_t> pkt(sizeof(Header) + len);
        Header h{};
        h.magic = kMagic;
        h.type = type;
        h.frameId = seq;
        h.frameBytes = (uint32_t)bytes;
        h.idx = (uint16_t)i;
        h.dataCount = (uint16_t)n;
        h.len = (uint16_t)len;
        memcpy(pkt.data(), &h, sizeof(h));
        if (len) memcpy(pkt.data() + sizeof(h), (const uint8_t*)data + off, len);
        aux_.push_back(std::move(pkt));
    }
}

bool UdpServer::sendAux(int maxPkts) {
    sockaddr_in to;
    if (!clientAddr(to)) {
        std::lock_guard<std::mutex> lk(auxMx_);
        aux_.clear();
        return false;
    }
    for (int i = 0; i < maxPkts; ++i) {
        std::vector<uint8_t> p;
        {
            std::lock_guard<std::mutex> lk(auxMx_);
            if (aux_.empty()) return false;
            p = std::move(aux_.front());
            aux_.pop_front();
        }
        sendto(sock_, (const char*)p.data(), (int)p.size(), 0, (sockaddr*)&to, sizeof(to));
    }
    return true;
}

void UdpServer::sendLoop() {
    while (run_) {
        Item it;
        bool have = false;
        {
            std::unique_lock<std::mutex> lk(qMx_);
            qCv_.wait_for(lk, std::chrono::milliseconds(4), [&] { return !q_.empty() || !run_; });
            if (!run_) break;
            if (!q_.empty()) {
                it = std::move(q_.front());
                q_.pop_front();
                have = true;
            }
        }
        if (have) {
            if (hasClient_) sendFrame(it);
        } else {
            sendAux(4);  // sem video (pausado / sem mudanca): poucos pacotes por vez
        }
    }
}

void UdpServer::sendFrame(const Item& it) {
    sockaddr_in to;
    if (!clientAddr(to)) return;
    const std::vector<uint8_t>& au = it.data;
    const int P = kPayload, G = kFecGroup;
    const int dataCount = (int)((au.size() + P - 1) / P);
    if (dataCount == 0 || dataCount > 65535) return;
    const int groups = (dataCount + G - 1) / G;

    std::vector<uint8_t> pkt(sizeof(Header) + P);
    std::vector<uint8_t> parity(P);
    Header* h = (Header*)pkt.data();

    LARGE_INTEGER freq, t0, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    // ritmo constante: cada pacote leva o tempo que ele ocupa num link de linkMbps_
    const double perPktMs = (sizeof(Header) + P) * 8.0 / (linkMbps_ * 1000.0);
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
    const uint16_t sw = it.w, sh = it.h;
    const uint8_t flags = (it.key ? FLAG_KEYFRAME : 0) | (it.mono ? FLAG_MONO : 0);

    for (int g = 0; g < groups; ++g) {
        std::fill(parity.begin(), parity.end(), 0);
        const int first = g * G, last = std::min(first + G, dataCount);
        for (int i = first; i < last; ++i) {
            const size_t off = (size_t)i * P;
            const int len = (int)std::min<size_t>(P, au.size() - off);
            h->magic = kMagic;
            h->type = PKT_VIDEO;
            h->flags = flags;
            h->frameId = it.id;
            h->frameBytes = (uint32_t)au.size();
            h->idx = (uint16_t)i;
            h->dataCount = (uint16_t)dataCount;
            h->len = (uint16_t)len;
            h->streamW = sw;
            h->streamH = sh;
            h->reserved = it.capMs;
            memcpy(pkt.data() + sizeof(Header), au.data() + off, len);
            const uint8_t* src = au.data() + off;
            for (int k = 0; k < len; ++k) parity[k] ^= src[k];
            sendto(sock_, (const char*)pkt.data(), (int)sizeof(Header) + len, 0, (sockaddr*)&to, sizeof(to));
            pace();
        }
        h->type = PKT_PARITY;
        h->idx = (uint16_t)g;
        h->len = (uint16_t)P;
        memcpy(pkt.data() + sizeof(Header), parity.data(), P);
        sendto(sock_, (const char*)pkt.data(), (int)pkt.size(), 0, (sockaddr*)&to, sizeof(to));
        pace();
        if (sendAux(1)) pace();  // um pacote auxiliar por grupo: nunca em rajada
    }
}

void UdpServer::sendAudio(const int16_t* samples, int frames, int channels, int rate) {
    sockaddr_in to;
    if (!clientAddr(to)) return;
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

void UdpServer::sendStatus(const StatusMsg& st) {
    sockaddr_in to;
    if (!clientAddr(to)) return;
    uint8_t pkt[sizeof(Header) + sizeof(StatusMsg)];
    Header h{};
    h.magic = kMagic;
    h.type = PKT_STATUS;
    h.len = (uint16_t)sizeof(StatusMsg);
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), &st, sizeof(st));
    sendto(sock_, (const char*)pkt, (int)sizeof(pkt), 0, (sockaddr*)&to, sizeof(to));
}
