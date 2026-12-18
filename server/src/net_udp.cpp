#include "net_udp.h"
#include "protocol.h"
#include <mstcpip.h>
#ifndef SIO_UDP_CONNRESET
#define SIO_UDP_CONNRESET _WSAIOW(IOC_VENDOR, 12)
#endif
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>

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
    uint8_t buf[4096];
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
            } else if (h.type == PKT_PING && h.len >= 8) {
                uint8_t pong[sizeof(Header) + 16];
                Header r{};
                r.magic = kMagic;
                r.type = PKT_PONG;
                r.len = 16;
                LARGE_INTEGER f, c;
                QueryPerformanceFrequency(&f);
                QueryPerformanceCounter(&c);
                uint64_t srvUs = (uint64_t)(c.QuadPart * 1000000.0 / f.QuadPart);
                memcpy(pong, &r, sizeof(r));
                memcpy(pong + sizeof(r), buf + sizeof(Header), 8);
                memcpy(pong + sizeof(r) + 8, &srvUs, 8);
                sendto(sock_, (const char*)pong, sizeof(pong), 0, (sockaddr*)&from, sizeof(from));
            } else if (h.type == PKT_STATS && h.len >= sizeof(ClientStats)) {
                std::lock_guard<std::mutex> lk(statsMx_);
                memcpy(&cstats_, buf + sizeof(Header), sizeof(ClientStats));
                cstatsValid_ = true;
            } else if (h.type == PKT_NACK) {
                handleNack(buf + sizeof(Header), std::min<int>(h.len, n - (int)sizeof(Header)), h.frameId);
            } else if (h.type == PKT_LOSS) {
                int64_t cur = lostFrame_.load();
                if ((int64_t)h.frameId > cur) lostFrame_ = (int64_t)h.frameId;
            } else if (h.type == PKT_CMD) {
                std::string payload;
                if (h.len > 0 && n >= (int)sizeof(Header) + h.len)
                    payload.assign((const char*)buf + sizeof(Header), h.len);
                if (h.idx == CMD_LIST) handleList(h.frameId, payload);
                else if (h.idx == CMD_OPEN) {
                    std::string real;
                    if (resolvePath(payload, real)) {
                        std::lock_guard<std::mutex> lk(openMx_);
                        openReq_ = real;
                    }
                } else if (h.idx == CMD_DESKTOP) cmdDesktop++;
                else if (h.idx == CMD_SUB_LIST) cmdSubList = (int64_t)h.frameId;
                else if (h.idx == CMD_SUB_SET) cmdSubSet = (int32_t)h.frameId;
                else if (h.idx == CMD_RESUME) cmdResume++;
                else if (h.idx == CMD_INPUT_MODE) cmdInputMode = (int32_t)h.frameId;
                else if (h.idx == CMD_TOGGLE_2D) cmdToggle2d++;
                else if (h.idx == CMD_PLAY_PAUSE) cmdPlayPause++;
                else if (h.idx == CMD_SEEK) cmdSeek += (int32_t)h.frameId;
                else if (h.idx == CMD_GLOBE) cmdGlobe = (int32_t)h.frameId;
                else if (h.idx == CMD_SPLAT_INPUT) {
                    std::lock_guard<std::mutex> lk(cfgMx_);
                    if (payload.size() >= 16) { memcpy(splatStick_, payload.data(), 16); splatT_ = GetTickCount64(); }
                    splatBtn_ |= h.frameId;
                }
                else if (h.idx == CMD_PIC && payload.size() >= sizeof(PicCfg)) {
                    std::lock_guard<std::mutex> lk(cfgMx_);
                    memcpy(&pic_, payload.data(), sizeof(PicCfg));
                    picValid_ = true;
                }
                else if (h.idx == CMD_SET_VIDEO && payload.size() >= sizeof(VideoMode)) {
                    std::lock_guard<std::mutex> lk(cfgMx_);
                    memcpy(&vmode_, payload.data(), sizeof(VideoMode));
                    vmodeNew_ = true;
                }
                else if (h.idx == CMD_SET_CFG && payload.size() >= sizeof(StreamCfg)) {
                    std::lock_guard<std::mutex> lk(cfgMx_);
                    memcpy(&cfgIn_, payload.data(), sizeof(StreamCfg));
                    cfgNew_ = true;
                }
            }
        }
        if (hasClient_ && now - lastHelloMs_ > 3000) {
            printf("Pico desconectado (sem HELLO ha 3 s).\n");
            hasClient_ = false;
        }
    }
}

void UdpServer::submit(std::vector<uint8_t>&& au, uint32_t frameId, bool key, bool recovery, uint16_t captureMs) {
    // tamanho/formato capturados agora: uma troca de modo nao altera frames ja na fila (nem reenvios)
    Item it{std::make_shared<std::vector<uint8_t>>(std::move(au)), frameId, key, recovery, captureMs,
            streamW_, streamH_, (uint8_t)((mono_ ? FLAG_MONO : 0) | vflags_.load())};
    {
        std::lock_guard<std::mutex> lk(histMx_);
        history_[frameId] = it;
        while (history_.size() > 12) history_.erase(history_.begin());
    }
    {
        std::lock_guard<std::mutex> lk(qMx_);
        q_.push_back(it);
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

// Monta e envia o pacote de dados idx (ou, se idx >= dataCount, a paridade do grupo idx - dataCount).
void UdpServer::sendPacket(const Item& it, int idx, bool retrans, const sockaddr_in& to) {
    const std::vector<uint8_t>& au = *it.data;
    const int P = kPayload, G = kFecGroup;
    const int dataCount = (int)((au.size() + P - 1) / P);
    uint8_t pkt[sizeof(Header) + kPayload];
    Header* h = (Header*)pkt;
    h->magic = kMagic;
    h->flags = (it.key ? FLAG_KEYFRAME : 0) | it.fmtFlags | (it.recovery ? FLAG_RECOVERY : 0) |
               (retrans ? FLAG_RETRANS : 0);
    h->frameId = it.id;
    h->frameBytes = (uint32_t)au.size();
    h->dataCount = (uint16_t)dataCount;
    h->streamW = it.w;
    h->streamH = it.h;
    h->reserved = it.capMs;
    if (idx < dataCount) {
        const size_t off = (size_t)idx * P;
        const int len = (int)std::min<size_t>(P, au.size() - off);
        h->type = PKT_VIDEO;
        h->idx = (uint16_t)idx;
        h->len = (uint16_t)len;
        memcpy(pkt + sizeof(Header), au.data() + off, len);
        sendto(sock_, (const char*)pkt, (int)sizeof(Header) + len, 0, (sockaddr*)&to, sizeof(to));
    } else {
        const int g = idx - dataCount;
        const int first = g * G, last = std::min(first + G, dataCount);
        uint8_t* par = pkt + sizeof(Header);
        memset(par, 0, P);
        for (int i = first; i < last; ++i) {
            const size_t off = (size_t)i * P;
            const int len = (int)std::min<size_t>(P, au.size() - off);
            for (int k = 0; k < len; ++k) par[k] ^= au[off + k];
        }
        h->type = PKT_PARITY;
        h->idx = (uint16_t)g;
        h->len = (uint16_t)P;
        sendto(sock_, (const char*)pkt, (int)sizeof(Header) + P, 0, (sockaddr*)&to, sizeof(to));
    }
}

void UdpServer::sendFrame(const Item& it) {
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    const int P = kPayload, G = kFecGroup;
    const int dataCount = (int)((it.data->size() + P - 1) / P);
    if (dataCount == 0 || dataCount > 60000) return;
    const int groups = (dataCount + G - 1) / G;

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
    for (int g = 0; g < groups; ++g) {
        const int first = g * G, last = std::min(first + G, dataCount);
        for (int i = first; i < last; ++i) { sendPacket(it, i, false, to); pace(); }
        sendPacket(it, dataCount + g, false, to);
        pace();
    }
}

void UdpServer::handleNack(const uint8_t* payload, int len, uint32_t frameId) {
    Item it;
    {
        std::lock_guard<std::mutex> lk(histMx_);
        auto f = history_.find(frameId);
        if (f == history_.end()) return;
        it = f->second;
    }
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    const int dataCount = (int)((it.data->size() + kPayload - 1) / kPayload);
    for (int k = 0; k + 1 < len; k += 2) {
        uint16_t idx;
        memcpy(&idx, payload + k, 2);
        if (idx < dataCount) { sendPacket(it, idx, true, to); retransSent++; }
    }
}

bool UdpServer::clientStats(proto::ClientStats& st) {
    std::lock_guard<std::mutex> lk(statsMx_);
    if (!cstatsValid_) return false;
    st = cstats_;
    cstatsValid_ = false;
    return true;
}

void UdpServer::sendSrvStats(const std::string& text) { sendChunks(PKT_SRVSTATS, 0, text); }

std::string UdpServer::takeOpenRequest() {
    std::lock_guard<std::mutex> lk(openMx_);
    std::string r;
    r.swap(openReq_);
    return r;
}

namespace fs = std::filesystem;

static bool isMediaFile(const fs::path& p) {
    std::string e = p.extension().u8string();
    for (auto& ch : e) ch = (char)tolower((unsigned char)ch);
    static const char* exts[] = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".ts", ".m2ts", ".mts", ".webm",
                                 ".wmv", ".flv", ".mpg", ".mpeg", ".vob", ".3gp", ".ply", ".splat", ".spz"};
    for (const char* x : exts) if (e == x) return true;
    return false;
}

// Caminho relativo vindo do Pico: "<indice da raiz>/pasta/sub/arquivo". Recusa "..".
bool UdpServer::resolvePath(const std::string& rel, std::string& real) {
    if (rel.empty()) return false;
    std::vector<std::string> parts;
    std::stringstream ss(rel);
    std::string item;
    while (std::getline(ss, item, '/')) {
        if (item.empty() || item == "." || item == "..") return false;
        parts.push_back(item);
    }
    char* end = nullptr;
    long root = strtol(parts[0].c_str(), &end, 10);
    if (*end || root < 0 || root >= (long)roots_.size()) return false;
    fs::path p = fs::u8path(roots_[root]);
    for (size_t i = 1; i < parts.size(); ++i) p /= fs::u8path(parts[i]);
    real = p.u8string();
    return true;
}

void UdpServer::sendChunks(uint8_t type, uint32_t id, const std::string& text) {
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    const int P = kPayload;
    const int count = std::max(1, (int)((text.size() + P - 1) / P));
    std::vector<uint8_t> pkt(sizeof(Header) + P);
    for (int i = 0; i < count; ++i) {
        size_t off = (size_t)i * P;
        int len = (int)std::min<size_t>(P, text.size() > off ? text.size() - off : 0);
        Header h{};
        h.magic = kMagic;
        h.type = type;
        h.frameId = id;
        h.frameBytes = (uint32_t)text.size();
        h.idx = (uint16_t)i;
        h.dataCount = (uint16_t)count;
        h.len = (uint16_t)len;
        memcpy(pkt.data(), &h, sizeof(h));
        if (len) memcpy(pkt.data() + sizeof(h), text.data() + off, len);
        sendto(sock_, (const char*)pkt.data(), (int)sizeof(h) + len, 0, (sockaddr*)&to, sizeof(to));
        // espalha no tempo: blocos grandes (tela do LaMa) em rajada causavam perda de pacotes do video
        if (count > 64) { if ((i & 3) == 3) Sleep(1); }
        else if ((i & 15) == 15) Sleep(1);
    }
}

void UdpServer::handleList(uint32_t reqId, const std::string& path) {
    std::string out;
    if (path.empty()) {
        out = "P|Midia\n";
        {
            std::lock_guard<std::mutex> lk(openMx_);
            if (!resumeLabel_.empty()) out += "R|" + resumeLabel_ + "\n";
        }
        out += "A|Área de trabalho\n";
        for (size_t i = 0; i < roots_.size(); ++i) {
            fs::path p = fs::u8path(roots_[i]);
            std::string name = p.filename().u8string();
            if (name.empty()) name = roots_[i];
            out += "D|" + name + "|" + std::to_string(i) + "\n";
        }
    } else {
        std::string real;
        if (!resolvePath(path, real)) { sendChunks(PKT_LIST, reqId, "E|Caminho invalido\n"); return; }
        out = "P|" + path + "\n";
        std::vector<std::string> dirs, files;
        std::error_code ec;
        for (fs::directory_iterator it(fs::u8path(real), fs::directory_options::skip_permission_denied, ec), endIt;
             !ec && it != endIt; it.increment(ec)) {
            std::error_code e2;
            const fs::path& p = it->path();
            std::string name = p.filename().u8string();
            if (name.empty() || name[0] == '.' || name[0] == '$') continue;
            if (it->is_directory(e2)) dirs.push_back("D|" + name + "|" + name);
            else if (isMediaFile(p)) {
                uintmax_t sz = it->file_size(e2);
                files.push_back("F|" + name + "|" + std::to_string(e2 ? 0 : (unsigned long long)(sz >> 20)));
            }
        }
        if (ec) { sendChunks(PKT_LIST, reqId, "E|Nao foi possivel abrir a pasta\n"); return; }
        auto byName = [](const std::string& a, const std::string& b) { return _stricmp(a.c_str(), b.c_str()) < 0; };
        std::sort(dirs.begin(), dirs.end(), byName);
        std::sort(files.begin(), files.end(), byName);
        for (auto& d : dirs) out += d + "\n";
        for (auto& f : files) out += f + "\n";
    }
    sendChunks(PKT_LIST, reqId, out);
}

void UdpServer::sendStatus(uint32_t posMs, uint32_t durMs, uint8_t flags, const std::string& name) {
    if (!hasClient_) return;
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    uint8_t pkt[sizeof(Header) + 512];
    const int len = (int)std::min<size_t>(name.size(), 512);
    Header h{};
    h.magic = kMagic;
    h.type = PKT_STATUS;
    h.flags = flags;
    h.frameId = posMs;
    h.frameBytes = durMs;
    h.len = (uint16_t)len;
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), name.data(), len);
    sendto(sock_, (const char*)pkt, (int)sizeof(h) + len, 0, (sockaddr*)&to, sizeof(to));
}

void UdpServer::sendAmbient(const uint8_t* rgb, const uint16_t rect[4]) {
    if (!hasClient_) return;
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    const int rowBytes = kAmbW * 3;
    const int chunks = (kAmbH + kAmbRowsPerPkt - 1) / kAmbRowsPerPkt;
    const uint32_t seq = ambSeq_++;
    uint8_t pkt[sizeof(Header) + 8 + kAmbRowsPerPkt * kAmbW * 3];
    for (int c = 0; c < chunks; ++c) {
        const int r0 = c * kAmbRowsPerPkt, rows = std::min(kAmbRowsPerPkt, kAmbH - r0);
        Header h{};
        h.magic = kMagic;
        h.type = PKT_AMBIENT;
        h.frameId = seq;
        h.idx = (uint16_t)c;
        h.dataCount = (uint16_t)chunks;
        h.len = (uint16_t)(8 + rows * rowBytes);
        memcpy(pkt, &h, sizeof(h));
        memcpy(pkt + sizeof(h), rect, 8);
        memcpy(pkt + sizeof(h) + 8, rgb + (size_t)r0 * rowBytes, rows * rowBytes);
        sendto(sock_, (const char*)pkt, (int)sizeof(h) + h.len, 0, (sockaddr*)&to, sizeof(to));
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

bool UdpServer::takeCfg(StreamCfg& c) {
    std::lock_guard<std::mutex> lk(cfgMx_);
    if (!cfgNew_) return false;
    c = cfgIn_;
    cfgNew_ = false;
    return true;
}

void UdpServer::sendCfg(const StreamCfg& c) {
    if (!hasClient_) return;
    sockaddr_in to;
    {
        std::lock_guard<std::mutex> lk(clientMx_);
        to = client_;
    }
    uint8_t pkt[sizeof(Header) + sizeof(StreamCfg)];
    Header h{};
    h.magic = kMagic;
    h.type = PKT_CFG;
    h.len = (uint16_t)sizeof(StreamCfg);
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), &c, sizeof(c));
    sendto(sock_, (const char*)pkt, (int)sizeof(pkt), 0, (sockaddr*)&to, sizeof(to));
}

uint32_t UdpServer::splatInput(float s[4]) {
    std::lock_guard<std::mutex> lk(cfgMx_);
    const bool fresh = GetTickCount64() - splatT_ < 300;  // pacote de "soltou" perdido: para sozinho
    for (int i = 0; i < 4; ++i) s[i] = fresh && std::isfinite(splatStick_[i]) ? std::max(-1.f, std::min(1.f, splatStick_[i])) : 0.f;
    const uint32_t b = splatBtn_;
    splatBtn_ = 0;
    return b;
}

bool UdpServer::takeVideoMode(VideoMode& v) {
    std::lock_guard<std::mutex> lk(cfgMx_);
    if (!vmodeNew_) return false;
    vmodeNew_ = false;
    v = vmode_;
    return true;
}

bool UdpServer::pic(PicCfg& p) {
    std::lock_guard<std::mutex> lk(cfgMx_);
    if (!picValid_) return false;
    p = pic_;
    return true;
}
