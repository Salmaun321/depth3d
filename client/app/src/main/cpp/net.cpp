#include "net.h"
#include "protocol.h"
#include <android/log.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cmath>

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)
using namespace proto;

static int64_t nowUs() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

static int64_t nowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool Receiver::start() {
    sock_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock_ < 0) return false;
    int one = 1;
    setsockopt(sock_, SOL_SOCKET, SO_BROADCAST, &one, sizeof(one));
    int rcvbuf = 16 * 1024 * 1024;
    setsockopt(sock_, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
    timeval tv{0, 2000};  // 2 ms: o laco tambem cuida de reenvios e prazos
    setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = INADDR_ANY;
    local.sin_port = 0;
    bind(sock_, (sockaddr*)&local, sizeof(local));
    run_ = true;
    th_ = std::thread(&Receiver::loop, this);
    return true;
}

void Receiver::stop() {
    if (!run_.exchange(false)) return;
    qCv_.notify_all();
    if (th_.joinable()) th_.join();
    close(sock_);
    audio_.close();
}

void Receiver::requestIdr() {
    int64_t t = nowMs();
    if (!haveServer_ || t - lastIdrMs_ < 300) return;
    lastIdrMs_ = t;
    Header h{};
    h.magic = kMagic;
    h.type = PKT_IDR_REQ;
    sendto(sock_, &h, sizeof(h), 0, (sockaddr*)&server_, sizeof(server_));
}

void Receiver::sendCommand(uint16_t cmd, int32_t arg, const std::string& payload) {
    if (!haveServer_) return;
    uint8_t pkt[sizeof(Header) + 1024];
    const size_t len = std::min<size_t>(payload.size(), 1024);
    Header h{};
    h.magic = kMagic;
    h.type = PKT_CMD;
    h.idx = cmd;
    h.frameId = (uint32_t)arg;
    h.len = (uint16_t)len;
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), payload.data(), len);
    sendto(sock_, pkt, sizeof(h) + len, 0, (sockaddr*)&server_, sizeof(server_));
}

bool Receiver::takeOutpaint(std::vector<uint8_t>& rgb, float rect[4], int& side) {
    std::lock_guard<std::mutex> lk(infoMx_);
    if (!opAsm_.ready) return false;
    opAsm_.ready = false;
    if (opAsm_.out.size() < 20) return false;
    uint32_t s = 0;
    memcpy(&s, opAsm_.out.data() + 16, 4);
    if (s < 16 || s > (uint32_t)kOpMaxSize || opAsm_.out.size() != 20 + (size_t)s * s * 3) return false;
    memcpy(rect, opAsm_.out.data(), 16);
    rgb.assign(opAsm_.out.begin() + 20, opAsm_.out.end());
    side = (int)s;
    return true;
}

bool Receiver::cfg(proto::StreamCfg& c, uint32_t& seq) {
    std::lock_guard<std::mutex> lk(infoMx_);
    if (!cfgValid_) return false;
    c = cfg_;
    seq = cfgSeq_;
    return true;
}

Receiver::Status Receiver::status() {
    std::lock_guard<std::mutex> lk(infoMx_);
    return status_;
}

bool Receiver::takeAmbient(std::vector<uint8_t>& rgb, uint16_t rect[4]) {
    std::lock_guard<std::mutex> lk(infoMx_);
    if (!ambNew_) return false;
    rgb = ambReady_;
    memcpy(rect, ambReadyRect_, sizeof(ambReadyRect_));
    ambNew_ = false;
    return true;
}

bool Receiver::takeListing(uint32_t& id, std::string& text) {
    std::lock_guard<std::mutex> lk(infoMx_);
    if (!listNew_) return false;
    id = listReadyId_;
    text.swap(listReady_);
    listNew_ = false;
    return true;
}

void Receiver::Assembler::add(const Header& h, const uint8_t* payload) {
    if (h.dataCount == 0 || h.idx >= h.dataCount) return;
    if (h.frameId == id && got == -1) return;  // ja completo (o servidor reenvia a cada 1 s)
    if (h.frameId != id || (int)parts.size() != h.dataCount) {
        id = h.frameId;
        parts.assign(h.dataCount, std::string());
        have.assign(h.dataCount, false);
        got = 0;
    }
    if (have[h.idx]) return;
    have[h.idx] = true;
    parts[h.idx].assign((const char*)payload, h.len);
    if (++got == h.dataCount) {
        out.clear();
        for (auto& p : parts) out += p;
        ready = true;
        readyId = id;
        got = -1;  // completo; repeticoes com o mesmo id sao ignoradas
    }
}

bool Receiver::takeSubtitle(uint32_t& id, std::string& blob) {
    std::lock_guard<std::mutex> lk(infoMx_);
    if (!subAsm_.ready) return false;
    id = subAsm_.readyId;
    blob.swap(subAsm_.out);
    subAsm_.ready = false;
    return true;
}

bool Receiver::takeSubTracks(uint32_t& id, std::string& text) {
    std::lock_guard<std::mutex> lk(infoMx_);
    if (!tracksAsm_.ready) return false;
    id = tracksAsm_.readyId;
    text.swap(tracksAsm_.out);
    tracksAsm_.ready = false;
    return true;
}

void Receiver::onAmbient(const Header& h, const uint8_t* payload) {
    const int chunks = (kAmbH + kAmbRowsPerPkt - 1) / kAmbRowsPerPkt;
    if (h.dataCount != chunks || h.idx >= chunks || h.len < 8) return;
    if (h.frameId != ambSeq_) { ambSeq_ = h.frameId; ambMask_ = 0; }
    memcpy(ambRect_, payload, 8);
    const int r0 = h.idx * kAmbRowsPerPkt;
    const int bytes = std::min<int>(h.len - 8, (kAmbH - r0) * kAmbW * 3);
    memcpy(ambBuf_.data() + (size_t)r0 * kAmbW * 3, payload + 8, bytes);
    ambMask_ |= 1u << h.idx;
    if (ambMask_ == (1u << chunks) - 1) {
        std::lock_guard<std::mutex> lk(infoMx_);
        ambReady_ = ambBuf_;
        memcpy(ambReadyRect_, ambRect_, sizeof(ambRect_));
        ambNew_ = true;
        ambMask_ = 0;
    }
}

void Receiver::onList(const Header& h, const uint8_t* payload) {
    if (h.dataCount == 0 || h.idx >= h.dataCount) return;
    if (h.frameId != listId_) {
        listId_ = h.frameId;
        listParts_.assign(h.dataCount, std::string());
        listParts_.shrink_to_fit();
        listGot_ = 0;
        for (auto& p : listParts_) p.clear();
    }
    if ((int)listParts_.size() != h.dataCount) return;
    static std::vector<bool> have;
    if (listGot_ == 0) have.assign(h.dataCount, false);
    if (have[h.idx]) return;
    have[h.idx] = true;
    listParts_[h.idx].assign((const char*)payload, h.len);
    if (++listGot_ == h.dataCount) {
        std::string all;
        for (auto& p : listParts_) all += p;
        std::lock_guard<std::mutex> lk(infoMx_);
        listReady_ = all;
        listReadyId_ = h.frameId;
        listNew_ = true;
    }
}

bool Receiver::pop(Frame& f, int timeoutMs) {
    std::unique_lock<std::mutex> lk(qMx_);
    if (!qCv_.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return !q_.empty() || !run_; }))
        return false;
    if (q_.empty()) return false;
    f = std::move(q_.front());
    q_.pop_front();
    return true;
}

void Receiver::reportDecoded(uint16_t capMs, float decodeMs) {
    if (offsetValid_) {
        // horario do servidor agora (ms) menos o horario da captura, com volta em 65536
        const int64_t srvNow = (int64_t)(nowUs() / 1000.0 + offsetMs_);
        const int diff = (int)((srvNow - capMs) & 0xFFFF);
        if (diff < 5000) latencyMs_ = latencyMs_ * 0.9f + diff * 0.1f;
    }
    decodeMs_ = decodeMs_ * 0.9f + decodeMs * 0.1f;
}

proto::ClientStats Receiver::lastStats() {
    std::lock_guard<std::mutex> lk(infoMx_);
    return last_;
}

std::string Receiver::serverStats() {
    std::lock_guard<std::mutex> lk(infoMx_);
    return srvText_;
}

void Receiver::sendPing() {
    uint8_t pkt[sizeof(Header) + 8];
    Header h{};
    h.magic = kMagic;
    h.type = PKT_PING;
    h.len = 8;
    const uint64_t t = (uint64_t)nowUs();
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), &t, 8);
    sendto(sock_, pkt, sizeof(pkt), 0, (sockaddr*)&server_, sizeof(server_));
}

void Receiver::sendStats() {
    ClientStats st{};
    st.rxPackets = stRxPkts_;
    st.rxBytes = stRxBytes_;
    st.lostPackets = stLost_;
    st.fecRecovered = stFec_;
    st.nackSent = stNack_;
    st.retransRecv = stRetrans_;
    st.framesOk = stOk_;
    st.framesLost = stLostFrames_;
    st.freezeMs = freezeMs_.exchange(0);
    st.rttMs = rttMs_;
    st.jitterMs = jitterMs_;
    st.latencyMs = latencyMs_;
    st.decodeMs = decodeMs_;
    st.linkMbps = (int16_t)wifiLink_;
    st.rssi = (int16_t)wifiRssi_;
    st.freqMHz = (int16_t)wifiFreq_;
    stRxPkts_ = stRxBytes_ = stLost_ = stFec_ = stNack_ = stRetrans_ = stOk_ = stLostFrames_ = 0;
    {
        std::lock_guard<std::mutex> lk(infoMx_);
        last_ = st;
    }
    uint8_t pkt[sizeof(Header) + sizeof(ClientStats)];
    Header h{};
    h.magic = kMagic;
    h.type = PKT_STATS;
    h.len = sizeof(ClientStats);
    memcpy(pkt, &h, sizeof(h));
    memcpy(pkt + sizeof(h), &st, sizeof(st));
    sendto(sock_, pkt, sizeof(pkt), 0, (sockaddr*)&server_, sizeof(server_));
}

void Receiver::loop() {
    std::vector<uint8_t> buf(2048);
    int64_t lastHello = 0;
    while (run_) {
        int64_t t = nowMs();
        if (t - lastHello >= 1000) {
            lastHello = t;
            Header h{};
            h.magic = kMagic;
            h.type = PKT_HELLO;
            sockaddr_in to{};
            if (haveServer_) {
                to = server_;
            } else {
                to.sin_family = AF_INET;
                to.sin_port = htons(kPort);
                to.sin_addr.s_addr = htonl(INADDR_BROADCAST);
            }
            sendto(sock_, &h, sizeof(h), 0, (sockaddr*)&to, sizeof(to));
        }
        sockaddr_in from{};
        socklen_t fl = sizeof(from);
        int n = recvfrom(sock_, buf.data(), buf.size(), 0, (sockaddr*)&from, &fl);
        if (n >= (int)sizeof(Header)) onPacket(buf.data(), n, from);
        if (haveServer_ && lastSrvRxUs_ && nowUs() - lastSrvRxUs_ > 3000000) {
            // 3 s sem nada do servidor: volta a procurar por broadcast (o PC pode ter mudado de IP ou reiniciado)
            haveServer_ = false;
            lastSrvRxUs_ = 0;
            resetStream("servidor sem resposta ha 3 s");
            lastHello = 0;
        }
        if (haveServer_) {
            const int64_t u = nowUs();
            if (u - lastPingUs_ > 500000) { lastPingUs_ = u; sendPing(); }
            if (u - lastStatsUs_ > 500000) { lastStatsUs_ = u; sendStats(); }
            service();
        }
    }
}

void Receiver::tryRecover(Pending& f, int g) {
    if (g >= (int)f.parity.size() || f.parity[g].empty()) return;
    const int first = g * kFecGroup, last = std::min(first + kFecGroup, f.dataCount);
    int missing = -1, count = 0;
    for (int i = first; i < last; ++i)
        if (!f.have[i]) { missing = i; ++count; }
    if (count != 1) return;
    uint8_t* dst = f.data.data() + (size_t)missing * kPayload;
    memcpy(dst, f.parity[g].data(), kPayload);
    for (int i = first; i < last; ++i) {
        if (i == missing) continue;
        const uint8_t* src = f.data.data() + (size_t)i * kPayload;
        for (int k = 0; k < kPayload; ++k) dst[k] ^= src[k];
    }
    f.have[missing] = 1;
    ++f.got;
}

// Servidor sumiu ou reiniciou (ex.: troca de resolucao no PC): esquece o stream antigo e procura de novo.
void Receiver::resetStream(const char* why) {
    LOG("Conexao: %s - reiniciando o stream", why);
    pend_.clear();
    anyDelivered_ = false;
    haveTransit_ = false;
    {
        std::lock_guard<std::mutex> lk(qMx_);
        q_.clear();
    }
    lastIdrMs_ = 0;
    waitKey_ = true;  // o decodificador ainda tem as referencias do stream antigo: so recomeca num keyframe
    reconnects_++;
}

void Receiver::onPacket(const uint8_t* p, int n, const sockaddr_in& from) {
    Header h;
    memcpy(&h, p, sizeof(h));
    if (h.magic != kMagic) return;
    if (haveServer_ && from.sin_addr.s_addr == server_.sin_addr.s_addr) lastSrvRxUs_ = nowUs();
    if (h.type == PKT_AUDIO) {
        if (haveServer_ && h.dataCount > 0 && n >= (int)sizeof(Header) + h.len)
            audio_.push((const int16_t*)(p + sizeof(Header)), h.len / (2 * h.dataCount), h.dataCount, (int)h.frameBytes);
        return;
    }
    if (n < (int)sizeof(Header) + h.len) return;
    if (h.type == PKT_STATUS) {
        std::lock_guard<std::mutex> lk(infoMx_);
        status_.valid = true;
        status_.posMs = h.frameId;
        status_.durMs = h.frameBytes;
        status_.flags = h.flags;
        status_.name.assign((const char*)p + sizeof(Header), h.len);
        status_.seq++;
        return;
    }
    if (h.type == PKT_CFG && h.len >= sizeof(StreamCfg)) {
        std::lock_guard<std::mutex> lk(infoMx_);
        memcpy(&cfg_, p + sizeof(Header), sizeof(StreamCfg));
        cfgValid_ = true;
        cfgSeq_++;
        return;
    }
    if (h.type == PKT_AMBIENT) { onAmbient(h, p + sizeof(Header)); return; }
    if (h.type == PKT_LIST) { onList(h, p + sizeof(Header)); return; }
    if (h.type == PKT_SUB) { std::lock_guard<std::mutex> lk(infoMx_); subAsm_.add(h, p + sizeof(Header)); return; }
    if (h.type == PKT_SUBTRACKS) { std::lock_guard<std::mutex> lk(infoMx_); tracksAsm_.add(h, p + sizeof(Header)); return; }
    if (h.type == PKT_OUTPAINT) { std::lock_guard<std::mutex> lk(infoMx_); opAsm_.add(h, p + sizeof(Header)); return; }
    if (h.type == PKT_PONG && h.len >= 16) {
        uint64_t cli, srv;
        memcpy(&cli, p + sizeof(Header), 8);
        memcpy(&srv, p + sizeof(Header) + 8, 8);
        const double now = (double)nowUs();
        const double rtt = (now - (double)cli) / 1000.0;
        if (rtt >= 0 && rtt < 1000) {
            rttMs_ = rttMs_ == 0 ? (float)rtt : rttMs_ * 0.8f + (float)rtt * 0.2f;
            // offset do relogio: usa a medicao com menor RTT recente (mais precisa)
            bestRtt_ = std::min(bestRtt_ * 1.02 + 0.05, rtt);
            if (rtt <= bestRtt_ + 0.5 || !offsetValid_) {
                offsetMs_ = ((double)srv - (now - rtt * 500.0)) / 1000.0;
                offsetValid_ = true;
            }
        }
        return;
    }
    if (h.type == PKT_SRVSTATS) {
        std::lock_guard<std::mutex> lk(infoMx_);
        srvAsm_.add(h, p + sizeof(Header));
        if (srvAsm_.ready) { srvText_ = srvAsm_.out; srvAsm_.ready = false; srvAsm_.id = 0xffffffff; srvAsm_.got = 0; }
        return;
    }
    if (h.type != PKT_VIDEO && h.type != PKT_PARITY) return;
    if (!haveServer_) {
        server_ = from;
        haveServer_ = true;
        lastSrvRxUs_ = nowUs();
        char ip[32];
        inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
        LOG("Servidor encontrado: %s", ip);
        lastIdrMs_ = 0;
        requestIdr();
    }
    if (h.dataCount == 0 || h.len > kPayload || n < (int)sizeof(Header) + h.len) return;
    // numeracao recomecou bem para tras: o servidor foi reiniciado
    if (anyDelivered_ && !(h.flags & FLAG_RETRANS) && (int32_t)(h.frameId - lastDelivered_) < -600) {
        resetStream("servidor reiniciado");
        requestIdr();
    }
    ++stRxPkts_;
    stRxBytes_ += n;
    if (h.flags & FLAG_RETRANS) ++stRetrans_;
    if (anyDelivered_ && (int32_t)(h.frameId - lastDelivered_) <= 0) return;  // ja entregue / desistido

    const int64_t u = nowUs();
    Pending& f = pend_[h.frameId];
    if (f.data.empty()) {
        f.bytes = h.frameBytes;
        f.dataCount = h.dataCount;
        f.data.assign((size_t)f.dataCount * kPayload, 0);
        f.have.assign(f.dataCount, 0);
        f.parity.resize((f.dataCount + kFecGroup - 1) / kFecGroup);
        f.firstUs = u;
        f.capMs = h.reserved;
        f.w = h.streamW;
        f.h = h.streamH;
        f.fmt = (uint8_t)(h.flags & kFmtFlags);
        // jitter (RFC 3550): variacao do tempo de transito entre frames
        if (offsetValid_) {
            const int64_t transit = (int64_t)(u / 1000) - (int64_t)h.reserved;
            if (haveTransit_) {
                int d = (int)((transit - lastTransit_) & 0xFFFF);
                if (d > 32768) d -= 65536;
                jitterMs_ += (fabsf((float)d) - jitterMs_) / 16.f;
            }
            lastTransit_ = transit;
            haveTransit_ = true;
        }
    }
    f.lastUs = u;
    if (h.flags & FLAG_KEYFRAME) f.key = true;
    if (h.flags & FLAG_RECOVERY) f.recovery = true;
    if (h.streamW && h.streamH) {
        streamW_ = h.streamW; streamH_ = h.streamH;
        mono_ = (h.flags & FLAG_MONO) != 0;
        fmt_ = (uint8_t)(h.flags & kFmtFlags);
    }
    const uint8_t* payload = p + sizeof(Header);

    int g;
    if (h.type == PKT_VIDEO) {
        if (h.idx >= f.dataCount) return;
        if (!f.have[h.idx]) {
            memcpy(f.data.data() + (size_t)h.idx * kPayload, payload, h.len);
            f.have[h.idx] = 1;
            ++f.got;
        }
        g = h.idx / kFecGroup;
    } else {
        g = h.idx;
        if (g >= (int)f.parity.size()) return;
        if (f.parity[g].empty()) f.parity[g].assign(payload, payload + kPayload);
    }
    if (f.got < f.dataCount) {
        const int before = f.got;
        tryRecover(f, g);
        stFec_ += f.got - before;
    }
}

// Entrega os frames completos em ordem; pede reenvio do que falta; desiste depois do prazo.
void Receiver::service() {
    const int64_t u = nowUs();
    // primeiro frame: comeca pelo menor completo
    if (!anyDelivered_) {
        for (auto& kv : pend_)
            if (kv.second.got == kv.second.dataCount && (!waitKey_ || kv.second.key)) {
                lastDelivered_ = kv.first - 1;
                anyDelivered_ = true;
                waitKey_ = false;
                break;
            }
        if (!anyDelivered_ && waitKey_ && pend_.size() > 120) pend_.erase(pend_.begin());  // nao acumula sem fim
        if (!anyDelivered_) return;
    }
    for (;;) {
        auto it = pend_.find(lastDelivered_ + 1);
        if (it == pend_.end() || it->second.got < it->second.dataCount) break;
        deliver(it->first, it->second);
    }
    // limpa o que ja passou
    while (!pend_.empty() && (int32_t)(pend_.begin()->first - lastDelivered_) <= 0) pend_.erase(pend_.begin());
    if (pend_.empty()) return;

    const int64_t rttUs = (int64_t)(std::max(rttMs_, 2.f) * 1000.f);
    const int64_t deadline = std::max<int64_t>(30000, 3 * rttUs + 10000);
    const uint32_t newest = pend_.rbegin()->first;
    for (auto& kv : pend_) {
        Pending& f = kv.second;
        if (f.got >= f.dataCount) continue;
        // fim do frame: ja chegou pacote de um frame mais novo, ou silencio de 3 ms
        const bool ended = kv.first != newest || u - f.lastUs > 3000;
        if (ended && f.nacks < 3 && u - f.nackUs > std::max<int64_t>(4000, rttUs * 3 / 2)) sendNack(kv.first, f);
    }
    // o proximo esperado (talvez nem visto) estourou o prazo: desiste dele
    const uint32_t expected = lastDelivered_ + 1;
    auto it = pend_.find(expected);
    const int64_t since = it != pend_.end() ? it->second.firstUs : pend_.begin()->second.firstUs;
    if (u - since > deadline) declareLost(expected);
}

void Receiver::sendNack(uint32_t id, Pending& f) {
    std::vector<uint16_t> miss;
    const int groups = (int)f.parity.size();
    for (int g = 0; g < groups; ++g) {
        const int first = g * kFecGroup, last = std::min(first + kFecGroup, f.dataCount);
        int missing = 0;
        for (int i = first; i < last; ++i) missing += !f.have[i];
        if (missing == 0) continue;
        if (missing == 1 && !f.parity[g].empty()) continue;  // a paridade resolve (ja teria resolvido)
        for (int i = first; i < last; ++i) if (!f.have[i]) miss.push_back((uint16_t)i);
    }
    if (miss.empty()) return;
    stLost_ += f.nacks == 0 ? (uint32_t)miss.size() : 0;
    const size_t maxPer = 600;
    for (size_t off = 0; off < miss.size(); off += maxPer) {
        const size_t cnt = std::min(maxPer, miss.size() - off);
        uint8_t pkt[sizeof(Header) + maxPer * 2];
        Header h{};
        h.magic = kMagic;
        h.type = PKT_NACK;
        h.frameId = id;
        h.len = (uint16_t)(cnt * 2);
        memcpy(pkt, &h, sizeof(h));
        memcpy(pkt + sizeof(h), miss.data() + off, cnt * 2);
        sendto(sock_, pkt, sizeof(h) + cnt * 2, 0, (sockaddr*)&server_, sizeof(server_));
    }
    stNack_ += (uint32_t)miss.size();
    f.nacks++;
    f.nackUs = nowUs();
}

void Receiver::declareLost(uint32_t id) {
    ++stLostFrames_;
    lastDelivered_ = id;
    pend_.erase(id);
    loss_ = true;
    // avisa o servidor: ele deixa de usar esse frame como referencia (sem precisar de IDR)
    Header h{};
    h.magic = kMagic;
    h.type = PKT_LOSS;
    h.frameId = id;
    sendto(sock_, &h, sizeof(h), 0, (sockaddr*)&server_, sizeof(server_));
}

void Receiver::deliver(uint32_t id, Pending& f) {
    Frame fr;
    fr.au.assign(f.data.begin(), f.data.begin() + std::min<size_t>(f.bytes, f.data.size()));
    fr.key = f.key;
    fr.recovery = f.recovery;
    fr.capMs = f.capMs;
    fr.w = f.w;
    fr.h = f.h;
    fr.fmt = f.fmt;
    lastDelivered_ = id;
    ++stOk_;
    {
        std::lock_guard<std::mutex> lk(qMx_);
        if (q_.size() >= 10) {  // decodificador muito atrasado (~160 ms): descarta e pede um quadro completo
            q_.clear();
            loss_ = true;
            lastIdrMs_ = 0;
            requestIdr();
        }
        q_.push_back(std::move(fr));
    }
    qCv_.notify_one();
}
