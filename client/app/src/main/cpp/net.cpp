#include "net.h"
#include "protocol.h"
#include <android/log.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstring>

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "Depth3D", __VA_ARGS__)
using namespace proto;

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
    timeval tv{0, 100000};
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

void Receiver::sendCommand(uint16_t cmd, int32_t arg, const void* payload, int len) {
    if (!haveServer_) return;
    if (len < 0 || len > 1400) len = 0;
    uint8_t pkt[sizeof(Header) + 1400];
    Header h{};
    h.magic = kMagic;
    h.type = PKT_CMD;
    h.idx = cmd;
    h.frameId = (uint32_t)arg;
    h.len = (uint16_t)len;
    memcpy(pkt, &h, sizeof(h));
    if (len) memcpy(pkt + sizeof(h), payload, len);
    sendto(sock_, pkt, sizeof(h) + len, 0, (sockaddr*)&server_, sizeof(server_));
}

void Receiver::onChunk(Chunked& c, const Header& h, const uint8_t* payload) {
    if (h.dataCount == 0 || h.idx >= h.dataCount || h.frameBytes > (uint32_t)h.dataCount * kPayload) return;
    if (c.seq != h.frameId || c.count != h.dataCount) {
        c.seq = h.frameId;
        c.count = h.dataCount;
        c.got = 0;
        c.data.assign(h.frameBytes, 0);
        c.have.assign(h.dataCount, 0);
    }
    if (c.have[h.idx]) return;
    const size_t off = (size_t)h.idx * kPayload;
    const size_t n = std::min<size_t>(h.len, c.data.size() > off ? c.data.size() - off : 0);
    if (n) memcpy(c.data.data() + off, payload, n);
    c.have[h.idx] = 1;
    if (++c.got == c.count) {
        c.done = c.data;
        c.doneSeq = c.seq;
    }
}

uint32_t Receiver::ambient(std::vector<uint8_t>& out) {
    std::lock_guard<std::mutex> lk(auxMx_);
    out = amb_.done;
    return amb_.doneSeq;
}
uint32_t Receiver::listing(std::string& out) {
    std::lock_guard<std::mutex> lk(auxMx_);
    out.assign(list_.done.begin(), list_.done.end());
    return list_.doneSeq;
}
uint32_t Receiver::subTracks(std::string& out) {
    std::lock_guard<std::mutex> lk(auxMx_);
    out.assign(subs_.done.begin(), subs_.done.end());
    return subs_.doneSeq;
}
uint32_t Receiver::status(StatusMsg& out) {
    std::lock_guard<std::mutex> lk(auxMx_);
    out = status_;
    return statusSeq_;
}

bool Receiver::serverMs(uint32_t& out) const {
    if (rtt_ < 0) return false;
    out = (uint32_t)(nowMs() + offset_.load());
    return true;
}

bool Receiver::pop(std::vector<uint8_t>& au, bool& key, uint16_t& capMs, int timeoutMs) {
    std::unique_lock<std::mutex> lk(qMx_);
    if (!qCv_.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return !q_.empty() || !run_; }))
        return false;
    if (q_.empty()) return false;
    au = std::move(q_.front().data);
    key = q_.front().key;
    capMs = q_.front().capMs;
    q_.pop_front();
    return true;
}

void Receiver::loop() {
    std::vector<uint8_t> buf(2048);
    int64_t lastHello = 0;
    while (run_) {
        int64_t t = nowMs();
        if (t - lastHello >= 1000) {
            lastHello = t;
            if (haveServer_) {  // ping para sincronizar os relogios (medicao de latencia)
                Header pg{};
                pg.magic = kMagic;
                pg.type = PKT_PING;
                pg.frameId = (uint32_t)t;
                sendto(sock_, &pg, sizeof(pg), 0, (sockaddr*)&server_, sizeof(server_));
            }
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

void Receiver::onPacket(const uint8_t* p, int n, const sockaddr_in& from) {
    Header h;
    memcpy(&h, p, sizeof(h));
    if (h.magic != kMagic) return;
    if (!haveServer_) {
        server_ = from;
        haveServer_ = true;
        char ip[32];
        inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
        LOG("Servidor encontrado: %s", ip);
        lastIdrMs_ = 0;
        requestIdr();
    }
    if (h.type == PKT_PONG) {
        const int64_t t = nowMs();
        const int rtt = (int)(uint32_t)((uint32_t)t - h.frameId);
        if (rtt >= 0 && rtt < 1000) {
            // fica com a medida de menor ida e volta (a mais precisa), renovada a cada 10 s
            if (rtt <= bestRtt_ || t - bestRttT_ > 10000) {
                bestRtt_ = rtt;
                bestRttT_ = t;
                offset_ = (int64_t)h.frameBytes + rtt / 2 - (int64_t)(uint32_t)t;
            }
            rtt_ = rtt;
        }
        return;
    }
    if (h.type == PKT_AUDIO) {
        if (haveServer_ && h.dataCount > 0 && n >= (int)sizeof(Header) + h.len)
            audio_.push((const int16_t*)(p + sizeof(Header)), h.len / (2 * h.dataCount), h.dataCount, (int)h.frameBytes);
        return;
    }
    if (h.type == PKT_AMBIENT || h.type == PKT_LIST || h.type == PKT_SUBTRACKS || h.type == PKT_STATUS) {
        if (n < (int)sizeof(Header) + h.len) return;
        std::lock_guard<std::mutex> lk(auxMx_);
        const uint8_t* pl = p + sizeof(Header);
        if (h.type == PKT_STATUS) {
            if (h.len >= sizeof(StatusMsg)) { memcpy(&status_, pl, sizeof(StatusMsg)); ++statusSeq_; }
        } else {
            onChunk(h.type == PKT_AMBIENT ? amb_ : (h.type == PKT_LIST ? list_ : subs_), h, pl);
        }
        return;
    }
    if (h.type != PKT_VIDEO && h.type != PKT_PARITY) return;
    // servidor reiniciado (numeracao recomecou): esquece o estado anterior
    if (anyDelivered_ && ((int32_t)(h.frameId - lastDelivered_) < -200 ||
                         ((int32_t)(h.frameId - lastDelivered_) < -3 && (h.flags & FLAG_KEYFRAME)))) {
        LOG("Servidor reiniciado: reconectando");
        pend_.clear();
        anyDelivered_ = false;
        loss_ = true;
        lastIdrMs_ = 0;
        requestIdr();
    }
    if (anyDelivered_ && (int32_t)(h.frameId - lastDelivered_) <= 0) return;
    if (h.dataCount == 0 || h.len > kPayload || n < (int)sizeof(Header) + h.len) return;

    Pending& f = pend_[h.frameId];
    if (f.data.empty()) {
        f.bytes = h.frameBytes;
        f.dataCount = h.dataCount;
        f.data.assign((size_t)f.dataCount * kPayload, 0);
        f.have.assign(f.dataCount, 0);
        f.parity.resize((f.dataCount + kFecGroup - 1) / kFecGroup);
    }
    if (h.flags & FLAG_KEYFRAME) f.key = true;
    f.capMs = h.reserved;
    if (h.streamW && h.streamH) { streamW_ = h.streamW; streamH_ = h.streamH; mono_ = (h.flags & FLAG_MONO) != 0; }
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
    if (f.got < f.dataCount) tryRecover(f, g);
    if (f.got < f.dataCount) {
        // Descarta frames incompletos muito antigos.
        while (!pend_.empty() && (int32_t)(h.frameId - pend_.begin()->first) > 3) pend_.erase(pend_.begin());
        return;
    }

    // Frame completo.
    const uint32_t id = h.frameId;
    if (anyDelivered_ && id != lastDelivered_ + 1) { loss_ = true; requestIdr(); }  // perda irrecuperavel
    std::vector<uint8_t> au(f.data.begin(), f.data.begin() + std::min<size_t>(f.bytes, f.data.size()));
    const bool key = f.key;
    const uint16_t capMs = f.capMs;
    ++framesRx_;
    lastDelivered_ = id;
    anyDelivered_ = true;
    while (!pend_.empty() && (int32_t)(id - pend_.begin()->first) >= 0) pend_.erase(pend_.begin());

    {
        std::lock_guard<std::mutex> lk(qMx_);
        if (q_.size() >= 4) {  // decodificador atrasado: descarta e pede IDR
            q_.clear();
            loss_ = true;
            requestIdr();
        }
        q_.push_back(Au{std::move(au), key, capMs});
    }
    qCv_.notify_one();
}
