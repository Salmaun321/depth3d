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

bool Receiver::pop(std::vector<uint8_t>& au, bool& key, int timeoutMs) {
    std::unique_lock<std::mutex> lk(qMx_);
    if (!qCv_.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return !q_.empty() || !run_; }))
        return false;
    if (q_.empty()) return false;
    au = std::move(q_.front().first);
    key = q_.front().second;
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
    if (h.type == PKT_AMBIENT) { onAmbient(h, p + sizeof(Header)); return; }
    if (h.type == PKT_LIST) { onList(h, p + sizeof(Header)); return; }
    if (h.type == PKT_SUB) { std::lock_guard<std::mutex> lk(infoMx_); subAsm_.add(h, p + sizeof(Header)); return; }
    if (h.type == PKT_SUBTRACKS) { std::lock_guard<std::mutex> lk(infoMx_); tracksAsm_.add(h, p + sizeof(Header)); return; }
    if (h.type != PKT_VIDEO && h.type != PKT_PARITY) return;
    if (!haveServer_) {
        server_ = from;
        haveServer_ = true;
        char ip[32];
        inet_ntop(AF_INET, &from.sin_addr, ip, sizeof(ip));
        LOG("Servidor encontrado: %s", ip);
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
        q_.emplace_back(std::move(au), key);
    }
    qCv_.notify_one();
}
