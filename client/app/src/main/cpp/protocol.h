// Protocolo compartilhado entre o servidor (PC) e o cliente (Pico 4).
// Mantenha este arquivo identico em server/ e client/.
#pragma once
#include <cstdint>

namespace proto {

constexpr uint16_t kMagic    = 0x3D5B;
constexpr uint16_t kPort     = 9944;   // porta UDP do servidor
constexpr int      kPayload  = 1400;   // bytes de video por pacote (cabe no MTU 1500)
constexpr int      kFecGroup = 10;     // 1 pacote de paridade XOR a cada 10 de dados

constexpr int kDefaultW = 7680;        // Full SBS padrao: 3840x2160 por olho
constexpr int kDefaultH = 2160;
constexpr int kMaxW = 7680;            // limite do app no Pico
constexpr int kMaxH = 2160;

enum : uint8_t {
    PKT_VIDEO   = 1,   // servidor -> cliente: fatia de um frame HEVC
    PKT_PARITY  = 2,   // servidor -> cliente: paridade XOR de um grupo
    PKT_HELLO   = 10,  // cliente -> servidor: descoberta / keepalive (1x por segundo)
    PKT_IDR_REQ = 11,  // cliente -> servidor: pede um keyframe (IDR)
    PKT_CMD     = 12,  // cliente -> servidor: comando (idx = CMD_*, frameId = argumento int32)
    PKT_AUDIO   = 20,  // servidor -> cliente: PCM s16 intercalado (frameBytes = taxa, dataCount = canais)
};

enum : uint16_t {
    CMD_TOGGLE_2D  = 1,  // alterna 2D/3D
    CMD_PLAY_PAUSE = 2,  // player: play/pause
    CMD_SEEK       = 3,  // player: pular N segundos (argumento com sinal)
};

enum : uint8_t { FLAG_KEYFRAME = 1, FLAG_MONO = 2 };  // MONO: mesma imagem nos dois olhos

#pragma pack(push, 1)
struct Header {
    uint16_t magic;
    uint8_t  type;
    uint8_t  flags;
    uint32_t frameId;
    uint32_t frameBytes;  // tamanho total do frame HEVC
    uint16_t idx;         // VIDEO: indice do pacote; PARITY: indice do grupo
    uint16_t dataCount;   // numero de pacotes de dados do frame
    uint16_t len;         // bytes validos de payload neste pacote
    uint16_t streamW;     // resolucao do stream SBS (o Pico se adapta sozinho)
    uint16_t streamH;
    uint16_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 24, "Header deve ter 24 bytes");

}  // namespace proto
