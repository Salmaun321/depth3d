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
    PKT_AMBIENT = 21,  // servidor -> cliente: cores das bordas (64x36 RGB) em fatias; frameId = seq
    PKT_STATUS  = 22,  // servidor -> cliente: estado do player (frameId = posicao ms, frameBytes = duracao ms)
    PKT_LIST    = 23,  // servidor -> cliente: listagem de pasta (texto), frameId = id do pedido, em fatias
    PKT_SUB     = 24,  // servidor -> cliente: legenda atual (frameId = id da legenda), em fatias
    PKT_SUBTRACKS = 25,  // servidor -> cliente: lista de faixas de legenda (texto), em fatias
    PKT_CFG     = 26,  // servidor -> cliente: StreamCfg atual (1x por segundo e apos mudancas)
    PKT_OUTPAINT = 27, // servidor -> cliente: tela gerada pela IA em volta da imagem (em fatias):
                       //   float rect[4] (conteudo dentro da tela, 0..1) + uint32 lado (128..512) + lado*lado RGB
    PKT_PING    = 30,  // cliente -> servidor: payload = uint64 tempo do cliente (us)
    PKT_PONG    = 31,  // servidor -> cliente: payload = uint64 tempo do cliente + uint64 tempo do servidor (us)
    PKT_STATS   = 32,  // cliente -> servidor: ClientStats
    PKT_SRVSTATS = 33, // servidor -> cliente: texto com os tempos do servidor
    PKT_NACK    = 34,  // cliente -> servidor: frameId + lista de indices (uint16) de pacotes perdidos
    PKT_LOSS    = 35,  // cliente -> servidor: frame perdido de vez (frameId) -> recuperacao de referencia
};

// Estatisticas que o Pico envia a cada 0,5 s (valores do ultimo intervalo, exceto os medios).
#pragma pack(push, 1)
struct ClientStats {
    uint32_t rxPackets, rxBytes;   // recebidos no intervalo
    uint32_t lostPackets;          // pacotes de dados que nao chegaram (antes da correcao)
    uint32_t fecRecovered;         // recuperados pela paridade
    uint32_t nackSent, retransRecv;
    uint32_t framesOk, framesLost; // frames entregues / perdidos de vez
    uint32_t freezeMs;             // tempo congelado esperando recuperacao
    float rttMs, jitterMs, latencyMs, decodeMs;
    int16_t linkMbps, rssi, freqMHz, reserved;
};
#pragma pack(pop)

// Conteudo de PKT_SUB: SubHeader seguido de texto UTF-8 (SUB_TEXT) ou de retangulos (SUB_BITMAP):
//   por retangulo: uint16 x, y, w, h normalizados (0..65535 do quadro do video), uint16 pw, ph (pixels),
//   paleta 256 x RGBA, pw*ph indices (8 bits).
enum : uint8_t { SUB_NONE = 0, SUB_TEXT = 1, SUB_BITMAP = 2 };
#pragma pack(push, 1)
struct SubHeader { uint8_t type; uint8_t rects; uint16_t reserved; };
#pragma pack(pop)

// Extensao ambiente: imagem pequena das bordas do conteudo.
constexpr int kAmbW = 64, kAmbH = 36, kAmbRowsPerPkt = 7;

// Status
// ST_INPUT_FULL (com ST_INPUT_SBS): area de trabalho em Full SBS (cada olho com a proporcao inteira).
// ST_SPLAT: o servidor esta mostrando uma cena de gaussian splats (os analogicos movem a camera).
enum : uint8_t { ST_PLAYER = 1, ST_PAUSED = 2, ST_INPUT_SBS = 4, ST_INPUT_OU = 8, ST_INPUT_GAME = 16, ST_GAME_LIVE = 32,
                 ST_INPUT_FULL = 64, ST_SPLAT = 128 };
enum : uint32_t { SPLAT_BTN_RESET = 1, SPLAT_BTN_UP = 2 };  // volta a camera inicial; troca o eixo "para cima" da cena

enum : uint16_t {
    CMD_TOGGLE_2D  = 1,  // alterna 2D/3D
    CMD_PLAY_PAUSE = 2,  // player: play/pause
    CMD_SEEK       = 3,  // player: pular N segundos (argumento com sinal)
    CMD_LIST       = 4,  // pede a listagem de uma pasta (payload = caminho UTF-8, frameId = id do pedido)
    CMD_OPEN       = 5,  // abre um arquivo no player (payload = caminho UTF-8)
    CMD_DESKTOP    = 6,  // fecha o player e volta para a area de trabalho
    CMD_SUB_LIST   = 7,  // pede a lista de faixas de legenda (frameId = id do pedido)
    CMD_SUB_SET    = 8,  // escolhe a faixa de legenda (frameId = indice; -1 = desligada)
    CMD_RESUME     = 9,  // volta ao ultimo video, no ponto em que parou
    CMD_INPUT_MODE = 10, // area de trabalho: 0 = 2D (IA), 1 = Half SBS, 2 = ja em cima/embaixo, 3 = jogo (depth do ReShade),
                         //                   4 = Full SBS
    CMD_SET_CFG    = 11, // payload = StreamCfg (ajustes 3D e de stream feitos no Pico)
    CMD_GLOBE      = 12, // (nao usado mais)
    CMD_PIC        = 13, // payload = PicCfg: ajustes de imagem aplicados no PC antes do NVENC
    CMD_SET_VIDEO  = 14, // payload = VideoMode: resolucao e fps do stream (o servidor se reinicia sozinho, ~5 s)
    CMD_SPLAT_INPUT = 15, // modo splat: payload = 4 floats (analogicos lx, ly, rx, ry); frameId = botoes (SPLAT_BTN_*)
};

// Ajustes de imagem do Pico, aplicados pela GPU do PC na imagem final (o Pico so exibe).
#pragma pack(push, 1)
struct VideoMode { uint16_t w, h, fps, reserved; };

struct PicCfg {
    float bright;    // -0.5 .. 0.5
    float contrast;  // 0.5 .. 1.5
    float sat;       // 0 .. 2
    float gamma;     // 0.6 .. 1.6
    float sharp;     // nitidez 0 .. 1
    float feather;   // borda suave: largura em alturas do olho (0 = desligada)
    float crop;      // barras pretas cortadas em cima/embaixo (fracao da altura da area util)
    uint32_t reserved;
};
#pragma pack(pop)

// Ajustes 3D / stream controlaveis pelo Pico (o servidor e a referencia e reenvia os valores atuais).
#pragma pack(push, 1)
struct StreamCfg {
    float disp;       // forca 3D (paralaxe maxima em pixels por olho)
    float conv;       // convergencia: profundidade no plano da tela (0 = longe .. 1 = perto)
    float curve;      // jogo: curva de profundidade (0.1 .. 2)
    uint8_t swap;     // olhos invertidos
    uint8_t proj;     // projecao pedida: 0 = automatica, 1 = plana, 2 = VR180, 3 = VR360
    uint8_t autoRate; // bitrate automatico
    uint8_t passthrough; // player: envia o video original do arquivo quando o Pico consegue decodificar
    uint16_t mbps;    // bitrate maximo (fixo se autoRate = 0)
    uint16_t curMbps; // servidor -> cliente: bitrate em uso agora (0 = video original, sem recodificar)
    uint8_t projOn;   // servidor -> cliente: projecao em uso agora (0 = plana, 1 = VR180, 2 = VR360)
    uint8_t fps;      // servidor -> cliente: fps do stream
    uint16_t streamW; // servidor -> cliente: resolucao do stream (SBS inteiro)
    uint8_t layout;   // player: formato do arquivo pedido (0 = auto, 1 = 2D, 2 = Full SBS, 3 = Half SBS,
                      //         4 = cima/embaixo, 5 = cima/embaixo comprimido)
    uint8_t layoutOn; // servidor -> cliente: formato em uso no player (1..5 como acima; 0 = fora do player)
    uint16_t streamH;
};
#pragma pack(pop)

// MONO: mesma imagem nos dois olhos. RECOVERY: primeiro frame que referencia so frames validos apos uma perda.
// RETRANS: pacote reenviado. Header.reserved (em video) = horario da captura no servidor (ms, modulo 65536).
// Video original do arquivo (passthrough): H264 = codec H.264 (senao HEVC); OU = olhos em cima/embaixo (senao lado a lado);
// FILE = bitstream de arquivo (pode ter B-frames: o Pico nao usa o modo de baixa latencia); HALF = olhos comprimidos (meia resolucao).
enum : uint8_t { FLAG_KEYFRAME = 1, FLAG_MONO = 2, FLAG_RECOVERY = 4, FLAG_RETRANS = 8,
                 FLAG_H264 = 16, FLAG_OU = 32, FLAG_FILE = 64, FLAG_HALF = 128 };
constexpr uint8_t kFmtFlags = FLAG_MONO | FLAG_H264 | FLAG_OU | FLAG_FILE | FLAG_HALF;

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
