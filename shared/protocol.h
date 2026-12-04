// Protocolo compartilhado entre o servidor (PC) e o cliente (Pico 4).
// Mantenha este arquivo identico em shared/ e client/app/src/main/cpp/.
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

// Extensao ambiente: panorama equiretangular (RGB 8 bits) gerado na GPU do PC, 2:1, de 128x64 a 1024x512.
constexpr int kAmbMaxW = 1024;
constexpr int kAmbMaxH = 512;
inline int ambWidth(int res) { return 128 << (res < 0 ? 0 : (res > 3 ? 3 : res)); }

enum : uint8_t {
    PKT_VIDEO     = 1,   // servidor -> cliente: fatia de um frame HEVC
    PKT_PARITY    = 2,   // servidor -> cliente: paridade XOR de um grupo
    PKT_HELLO     = 10,  // cliente -> servidor: descoberta / keepalive (1x por segundo)
    PKT_IDR_REQ   = 11,  // cliente -> servidor: pede um keyframe (IDR)
    PKT_CMD       = 12,  // cliente -> servidor: comando (idx = CMD_*, frameId = argumento int32, payload opcional)
    PKT_AUDIO     = 20,  // servidor -> cliente: PCM s16 intercalado (frameBytes = taxa, dataCount = canais)
    PKT_AMBIENT   = 21,  // servidor -> cliente: AmbientHdr + RGB kAmbW x kAmbH (em fatias)
    PKT_STATUS    = 22,  // servidor -> cliente: StatusMsg (4x por segundo)
    PKT_LIST      = 23,  // servidor -> cliente: listagem de pasta, texto UTF-8 (em fatias)
    PKT_SUBTRACKS = 25,  // servidor -> cliente: faixas de legenda, texto UTF-8 (em fatias)
    PKT_PING      = 30,  // cliente -> servidor: frameId = relogio do Pico (ms)
    PKT_PONG      = 31,  // servidor -> cliente: frameId = eco, frameBytes = relogio do PC (ms)
};

// Pacotes "em fatias" (AMBIENT, LIST, SUBTRACKS): frameId = sequencia, idx = fatia, dataCount = n de fatias,
// frameBytes = tamanho total; cada fatia carrega ate kPayload bytes na posicao idx * kPayload.

enum : uint16_t {
    CMD_TOGGLE_2D  = 1,   // alterna 2D/3D
    CMD_PLAY_PAUSE = 2,   // player: play/pause
    CMD_SEEK       = 3,   // player: pular N segundos (argumento com sinal)
    CMD_LIST       = 4,   // payload = caminho (UTF-8, "" = pastas raiz)
    CMD_OPEN       = 5,   // payload = caminho do arquivo de video
    CMD_DESKTOP    = 6,   // vai para a area de trabalho (o video fica pausado)
    CMD_SUB_SET    = 8,   // argumento = faixa de legenda (-1 = desligada)
    CMD_RESUME     = 9,   // volta ao video que estava pausado
    CMD_PIC        = 13,  // payload = PicCfg
    CMD_STOP_VIDEO = 14,  // fecha o video e volta a area de trabalho
    CMD_INPUT_MODE = 15,  // fonte da area de trabalho: 0 = IA (2D->3D), 1 = jogo (depth do ReShade)
    CMD_GAME_DEPTH = 16,  // jogo: 1 = curva +, 2 = curva -, 3 = alterna depth invertido (auto/sim/nao), 4 = vira o depth
    CMD_RESTART    = 17,  // payload = RestartCfg: o servidor reinicia com outra resolucao/fps/bitrate/fonte
};

// MONO: mesma imagem nos dois olhos
enum : uint8_t { FLAG_KEYFRAME = 1, FLAG_MONO = 2 };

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
    uint16_t reserved;    // VIDEO/PARITY: relogio do PC (ms, 16 bits) na captura do frame -> medicao de latencia
};

// Ajustes enviados pelo Pico (ao mudar e a cada 2 s). Aplicados pela GPU do PC antes do NVENC.
struct PicCfg {
    float bright;     // -0.5..0.5 (0 = normal)
    float contrast;   // 0.5..1.5 (1 = normal)
    float sat;        // 0..2 (1 = normal)
    float gamma;      // 0.5..2 (1 = normal)
    float sharp;      // 0..1 (0 = desligado)
    int8_t bars;      // -1 = automatico, 0 = desligado, 1..40 = corte manual (% da altura)
    uint8_t ambient;  // 1 = gerar a extensao ambiente
    uint8_t flow;     // 1 = usar o NVIDIA Optical Flow Accelerator
    uint8_t aiEvery;  // IA de profundidade a cada N frames (1..4, so com optical flow)
    float ambBlur;    // 0..1
    float ambBright;  // 0..1.5
    float halfAngX;   // meia abertura angular da tela vista pelo usuario (radianos)
    float halfAngY;
    uint8_t subSize;  // tamanho da legenda (50..200 %)
    uint8_t ambRes;   // resolucao do panorama ambiente: 0 = 128x64, 1 = 256x128, 2 = 512x256, 3 = 1024x512
    uint8_t ambMode;  // cores: 0 = da borda, 1 = invertidas (matiz oposta)
    uint8_t ambLum;   // brilho: 0 = normal, 1 = inverso do ponto mais escuro, 2 = media de luminosidade da tela
    uint8_t ambHz;    // atualizacoes do panorama por segundo (0 = automatico: ate 15, limitado pela banda)
    uint8_t pad2[3];
};

// Prefixo do panorama ambiente. rect = area util da imagem (sem barras pretas), 0..65535 por olho.
struct AmbientHdr {
    uint16_t rect[4];  // x0, y0, x1, y1
    uint16_t w, h;     // tamanho do panorama (0 = so o retangulo)
};

struct RestartCfg {
    uint16_t w, h;     // resolucao do stream (SBS completo)
    uint16_t mbps;
    uint8_t fps;
    uint8_t input;     // 0 = IA, 1 = jogo
};

struct StatusMsg {
    float pos, dur;     // segundos
    uint8_t mode;       // 0 = area de trabalho, 1 = player
    uint8_t paused;
    uint8_t hasVideo;   // ha um video aberto (pausado se mode == 0)
    int8_t subTrack;    // faixa de legenda ativa (-1 = nenhuma)
    uint8_t flowOk;     // optical flow disponivel no PC
    uint8_t input;      // fonte da area de trabalho (0 = IA, 1 = jogo)
    uint8_t gameLive;   // add-on do ReShade enviando frames
    uint8_t cfgFps;     // configuracao atual do servidor
    uint16_t cfgW, cfgH, cfgMbps;
    uint8_t pad2[2];
    char name[104];     // nome do arquivo (UTF-8) ou mensagem de erro se comecar com '!'
};
#pragma pack(pop)
static_assert(sizeof(Header) == 24, "Header deve ter 24 bytes");
static_assert(sizeof(PicCfg) == 48, "PicCfg deve ter 48 bytes");
static_assert(sizeof(StatusMsg) == 128, "StatusMsg deve ter 128 bytes");

}  // namespace proto
