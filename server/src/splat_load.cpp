// Descompressao gzip para os arquivos .spz (miniz, licenca MIT, em vendor/miniz).
#include "splat.h"
#include "miniz.h"

bool splatGunzip(const std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    // cabecalho gzip (RFC 1952): 1f 8b 08 FLG MTIME(4) XFL OS [EXTRA] [NOME] [COMENTARIO] [CRC16]
    if (in.size() < 18 || in[0] != 0x1f || in[1] != 0x8b || in[2] != 8) { err = "arquivo .spz nao esta em gzip"; return false; }
    const uint8_t flg = in[3];
    size_t p = 10;
    if (flg & 4) { if (p + 2 > in.size()) { err = "gzip invalido"; return false; } p += 2 + (in[p] | (in[p + 1] << 8)); }
    if (flg & 8) { while (p < in.size() && in[p]) ++p; ++p; }
    if (flg & 16) { while (p < in.size() && in[p]) ++p; ++p; }
    if (flg & 2) p += 2;
    if (p + 8 > in.size()) { err = "gzip invalido"; return false; }
    size_t outLen = 0;
    void* data = tinfl_decompress_mem_to_heap(in.data() + p, in.size() - p - 8, &outLen, 0);
    if (!data) { err = "falha ao descompactar o .spz"; return false; }
    out.assign((const uint8_t*)data, (const uint8_t*)data + outLen);
    mz_free(data);
    return true;
}
