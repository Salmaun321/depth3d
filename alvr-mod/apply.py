"""Aplica as mudancas do Depth3D no encoder NVENC do ALVR (servidor Windows).

Uso: python alvr-mod/apply.py <pasta do ALVR>
- Troca o nvEncodeAPI.h (12.0) pelo 12.1, que tem o split encode.
- Frame dividido entre os 2 NVENC da RTX 4090 (NV_ENC_SPLIT_TWO_FORCED_MODE) em HEVC/AV1.
- Buffer de taxa (VBV) de 2 frames em vez de 1,1: menos perda de qualidade em cenas complexas.
- AQ espacial ligado quando o ALVR nao pede outro modo.
"""
import pathlib
import shutil
import sys

alvr = pathlib.Path(sys.argv[1])
here = pathlib.Path(__file__).parent
cpp = alvr / "alvr/server_openvr/cpp"
shutil.copy(here / "nvEncodeAPI.h", cpp / "alvr_server/nvEncodeAPI.h")

p = cpp / "platform/win32/VideoEncoderNVENC.cpp"
s = p.read_text(encoding="utf-8")


def rep(old, new):
    global s
    if old not in s:
        sys.exit(f"apply.py: trecho nao encontrado em {p.name}:\n{old}")
    s = s.replace(old, new, 1)


rep(
    """    initializeParams.encodeWidth = initializeParams.darWidth = renderWidth;""",
    """    // Depth3D: divide cada frame entre os 2 NVENC (RTX 4090/4080, Ada): ~2x mais rapido.
    // Desligue com a variavel de ambiente DEPTH3D_NO_SPLIT=1.
    if (m_codec != ALVR_CODEC_H264 && !getenv("DEPTH3D_NO_SPLIT")) {
        initializeParams.splitEncodeMode = NV_ENC_SPLIT_TWO_FORCED_MODE;
        Info("Depth3D: NVENC split encode (2 chips) ligado\\n");
    }

    initializeParams.encodeWidth = initializeParams.darWidth = renderWidth;""",
)
rep(
    """    encodeConfig.rcParams.vbvBufferSize = maxFrameSize * 1.1;
    encodeConfig.rcParams.vbvInitialDelay = maxFrameSize * 1.1;""",
    """    // Depth3D: 2 frames de buffer (o ALVR usa 1,1): frames complexos perdem menos qualidade.
    encodeConfig.rcParams.vbvBufferSize = maxFrameSize * 2;
    encodeConfig.rcParams.vbvInitialDelay = maxFrameSize * 2;""",
)
rep(
    """    if (Settings::Instance().m_nvencAdaptiveQuantizationMode == SpatialAQ) {
        encodeConfig.rcParams.enableAQ = 1;
    } else if""",
    """    if (Settings::Instance().m_nvencAdaptiveQuantizationMode == SpatialAQ) {
        encodeConfig.rcParams.enableAQ = 1;
    } else if (Settings::Instance().m_nvencAdaptiveQuantizationMode != TemporalAQ) {
        encodeConfig.rcParams.enableAQ = 1;  // Depth3D: AQ espacial por padrao (menos blocos em areas lisas)
    }
    if (false) {
    } else if""",
)
# FFmpeg: o link "latest/ffmpeg-n7.1-..." que esta versao do ALVR usa nao existe mais; o CI acha uma
# build 7.1 arquivada e passa por DEPTH3D_FFMPEG_URL / DEPTH3D_FFMPEG_DIR.
import os
ff_url = os.environ.get("DEPTH3D_FFMPEG_URL")
if ff_url:
    dp = alvr / "alvr/xtask/src/dependencies.rs"
    d = dp.read_text(encoding="utf-8")
    old_url = '"https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/{}",\n            "ffmpeg-n7.1-latest-win64-gpl-shared-7.1.zip"'
    if old_url not in d:
        sys.exit("apply.py: URL do FFmpeg nao encontrada em dependencies.rs")
    d = d.replace(old_url, '"{}",\n            "' + ff_url + '"')
    d = d.replace('deps_path.join("ffmpeg-n7.1-latest-win64-gpl-shared-7.1")',
                  'deps_path.join("' + os.environ["DEPTH3D_FFMPEG_DIR"] + '")')
    dp.write_text(d, encoding="utf-8")
    print("Depth3D: FFmpeg ->", ff_url)

# Lista de licencas (cargo-about) falha com as dependencias atuais: deixa de ser obrigatoria.
pk = alvr / "alvr/xtask/src/packaging.rs"
k = pk.read_text(encoding="utf-8")
a = k.find("    // Gather licenses with cargo about")
b = k.find('sh.write_file(licenses_dir.join("dependencies.html"), licenses_content)', a)
if a >= 0 and b >= 0:
    b = k.find(".unwrap();", b) + len(".unwrap();")
    k = k[:a] + "    // Depth3D: lista de licencas das dependencias (cargo-about) omitida\n" + k[b:]
    pk.write_text(k, encoding="utf-8")

if "#include <cstdlib>" not in s:
    s = "#include <cstdlib>\n" + s
p.write_text(s, encoding="utf-8")
print("Depth3D: encoder do ALVR modificado.")
