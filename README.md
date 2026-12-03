# Depth3D — tela do PC em 3D no Pico 4 (Full SBS 7680×2160 via Wi-Fi)

```
PC (Windows 11 + RTX 4090)                                  Pico 4
DXGI captura ─► Depth Anything V2 (TensorRT FP16) ─►       UDP + FEC ─► MediaCodec HEVC (hardware)
upsample guiado + filtro temporal ─► DIBR z-buffer ─►                  ─► AImageReader (zero cópia)
SBS 7680×2160 ─► NVENC HEVC Main10 CBR ─► UDP com FEC ─────►          ─► 2 quad layers OpenXR (1:1 pixel)
```

## 1. Servidor (PC)

### Requisitos
- Visual Studio 2022 (C++), CMake 3.24+
- CUDA Toolkit 12.x
- TensorRT 10.x para Windows (zip), com `bin` no PATH
- NVIDIA Video Codec SDK **12.2 ou mais novo** (pastas `Interface` e `Lib`)
- Driver NVIDIA recente
- **HDR do Windows desligado** no monitor capturado

### Modelo de profundidade
1. Clone `https://github.com/DepthAnything/Depth-Anything-V2` e baixe o checkpoint (`vitb` recomendado; `vitl` para a melhor qualidade).
2. Copie `server/tools/export_onnx.py` para a pasta do repositório e rode:
   ```
   python export_onnx.py --encoder vitb --ckpt checkpoints/depth_anything_v2_vitb.pth --width 1036 --height 588
   ```
3. Gere a engine: `server\tools\build_engine.bat depth_anything_v2_vitb_1036x588.onnx`, depois copie `depth.engine` para a pasta do `.exe`.

**Escolha do modelo para 60 fps na 4090:**
| Modelo | Resolução | Custo aproximado | Uso |
|---|---|---|---|
| vitb | 1036×588 | ~8–12 ms | **padrão**, ótimo equilíbrio |
| vitl | 1036×588 | ~25–35 ms | máxima qualidade, cai para ~30–40 fps |
| vitl | 518×294 | ~8–10 ms | Large em 60 fps, menos detalhe |

### Compilar
```
cd server
cmake -B build -G "Visual Studio 17 2022" -DTENSORRT_DIR=C:/TensorRT-10.x -DNVCODEC_SDK_DIR=C:/Video_Codec_SDK_12.2
cmake --build build --config Release
```

### Rodar
```
depth3d_server.exe --monitor 0 --fps 60 --mbps 180
```
Opções: `--engine arquivo`, `--disp 60` (força 3D em px), `--conv 0.35` (convergência), `--smooth 0.35`, `--swap`, `--8bit` (desliga Main10).

Libere a **porta UDP 9944** no Firewall do Windows (rede privada).

Atalhos durante o uso: `Ctrl+Alt+↑/↓` força 3D · `Ctrl+Alt+←/→` convergência · `Ctrl+Alt+S` inverter olhos · `Ctrl+Alt+Q` sair.

## 2. Cliente (Pico 4)

1. Abra a pasta `client/` no Android Studio (ele gera o Gradle wrapper sozinho). Instale o NDK 26 e o CMake 3.22.1 pelo SDK Manager.
2. Ative o modo desenvolvedor no Pico 4 e conecte via USB.
3. Clique em Run, ou use `gradlew assembleRelease` + `adb install`.
4. Abra **Depth3D** na biblioteca do Pico (aba de apps desconhecidos). Ele encontra o PC sozinho por broadcast na rede local.

Para ajustar a distância e o tamanho da tela, edite `kScreenDistance` e `kScreenWidth` no topo de `client/app/src/main/cpp/main.cpp`. Para recentralizar, segure o botão Pico.

Logs: `adb logcat -s Depth3D`

## 3. Rede (o que mais afeta a qualidade)
- PC **no cabo** até o roteador; Pico em **Wi-Fi 6, 5 GHz, canal de 160 MHz**, na mesma sala.
- Roteador dedicado ou banda de 5 GHz sem outros dispositivos pesados.
- Comece com `--mbps 150`. Se não houver artefatos, suba até 200–250. Se aparecer "chuvisco" ou travadas, desça.

## Limitações conhecidas desta versão
- O **cursor do mouse não aparece** (a Desktop Duplication entrega o cursor separado; dá para desenhá-lo depois).
- A suavização temporal é por pixel, sem optical flow: em movimentos muito rápidos pode haver leve "arrasto" da profundidade. Aumente `--smooth` se notar.
- O 10-bit precisa do Video Codec SDK 12.2+. Se não compilar, use `--8bit` e remova as linhas `inputBitDepth`/`outputBitDepth` em `encoder_nvenc.cpp`.

## Versão 2 (branch `feature/v2-from-stable`)

Base: a versão estável de 01/12 (servidor `bcf4564`, APK `2e22ea1`). Novidades:

- **NVENC assíncrono:** 3 buffers de entrada em rodízio; o encoder roda em thread própria, e outra thread recolhe o bitstream. A GPU desenha o frame N+1 enquanto o NVENC codifica o N.
- **Extensão ambiente:** um panorama de 128x64 é gerado na RTX a ~15 Hz, com as bordas esticadas e desfocadas, e enviado intercalado com o vídeo. O Pico só desenha a esfera (512x512 por olho).
- **Ajustes de imagem na RTX:** brilho, contraste, saturação, gama e nitidez (CAS), feitos num passe só antes do NVENC. Com tudo no padrão, esse passe nem roda.
- **Barras pretas:** automático, desligado ou corte manual. O PC detecta a área útil e o Pico recorta a tela, que fica com a proporção do filme.
- **HDR → SDR automático:** HDR10 e HLG no player; no desktop com HDR do Windows, captura em FP16 + tone mapping na GPU.
- **Legendas no player:** faixas do arquivo (texto ou PGS) e .srt/.ass com o mesmo nome. São desenhadas pelo PC na profundidade da tela.
- **Barra de andamento:** aparece no início, ao pausar, ao avançar/voltar e sempre que o vídeo está pausado.
- **Navegador de mídia no Pico:** pastas do `--media` (padrão: Vídeos do usuário). Aceita compartilhamentos de rede `\\servidor\pasta`.
- **Área de trabalho ↔ vídeo:** clique do analógico esquerdo, ou pelo menu. O vídeo fica pausado na área de trabalho.
- **NVIDIA Optical Flow (opcional):** suavização da profundidade compensada por movimento. Também permite rodar a IA a cada 2–4 frames (menu "Desempenho" ou `--flow --ai-every 2`).
- **Wi-Fi em baixa latência no Pico:** liga/desliga no menu.

Controles do Pico: **clique do analógico direito = menu**; clique do esquerdo = área de trabalho/vídeo; A = fundo (preto/cinza/ambiente); B = reseta a tela; X = play/pausa; Y = 2D/3D.
