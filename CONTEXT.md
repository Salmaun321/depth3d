# Depth3D — arquivo de contexto (estado da build atual)

Use este arquivo para retomar o trabalho no projeto sem precisar do histórico da conversa.
Repositório: `Salmaun321/depth3d` (branch `main`). Estado de referência: commit "Remove o LaMa (outpaint do globo)…" (3/dez/2026).

## 1. O que é

Streamer da tela do PC (ou de um vídeo, ou de um jogo) para o **Pico 4 via Wi-Fi**, convertendo 2D em **3D Full SBS** (padrão 7680x2160, 3840x2160 por olho).
- **PC do usuário:** Windows 11, RTX 4090 (2 chips NVENC), monitor 3840x2160, TensorRT em `H:\down\TensorRT-10.16.1.11`, CUDA instalado, pasta de mídia `C:\Users\William\Videos`.
- **Headset:** Pico 4 (Snapdragon XR2 Gen 1, display 2160x2160 por olho, 72/90 Hz), na mesma rede, Wi-Fi 5 GHz (~600–1200 Mbps de link).
- **Idioma:** o usuário fala português do Brasil, e textos de console e UI são em português (sem acentos no console do servidor; com acentos na UI do Pico).

## 2. Arquitetura

```
PC (depth3d_server.exe)                                        Pico 4 (app nativo OpenXR)
 captura DXGI / player FFmpeg+NVDEC / jogo (add-on ReShade)
   -> profundidade (TensorRT Depth Anything V2) + optical flow
   -> DIBR em CUDA (gera olho esquerdo/direito)
   -> NVENC HEVC Main10 (frame dividido entre os 2 chips)
   -> UDP 9944 (FEC + NACK + ritmo)  ----------------------->  recebe, ordena, pede reenvio
   audio WASAPI loopback -> UDP  --------------------------->  AAudio
   miniatura 64x36 da imagem (ambiente) -------------------->  globo ambiente / luz de contraste
                                                              MediaCodec -> AImageReader -> textura externa
                                                              -> shader (ajustes, AA, nitidez) -> camada quad/cilindro
```

## 3. Estrutura do repositório

- **`shared/protocol.h`**: protocolo UDP. **Cópia idêntica** em `client/app/src/main/cpp/protocol.h`, que precisa ser copiada sempre que mudar.
- **`server/`**: servidor Windows (C++/CUDA, CMake).
  - `src/main.cpp`: Config/argumentos, pipeline, loop desktop (`runDesktop`), loop player (`runPlayer`), atalhos, bitrate automático (`RateCtl`), `EncoderHolder`, `EncodeThread`.
  - `src/capture.*`: DXGI Desktop Duplication (`DuplicateOutput1`, BGRA mesmo com HDR), cursor composto.
  - `src/depth_trt.*`: TensorRT 10 carregado por `LoadLibrary("nvinfer_10.dll")` + `createInferRuntime_INTERNAL`.
  - `src/kernels.cu/.h`: todos os kernels CUDA. Destaques:
    - **warp DIBR:** z-buffer por `atomicMax`, chave = profundidade (16 bits) e deslocamento em float, amostragem sub-pixel no `kFill`;
    - **oclusões:** preenchidas a partir do lado do fundo, ~2,5 px para dentro, com desfoque vertical (sem espelho);
    - **resto:** HDR→SDR, ambiente, disparidade do jogo.
  - `src/optical_flow.*`: NVOF (`nvofapi64.dll`, grade 4x4) para carregar a profundidade entre frames.
  - `src/encoder_nvenc.*`: NVENC por `nvEncodeAPI64.dll` (nv-codec-headers n12.2.72.0).
    - **Configuração:** P4, CBR, VBV de ~2 frames, AQ espacial, sem intra refresh, DPB 6, `splitEncodeMode = TWO_FORCED`.
    - **Bitrate:** `setBitrate()` via `nvEncReconfigureEncoder`.
    - **Recuperação:** `invalidate()` invalida referências após perda.
    - **Mapa de foco opcional:** `qpMapMode` delta, só quando `--focus`.
  - `src/net_udp.*`: envio com ritmo (`--link`), FEC XOR a cada 10 pacotes, histórico de 12 frames para NACK, ping/pong, estatísticas do cliente, comandos, navegação de mídia, `sendChunks` (fatias), `StreamCfg` (`takeCfg`/`sendCfg`).
  - `src/video_source.*`: player FFmpeg 8.1 + NVDEC.
    - **Conteúdo:** legendas (PGS/texto/.srt externo), layouts SBS/OU/Half, `contentRect` (barras pela proporção).
    - **Passthrough:** envia o bitstream original, com `*_mp4toannexb` e prazo = menor pts do pacote e dos seguintes.
  - `src/audio_loopback.*`: WASAPI loopback, 48 kHz estéreo.
  - `src/game_source.*`: modo jogo. Importa as texturas compartilhadas do add-on por CUDA external memory (D3D12/D3D11).
- **`server/tools/export_onnx.py`**: exporta o Depth Anything V2 (vitb/vitl, 1036x588).
- **`server/*.bat`**: lançadores (CRLF via `.gitattributes`). Todos rodam `depth3d_server.exe` com `--res 7680x2160 --fps 60 --mbps 150`:
  - `run_server` (IA), `run_2d`, `run_sbs`, `run_game` (`--input game`), `run_large` (`--engine depth_large.engine`);
  - `play_video` (arraste um arquivo; `--play`);
  - `build_engine` / `build_engine_large` (trtexec → `depth.engine` / `depth_large.engine`, FP16).
- **`addon/`**: add-on do ReShade, com API fixada na v6.3.0 (API 14).
  - **`depth3d_addon.cpp`:** copia back buffer e `Depth3D_Out` para 3 texturas NT compartilhadas e expõe a memória compartilhada `Local\Depth3DGameShare`.
  - **`Depth3D.fx`:** escreve a profundidade crua numa textura R32F `Depth3D_Out`.
- **`client/`**: app Android nativo (NativeActivity + OpenXR, NDK 26.3, Gradle 8.7).
  - `main.cpp`: OpenXR, camadas, shaders, UI/menus, globo, configurações salvas, Wi-Fi low-latency (JNI `WifiManager`).
  - `net.*`: receptor (ordem, NACK, LOSS, FEC, ping/offset, assemblers).
  - `decoder.*`: MediaCodec. HEVC ou H.264 conforme flags; baixa latência só para stream do NVENC (`FLAG_FILE` desliga); buffer de entrada de 10 MB.
  - `audio.*`: AAudio.
  - `ui.*`: stb_truetype com `/system/fonts/Roboto-Regular.ttf`.

## 4. Build (só pelo GitHub Actions)

- **`build-pico-apk.yml`** (Ubuntu) gera o artefato **Depth3D-Pico4-apk**. Instalar com `adb install -r`.
- **`build-server-windows.yml`** (windows-2022, CUDA 12.6.3, headers do TensorRT 10.16, NVOF SDK, ReShade 6.3.0, FFmpeg BtbN shared). Jobs:
  - `server`: pacote com o exe, DLLs FFmpeg, add-on e .bat;
  - `model`: ONNX vitb;
  - `model-large`: vitl, só por workflow_dispatch com `large=true`.
- **Disparar manualmente.** GraphQL é bloqueado no ambiente; use REST:
  `gh api -X POST repos/Salmaun321/depth3d/actions/workflows/build-server-windows.yml/dispatches -f ref=main -f 'inputs[large]=true'`
- **Engines TensorRT** são geradas na máquina do usuário com os `build_engine*.bat`.
- **Não há compilação local:** o ambiente de desenvolvimento é Linux. Verificar o código pelo CI. Shaders GLSL do Pico só são compilados no aparelho, então erros de shader não aparecem no CI (cuidado com nomes de funções embutidas como `step`).

## 5. Opções do servidor (linha de comando)

`--monitor N`, `--res WxH`, `--fps N`, `--mbps N` (máximo; padrão do código 180, .bat usam 150), `--8bit`, `--engine arq`, `--disp px` (força 3D, padrão 60), `--conv 0..1` (0,35), `--smooth`, `--swap`, `--link Mbps` (ritmo de envio, 450), `--2d`, `--no-audio`, `--play arq`, `--layout auto|sbs|ou|…`, `--audio-delay ms`, `--loop`, `--media pasta` (repetível), `--preset 1..7` (4), `--ai-every N`, `--no-flow`, `--focus`/`--no-focus` (padrão desligado), `--fixed-rate`/`--no-auto-rate`, `--no-passthrough`, `--input 2d|sbs|ou|game`, `--depth-reversed`, `--depth-flip`, `--depth-curve`.

**Atalhos Ctrl+Alt:**
- setas: força e convergência;
- S: inverter olhos;
- D: 2D/3D;
- P: play/pausa;
- PgUp/PgDn: ±10 s;
- Home/End: curva de profundidade (jogo);
- R/F: depth invertido ou de cabeça para baixo;
- Q: sair.

## 6. Protocolo (resumo de `shared/protocol.h`)

- **Header:** 24 bytes (magic, type, flags, frameId, frameBytes, idx, dataCount, len, streamW, streamH, reserved = ms da captura).
- **Tipos de pacote:**
  - VIDEO 1, PARITY 2, HELLO 10, IDR_REQ 11, CMD 12;
  - AUDIO 20, AMBIENT 21, STATUS 22, LIST 23, SUB 24, SUBTRACKS 25;
  - CFG 26, OUTPAINT 27 (não usado mais);
  - PING 30, PONG 31, STATS 32, SRVSTATS 33, NACK 34, LOSS 35.
- **Comandos:**
  - TOGGLE_2D 1, PLAY_PAUSE 2, SEEK 3, LIST 4, OPEN 5, DESKTOP 6;
  - SUB_LIST 7, SUB_SET 8, RESUME 9;
  - INPUT_MODE 10 (0 IA, 1 SBS, 2 OU, 3 jogo);
  - SET_CFG 11 (payload `StreamCfg`);
  - GLOBE 12 (não usado mais).
- **Flags de vídeo:** KEYFRAME 1, MONO 2, RECOVERY 4, RETRANS 8, H264 16, OU 32, FILE 64, HALF 128. Formato/tamanho são capturados por frame no `submit`.
- **`StreamCfg`:** disp, conv, curve, swap, focus, autoRate, passthrough, mbps (máximo), curMbps. Os campos de LaMa existem mas não são usados.

## 7. App do Pico — controles e recursos

- **Analógico direito:** cima/baixo = tamanho da tela; esquerda/direita = curvatura.
- **Analógico esquerdo:** cima/baixo = distância; para os lados = ±10 s no player.
- **Botões:**
  - A: fundo (ciclo **preto → cinza 50% → globo ambiente → globo ambiente + contraste**);
  - B: reseta a tela;
  - X: play/pausa;
  - Y: 2D/3D;
  - clique do analógico: menu/navegador.
- **Menu:**
  - **mídia da rede** e **fonte da área de trabalho** (IA/SBS/OU/jogo);
  - **Ajustes de imagem:** brilho, contraste, saturação, gama, anti-aliasing, nitidez (e upscaling), borda suave, luz de contraste, cor de contraste, barras pretas, restaurar;
  - **Ajustes 3D e stream:** força 3D, convergência, curva de profundidade, inverter olhos, mais bits no centro, bitrate automático, bitrate máximo, vídeo original no player, restaurar 3D;
  - **Legendas** (no player).
- **Globo ambiente:** esfera centrada no usuário com raio passando pelas bordas da tela (mesma profundidade e paralaxe da borda). Usa a posição dos olhos, a miniatura 64x36 e os mesmos ajustes de cor da imagem. Textura equirretangular 1024x512 e 512x512 por olho.
- **Luz de contraste:** clareia o entorno quanto mais escuro o ponto mais escuro da imagem, com a cor oposta à média.
- **AA:** pré-filtro ao renderizar em tamanho menor que o stream (`aaTarget`, 16 leituras da textura externa).
- **Nitidez:** CAS numa 2ª passada.
- **Upscaling:** bicúbico, só com nitidez > 0 e stream abaixo de 5120x1440.
- **Configurações salvas:** arquivo de texto com 15 campos (largura, distância, curva, fundo, brilho, contraste, saturação, AA, gama, HUD, boost, cmpColor, barCrop, nitidez, borda suave).

## 8. Decisões e lições (importante)

- **Mapa de QP "mais bits no centro":** quebra a divisão do frame entre os 2 NVENC (21,7 ms/frame, ~47 fps em 7680x2160). Fica **desligado por padrão**, e `qpMapMode` só é ativado com `--focus`. Não forçar `maxCUSize`.
- **Intra refresh:** também impede o split encode. Não usar; a recuperação é por NACK + invalidação de referência.
- **Pacotes grandes fora do vídeo** (ex.: blobs em fatias): espalhar no tempo, porque rajadas causam perda no vídeo.
- **Decodificador do Pico:** está no limite em 7680x2160@60 a 150 Mbps. O cliente espera o decodificador ocupado em vez de pedir IDR.
- **5120x1440 @ 90 fps:** ótimo para jogos (~32 ms de latência). 7680x2160 @ 60 fica para desktop e filmes.
- **LaMa (outpaint do globo):** implementado e **removido a pedido** (pesado demais).
- **Lançador na bandeja do Windows** (+ `depth3d.ini`, reconexão automática no Pico, Wi-Fi reativado): **revertido a pedido**. As faixas coloridas começaram junto com essa leva, e a causa não foi confirmada.
- **SSW, frame generation e VSR:** descartados pelo usuário.
- **CI:**
  - ReShade 6.8 usa API 20; o add-on precisa dos headers da v6.3.0.
  - O export do vitl precisou de `inference_mode` + swap no runner.
- **Arquivos .bat:** precisam de CRLF.

## 9. Problemas em aberto

- **Faixas coloridas na imagem principal com AA ligado** (linhas quase horizontais correndo para baixo e piscando cores).
  - **Quando aparecem:** só quando o AA reduz a imagem abaixo do tamanho do stream (7680x2160: AA ≥ ~10%; 5120x1440: AA ≥ ~55%).
  - **Quando não aparecem:** com a tela grande a ponto de não haver redução; e nunca no globo nem na captura de tela.
  - **Tentativas que não resolveram (todas revertidas):**
    - fence antes de devolver o AImage ao decodificador;
    - espera da GPU antes de `xrReleaseSwapchainImage`;
    - AA com 4–9 leituras;
    - tamanhos alinhados a 64x16;
    - cópia RGBA do frame antes das leituras múltiplas.
  - **Próximo passo:** testar se a build atual (sem o lançador) ainda mostra as faixas. Se sim, comparar com uma build bem anterior para achar o commit que introduziu.
- **Ideias oferecidas e ainda não feitas:**
  - lançador só no PC, sem mexer no app;
  - display a 72 Hz com stream a 72 fps (24 fps de filme encaixa 3x);
  - perfis salvos por jogo ou vídeo;
  - versão do protocolo na conexão (avisar quando o APK estiver desatualizado);
  - modo híbrido 2D→3D com passthrough (vídeo original + stream de profundidade, warp no Pico).
