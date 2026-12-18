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
    - **Sem mapa de QP:** o "mais bits no centro" foi removido.
  - `src/net_udp.*`: envio com ritmo (`--link`), FEC XOR a cada 10 pacotes, histórico de 12 frames para NACK, ping/pong, estatísticas do cliente, comandos, navegação de mídia, `sendChunks` (fatias), `StreamCfg` (`takeCfg`/`sendCfg`).
  - `src/video_source.*`: player FFmpeg 8.1 + NVDEC.
    - **Conteúdo:** legendas (PGS/texto/.srt externo), layouts SBS/OU/Half, `contentRect` (barras pela proporção).
    - **Passthrough:** envia o bitstream original, com `*_mp4toannexb` e prazo = menor pts do pacote e dos seguintes.
  - `src/audio_loopback.*`: WASAPI loopback, 48 kHz estéreo.
  - `src/game_source.*`: modo jogo. Importa as texturas compartilhadas do add-on por CUDA external memory (D3D12/D3D11).
- **`server/tools/export_onnx.py`**: exporta o Depth Anything V2 (vitb/vitl, 1036x588).
- **`server/tools/export_da3.py`**: exporta o Depth Anything 3 Mono Large (Apache 2.0, 1036x588). A saída é convertida para o
  formato do V2 (1/profundidade; céu da cabeça "sky" vai para 0), então o servidor não muda. CI: job `model-da3`
  (workflow_dispatch com `da3=true`) → artefato `Depth3D-ONNX-da3mono`; `build_engine_da3.bat` → `depth_da3.engine`; `run_da3.bat`.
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

`--proj auto|flat|180|360` (projeção; auto = o player detecta VR pelos metadados esféricos ou pelo nome), `--monitor N`, `--res WxH`, `--fps N`, `--mbps N` (máximo; padrão do código 180, .bat usam 150), `--8bit`, `--engine arq`, `--disp px` (força 3D, padrão 60), `--conv 0..1` (0,35), `--smooth`, `--swap`, `--link Mbps` (ritmo de envio, 450), `--2d`, `--no-audio`, `--play arq`, `--layout auto|sbs|ou|…`, `--audio-delay ms`, `--loop`, `--media pasta` (repetível), `--preset 1..7` (4), `--ai-every N`, `--no-flow`, `--fixed-rate`/`--no-auto-rate`, `--no-passthrough`, `--input 2d|sbs(=Half)|fsbs(=Full)|ou|game`, `--depth-reversed`, `--depth-flip`, `--depth-curve`.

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
  - INPUT_MODE 10 (0 IA, 1 Half SBS, 2 OU, 3 jogo, 4 Full SBS; status com `ST_INPUT_SBS|ST_INPUT_FULL` para Full);
  - SET_CFG 11 (payload `StreamCfg`);
  - GLOBE 12 (não usado mais);
  - PIC 13 (payload `PicCfg`: ajustes de imagem aplicados no PC).
- **Flags de vídeo:** KEYFRAME 1, MONO 2, RECOVERY 4, RETRANS 8, H264 16, OU 32, FILE 64, HALF 128. Formato/tamanho são capturados por frame no `submit`.
- **`StreamCfg`:** disp, conv, curve, swap, autoRate, passthrough, mbps (máximo), curMbps,
  `proj` (0 auto, 1 plana, 2 VR180, 3 VR360) / `projOn` (em uso: 0 plana, 1 VR180, 2 VR360),
  `layout` (player: 0 auto, 1 2D, 2 Full SBS, 3 Half SBS, 4 OU, 5 Half OU) / `layoutOn` (em uso no player; 0 fora dele).

## 7. App do Pico — controles e recursos

- **Analógico direito:** cima/baixo = tamanho da tela; esquerda/direita = curvatura.
- **Analógico esquerdo:** cima/baixo = distância; para os lados = ±10 s no player.
- **Botões:**
  - A: fundo (ciclo **preto → cinza 50% → extensão ambiente → ambiente + contraste**);
  - B: reseta a tela;
  - X: play/pausa;
  - Y: 2D/3D;
  - clique do analógico: menu/navegador.
- **Menu:**
  - **mídia da rede** e **fonte da área de trabalho** (IA/SBS/OU/jogo);
  - **Ajustes de imagem:** brilho, contraste, saturação, gama, nitidez (e upscaling), borda suave, luz de contraste, cor de contraste, barras pretas, restaurar;
  - **Ajustes 3D e stream:** força 3D, convergência, curva de profundidade, inverter olhos, bitrate automático, bitrate máximo, vídeo original no player, restaurar 3D;
  - **Legendas** (no player).
- **Extensão ambiente:** camada plana/cilíndrica atrás da tela com as bordas da imagem esticadas e desfocadas (a partir da miniatura 64x36). O globo ambiente foi removido.
- **Luz de contraste:** clareia o entorno quanto mais escuro o ponto mais escuro da imagem, com a cor oposta à média.
- **Ajustes de imagem no PC:** brilho, contraste, saturação, gama, nitidez e desfoque da borda são aplicados pelo servidor (`kPost`, antes do NVENC) a partir do `PicCfg` que o Pico manda (`CMD_PIC`, ao mudar e a cada 2 s). O Pico só aplica esses ajustes no vídeo original (passthrough). A transparência da borda suave e das barras continua no Pico.
- **Sem anti-aliasing:** removido. A imagem é desenhada no tamanho do stream, com uma leitura por pixel.
- **Nitidez:** CAS numa 2ª passada.
- **Upscaling:** bicúbico, só com nitidez > 0 e stream abaixo de 5120x1440.
- **Configurações salvas:** arquivo de texto com 15 campos (largura, distância, curva, fundo, brilho, contraste, saturação, AA (não usado), gama, HUD, boost, cmpColor, barCrop, nitidez, borda suave).

## 7b. VR180 / VR360

- **Servidor:** projeção efetiva = escolha do Pico; em "automática" o player usa `VideoSource::proj()` (metadados `sv3d`/`st3d`
  do FFmpeg ou nome: VR180, 180, LR180, 3DH, VR360, 360, TB360, 3DV…). Em VR o canvas de cada olho é esticado inteiro
  (`setFill`, sem barras) e vídeo VR 2D vai igual nos dois olhos, sem IA (`monoOut`). Sem metadados estéreo, VR180 2:1 → SBS
  e VR360 quase quadrado → cima/embaixo.
- **Área de trabalho:** Full SBS usa só a faixa 32:9 (16:9 por olho) encaixada no monitor; em VR o quadro é encaixado pela
  proporção equiretangular (VR180 1:1 por olho, VR360 2:1 por olho; cima/embaixo VR = 3D completo). Jogo é sempre plano.
- **Pico:** em VR desenha cada olho nos pixels nativos (sem upscaling, barras ou borda suave) e usa camadas
  `XR_KHR_composition_layer_equirect2` (raio 20 m). Sem a extensão, desenha a esfera numa camada de projeção a cada frame
  (`renderVrFallback`, lê direto da textura do vídeo). Analógico direito para os lados gira a esfera; B volta para a frente.
- **Menu 3D e stream:** linhas "Projeção" e "Formato do vídeo (player)"; mudar o formato reabre o arquivo no mesmo ponto.
  A fonte da área de trabalho cicla 2D → Full SBS → Half SBS → cima/embaixo → jogo.

## 7c. Resolução e fps pelo Pico

- Menu principal → "Resolução e fps": 3840x1080 / 5120x1440 / 7680x2160 e 60/72/90 fps; "Aplicar" manda `CMD_SET_VIDEO`
  (payload `VideoMode`). O `StreamCfg` informa `streamW/streamH/fps` atuais.
- **Servidor:** o .exe roda como supervisor leve (`supervise()`, sem CUDA) que inicia o servidor de verdade como processo filho
  (`DEPTH3D_CHILD=1`). Ao receber outra resolução, o filho grava a nova linha de comando (`restartArgs`: estado atual, vídeo aberto
  com `--play/--start/--sub`) em `DEPTH3D_RESTART_FILE` e sai com código 75; o supervisor relança. Novas opções: `--start`, `--sub`.
- **Pico:** taxa de atualização via `XR_FB_display_refresh_rate` (`Settings::refresh`, 0 = automática: múltiplo exato do fps do
  stream, senão a maior).

## 7d. Modo splat (gaussian splats)

- Abrir um `.ply` (3DGS/Postshot/SuperSplat, comprimido ou não), `.splat` ou `.spz` (v2/v3; v4 com zstd ainda não) pelo navegador do Pico, arrastando no .exe ou com
  `--splat arquivo`. `server/src/splat.cu`: leitor + rasterizador CUDA próprio (só renderização, esquema do 3DGS: projeção EWA,
  blocos 16x16, radix sort do CUB por bloco+profundidade, mistura de frente para trás, SH até grau 3). Saída BGRA direto em
  `pipe.out`, uma vista por olho (câmeras off-axis: foco no plano da tela), depois o NVENC normal.
- Câmera orbital (`SplatOrbit`): centro = mediana das posições, distância inicial = 1,6 × raio (80% das gaussianas).
  Força 3D → distância entre os olhos (4% da distância a 60 px), convergência → plano de foco (0,4..2,5 × distância).
  Campo de visão horizontal de 55°.
- Pico: status `ST_SPLAT`; analógicos vão em `CMD_SPLAT_INPUT` (4 floats; botões `SPLAT_BTN_RESET`/`SPLAT_BTN_UP`).
  Formatos comprimidos: PLY do SuperSplat (blocos de 256 com min/max, `packed_*`, SH em 8 bits) e `.spz` (gzip via
  `vendor/miniz`, `splat_load.cpp`); conferidos com os leitores de referência (splat-transform e nianticlabs/spz).
  Direito gira, esquerdo aproxima (passa a andar para frente quando chega perto do centro) e desloca; B volta a câmera;
  X troca o eixo "para cima" (-Y, +Y, +Z, -Z, +X, -X); segurando o grip os analógicos voltam a ajustar a tela.

## 8. Decisões e lições (importante)

- **Mapa de QP "mais bits no centro":** quebrava a divisão do frame entre os 2 NVENC (21,7 ms/frame, ~47 fps em 7680x2160). **Removido.** Não forçar `maxCUSize`.
- **Intra refresh:** também impede o split encode. Não usar; a recuperação é por NACK + invalidação de referência.
- **Pacotes grandes fora do vídeo** (ex.: blobs em fatias): espalhar no tempo, porque rajadas causam perda no vídeo.
- **Decodificador do Pico:** está no limite em 7680x2160@60 a 150 Mbps. O cliente espera o decodificador ocupado em vez de pedir IDR.
- **5120x1440 @ 90 fps:** ótimo para jogos (~32 ms de latência). 7680x2160 @ 60 fica para desktop e filmes.
- **LaMa (outpaint do globo):** implementado e **removido a pedido** (pesado demais).
- **Globo ambiente e anti-aliasing:** removidos a pedido (o globo voltou a ser a extensão ambiente plana).
- **Lançador na bandeja do Windows** (+ `depth3d.ini`, reconexão automática no Pico, Wi-Fi reativado): **revertido a pedido**. As faixas coloridas começaram junto com essa leva, e a causa não foi confirmada.
- **SSW, frame generation e VSR:** descartados pelo usuário.
- **CI:**
  - ReShade 6.8 usa API 20; o add-on precisa dos headers da v6.3.0.
  - O export do vitl precisou de `inference_mode` + swap no runner.
- **Arquivos .bat:** precisam de CRLF.

## 9. Problemas em aberto

- **Faixas coloridas com o AA:** apareciam só quando o anti-aliasing reduzia a imagem abaixo do tamanho do stream. Causa não confirmada; o AA foi removido.
- **Ideias oferecidas e ainda não feitas:**
  - lançador só no PC, sem mexer no app;
  - display a 72 Hz com stream a 72 fps (24 fps de filme encaixa 3x);
  - perfis salvos por jogo ou vídeo;
  - versão do protocolo na conexão (avisar quando o APK estiver desatualizado);
  - modo híbrido 2D→3D com passthrough (vídeo original + stream de profundidade, warp no Pico).
