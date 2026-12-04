# ALVR com o encoder do Depth3D

O GitHub Actions baixa o ALVR oficial (tag em `build-alvr-windows.yml`), aplica `apply.py` e compila só o
**streamer do Windows**. O app do Pico continua sendo o **oficial**, na **mesma versão**.

Mudanças no NVENC:
- frame dividido entre os 2 NVENC da RTX 4090 (`DEPTH3D_NO_SPLIT=1` desliga);
- buffer de taxa (VBV) de 2 frames;
- AQ espacial por padrão.

Instalação: baixe o artefato `ALVR-Depth3D-streamer-windows`, extraia numa pasta só com letras sem acento e
abra `ALVR Dashboard.exe`. Se o launcher estiver aberto, feche-o antes.
