"""
Exporta o Depth Anything 3 Mono Large (DA3MONO-LARGE, Apache 2.0) para ONNX com entrada fixa 16:9.

Uso (na pasta clonada de https://github.com/ByteDance-Seed/depth-anything-3, com src/ no PYTHONPATH):
    python export_da3.py --weights model.safetensors --width 1036 --height 588

A saida tem o mesmo formato do Depth Anything V2 que o servidor ja usa: um mapa [1, H, W] em que
valores maiores = mais perto (disparidade relativa). O DA3 entrega profundidade (maior = mais longe),
entao aqui ela vira 1/profundidade, e o ceu (cabeca "sky" do modelo) vai para o fundo (0).
Largura e altura precisam ser multiplos de 14.
"""
import argparse
import os

import torch
import torch.nn as nn

from depth_anything_3.cfg import create_object, load_config

p = argparse.ArgumentParser()
p.add_argument("--weights", default=None, help="model.safetensors do Hugging Face (depth-anything/DA3MONO-LARGE)")
p.add_argument("--config", default=None, help="padrao: src/depth_anything_3/configs/da3mono-large.yaml")
p.add_argument("--width", type=int, default=1036)
p.add_argument("--height", type=int, default=588)
p.add_argument("--out", default=None)
p.add_argument("--random", action="store_true", help="pesos aleatorios (so para testar o export)")
a = p.parse_args()
assert a.width % 14 == 0 and a.height % 14 == 0, "largura/altura devem ser multiplos de 14"

import depth_anything_3

cfg_path = a.config or os.path.join(os.path.dirname(depth_anything_3.__path__[0] + "/"), "configs", "da3mono-large.yaml")
net = create_object(load_config(cfg_path))
if not a.random:
    from safetensors.torch import load_file

    sd = load_file(a.weights)
    # pesos salvos pela classe da API (DepthAnything3.model = DepthAnything3Net): tira o prefixo "model."
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(("cam_dec", "cam_enc", "gs_"))]
    if missing:
        raise SystemExit(f"Pesos faltando ({len(missing)}): {missing[:8]}")
    if unexpected:
        print(f"Aviso: {len(unexpected)} pesos nao usados (ex.: {unexpected[:4]})")
net.eval()


class Mono(nn.Module):
    """Uma imagem [1, 3, H, W] (normalizada como o ImageNet) -> disparidade relativa [1, H, W]."""

    def __init__(self, m):
        super().__init__()
        self.backbone = m.backbone
        self.head = m.head

    def forward(self, image):
        H, W = image.shape[-2], image.shape[-1]
        x = image.unsqueeze(1)  # [B, S=1 vista, 3, H, W]
        feats, _ = self.backbone(x, cam_token=None, export_feat_layers=[])
        out = self.head(feats, H, W, patch_start_idx=0)
        depth = out["depth"].reshape(1, H, W)
        disp = 1.0 / depth.clamp(min=1e-4)
        if "sky" in out:  # ceu (> 0,3 no modelo) vai para o fundo, com transicao suave
            sky = out["sky"].reshape(1, H, W)
            w = ((sky - 0.2) / 0.2).clamp(0.0, 1.0)
            disp = disp * (1.0 - w)
        return disp


model = Mono(net).eval()
out = a.out or f"da3mono_large_{a.width}x{a.height}.onnx"
dummy = torch.randn(1, 3, a.height, a.width)
with torch.inference_mode():
    y = model(dummy)
    print("Saida de teste:", tuple(y.shape), float(y.min()), float(y.max()))
    torch.onnx.export(model, dummy, out, input_names=["image"], output_names=["depth"], opset_version=17,
                      dynamo=False, do_constant_folding=False)
print("Gerado:", out)
