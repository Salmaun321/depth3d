"""
Exporta o Depth Anything V2 para ONNX com entrada fixa 16:9.

Uso (na pasta clonada de https://github.com/DepthAnything/Depth-Anything-V2):
    python export_onnx.py --encoder vitb --ckpt checkpoints/depth_anything_v2_vitb.pth --width 1036 --height 588

Largura e altura precisam ser multiplos de 14.
"""
import argparse
import torch
from depth_anything_v2.dpt import DepthAnythingV2

CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}

p = argparse.ArgumentParser()
p.add_argument("--encoder", default="vitb", choices=CONFIGS)
p.add_argument("--ckpt", required=True)
p.add_argument("--width", type=int, default=1036)
p.add_argument("--height", type=int, default=588)
p.add_argument("--out", default=None)
a = p.parse_args()
assert a.width % 14 == 0 and a.height % 14 == 0, "largura/altura devem ser multiplos de 14"

model = DepthAnythingV2(**CONFIGS[a.encoder])
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model.eval()

out = a.out or f"depth_anything_v2_{a.encoder}_{a.width}x{a.height}.onnx"
dummy = torch.randn(1, 3, a.height, a.width)
# no_grad: sem isso o PyTorch guarda as ativacoes de todas as camadas (estoura a memoria no modelo Large)
with torch.inference_mode():
    torch.onnx.export(model, dummy, out, input_names=["image"], output_names=["depth"], opset_version=17,
                      dynamo=False, do_constant_folding=False)
print("Gerado:", out)
