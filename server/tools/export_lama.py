# Exporta o LaMa (big-lama) para ONNX em varias resolucoes quadradas (entrada fixa).
# Usa o fork Carve-Photos/lama (FourierUnitJIT: a FFT vira multiplicacao de matrizes, que o TensorRT aceita).
# Uso: python export_lama.py --repo lama --weights big-lama --sizes 256 384 512 768
import argparse
import sys
import types

import torch
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="lama")
ap.add_argument("--weights", default="big-lama")
ap.add_argument("--sizes", type=int, nargs="+", default=[256, 384, 512, 768])
args = ap.parse_args()

# O gerador nao precisa de kornia nem de pytorch_lightning (so usados no treino): modulos vazios no lugar.
kornia = types.ModuleType("kornia")
kgeo = types.ModuleType("kornia.geometry")
ktr = types.ModuleType("kornia.geometry.transform")
ktr.rotate = lambda *a, **k: None
sys.modules.update({"kornia": kornia, "kornia.geometry": kgeo, "kornia.geometry.transform": ktr})
pl = types.ModuleType("pytorch_lightning")
pl.seed_everything = lambda *a, **k: None
sys.modules["pytorch_lightning"] = pl
sys.path.insert(0, args.repo)

from omegaconf import OmegaConf  # noqa: E402
from saicinpainting.training.modules import make_generator  # noqa: E402

cfg = OmegaConf.create(yaml.safe_load(open(f"{args.weights}/config.yaml")))
cfg.generator.resnet_conv_kwargs.use_jit = True
gen_kwargs = OmegaConf.to_container(cfg.generator, resolve=True)
gen = make_generator(cfg, **gen_kwargs)
# o checkpoint tambem guarda objetos do treino (callbacks do pytorch_lightning): viram objetos vazios
import pickle  # noqa: E402


class _Dummy:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        pass


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except Exception:
            return _Dummy


_pm = types.ModuleType("safe_pickle")
_pm.Unpickler = _SafeUnpickler
_pm.load = pickle.load
_pm.__name__ = "pickle"
state = torch.load(f"{args.weights}/models/best.ckpt", map_location="cpu", weights_only=False,
                   pickle_module=_pm)["state_dict"]
gstate = {k[len("generator."):]: v for k, v in state.items() if k.startswith("generator.")}
res = gen.load_state_dict(gstate, strict=False)
print("pesos: faltando", len(res.missing_keys), "sobrando", len(res.unexpected_keys))
if res.missing_keys:
    print(res.missing_keys[:10])
    raise SystemExit("pesos do gerador incompletos")
gen.eval()
concat_mask = bool(OmegaConf.to_container(cfg.training_model).get("concat_mask", True))


class ExportLama(torch.nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = g

    def forward(self, image, mask):
        masked = image * (1 - mask)
        x = torch.cat([masked, mask], dim=1) if concat_mask else masked
        pred = self.g(x)
        out = mask * pred + (1 - mask) * image
        return torch.clamp(out * 255, min=0, max=255)


model = ExportLama(gen).eval()
with torch.inference_mode():
    for n in args.sizes:
        name = f"lama_{n}.onnx"
        img = torch.rand(1, 3, n, n)
        msk = (torch.rand(1, 1, n, n) > 0.5).float()
        torch.onnx.export(model, (img, msk), name, input_names=["image", "mask"], output_names=["output"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        print("exportado", name)
