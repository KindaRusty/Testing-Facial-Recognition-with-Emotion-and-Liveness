"""Convert the trained SmartAttend models to ncnn for the board.

python uno_q/tools/export_models.py

Needs the .pth files in weights/ and, besides the packages of this repository: pip install ncnn pnnx
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import ncnn
import numpy as np
import pnnx
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "uno_q" / "face-attend" / "python" / "models"


def export(name, model, shape):
    """Trace the model, convert it with pnnx and compare the result with PyTorch."""
    model.eval()
    with tempfile.TemporaryDirectory() as folder:
        torch.jit.trace(model, torch.rand(shape)).save(f"{folder}/{name}.pt")
        # fp16=1 stores half-size weights; ncnn turns them back into float32 when it loads them
        subprocess.run([pnnx.EXEC_PATH, f"{name}.pt", f"inputshape=[{','.join(map(str, shape))}]", "fp16=1"],
                       cwd=folder, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for kind in ("param", "bin"):
            shutil.copy(f"{folder}/{name}.ncnn.{kind}", OUT)
    net = ncnn.Net()
    net.load_param(str(OUT / f"{name}.ncnn.param"))
    net.load_model(str(OUT / f"{name}.ncnn.bin"))
    worst = 0.0
    for seed in range(5):
        x = torch.rand(shape, generator=torch.Generator().manual_seed(seed))
        with torch.inference_mode():
            expected = model(x)[0].numpy()
        values = np.ascontiguousarray(x[0].numpy())
        with net.create_extractor() as extractor:
            data = ncnn.Mat(values)
            extractor.input("in0", data)
            output = np.array(extractor.extract("out0")[1]).copy()
        worst = max(worst, float(np.abs(output - expected).max()))
    size = (OUT / f"{name}.ncnn.bin").stat().st_size / 1e6
    print(f"{name:<24} {size:5.1f} MB, largest output difference to PyTorch {worst:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=ROOT, help="SmartAttend folder with the weights (default: this one)")
    root = parser.parse_args().project
    sys.path.insert(0, str(root / "src"))
    from smartattend.app.torch_models import TorchFaceEmbedder
    from smartattend.common.interfaces import EMOTION_LABELS
    from smartattend.emotion.dataset import IMAGEFOLDER_EMOTION_LABELS
    from smartattend.emotion.inference import TorchEmotionClassifier
    from smartattend.liveness.inference import TorchLivenessChecker

    cfg = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    rec, emo, live = cfg["recognition"], cfg["emotion"], cfg["liveness"]
    OUT.mkdir(parents=True, exist_ok=True)

    embedder = TorchFaceEmbedder(root / rec["weights"], rec)
    export("recognition", embedder.model, (1, 3, embedder.input_size, embedder.input_size))
    checker = TorchLivenessChecker(root / live["weights"], cfg)
    export("liveness", checker.model, (1, 3, checker.img_size, checker.img_size))
    normalize = checker.transform.transforms[-1]
    meta = {
        "face": cfg["face"],
        "recognition": {"size": embedder.input_size, "margin": rec["min_margin"], "top_k": rec["top_k"]},
        "liveness": {"size": checker.img_size, "live_index": checker.live_index, "threshold": checker.threshold,
                     "mean": list(normalize.mean), "std": list(normalize.std), "smooth": live["smooth_window"]},
        "registration": {k: cfg["app"][f"registration_{k}"] for k in ("samples", "min_det_score", "min_sharpness")},
    }
    for name, weights in (("resnet18", emo["weights"]), ("mini_xception", "weights/emotion/mini_xception_best.pth")):
        classifier = TorchEmotionClassifier(root / weights, emo)
        export(f"emotion_{name}", classifier.model, (1, 1, classifier.input_size, classifier.input_size))
        order = IMAGEFOLDER_EMOTION_LABELS if classifier._remap_from_imagefolder else EMOTION_LABELS
        meta[f"emotion_{name}"] = {"size": classifier.input_size, "crop": classifier.center_crop_ratio,
                                   "labels": list(order), "alpha": emo["ema_alpha"],
                                   "neutral_gate": emo["neutral_gate_threshold"]}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
