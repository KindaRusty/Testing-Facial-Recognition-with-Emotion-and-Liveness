"""TorchLivenessChecker: the app's liveness model (Member 2, Nguyen Huu Hieu).

Loads a checkpoint written by `liveness/train.py`:

    {"state_dict", "class_to_idx": {"live": 0, "spoof": 1}, "mean", "std", "img_size", "arch"?}

and implements `LivenessChecker.check(face_rgb_112) -> LivenessResult(is_real, score)` where
score is P(real). The class index of "live" is read from the checkpoint, never assumed:
train.py uses ImageFolder (live=0, spoof=1), while the dataset tools use real=1.

Preprocessing is the same as train.py's validation transform (PIL resize to img_size,
ToTensor, ImageNet mean/std), so a 112x112 crop from the app's detector is seen exactly as
the validation images were.

The score of one frame is returned as is. Temporal smoothing (liveness.smooth_window) is
done per tracked face in the pipeline, because one checker instance sees every face in the
frame and smoothing here would mix two people's scores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms as T

from smartattend.common.interfaces import LivenessChecker, LivenessResult

DEFAULT_ARCH = "mobilenetv3_small_100"


class TorchLivenessChecker(LivenessChecker):
    def __init__(self, weights_path: str | Path, cfg: dict[str, Any] | None = None, device: str = "cpu"):
        live_cfg = (cfg or {}).get("liveness", {})
        self.device = torch.device(device)
        # weights_only=True: the checkpoint holds only tensors and plain data, so a tampered .pth cannot
        # run code on load (pickle). mobilenetv3_v2.pth loads this way unchanged.
        ckpt = torch.load(Path(weights_path), map_location=self.device, weights_only=True)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"{weights_path} is not a liveness/train.py checkpoint (no 'state_dict')")

        class_to_idx = ckpt.get("class_to_idx", {"live": 0, "spoof": 1})
        if set(class_to_idx) != {"live", "spoof"}:
            raise ValueError(f"unexpected class_to_idx {class_to_idx}")
        self.live_index = int(class_to_idx["live"])

        self.arch = ckpt.get("arch") or live_cfg.get("backbone", DEFAULT_ARCH)
        self.img_size = int(ckpt.get("img_size") or live_cfg.get("input_size", 112))
        self.threshold = float(live_cfg.get("threshold", 0.5))
        mean = tuple(ckpt.get("mean", (0.485, 0.456, 0.406)))
        std = tuple(ckpt.get("std", (0.229, 0.224, 0.225)))

        self.model = timm.create_model(self.arch, pretrained=False, num_classes=2)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.transform = T.Compose([
            T.Resize((self.img_size, self.img_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        self.warning = None  # read by the app's model loader

    @torch.inference_mode()
    def score(self, face: np.ndarray) -> float:
        """P(real) for one RGB uint8 face crop."""
        if face.ndim != 3 or face.shape[2] != 3:
            raise ValueError(f"expected an RGB face crop (H, W, 3), got shape {face.shape}")
        x = self.transform(Image.fromarray(np.ascontiguousarray(face))).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        return float(probs[self.live_index])

    def check(self, face: np.ndarray) -> LivenessResult:
        s = self.score(face)
        return LivenessResult(is_real=s >= self.threshold, score=s)
