"""Model definitions for face anti-spoofing (liveness) detection."""
import timm
import torch.nn as nn

MODEL_NAME = "mobilenetv3_small_100"
NUM_CLASSES = 2  # 0 = live, 1 = spoof (alphabetical order of folder names)


def build_model(
    name: str = MODEL_NAME,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """MobileNetV3-Small with ImageNet init; all layers trainable."""
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    for p in model.parameters():
        p.requires_grad = True  # fine-tune everything
    return model


if __name__ == "__main__":
    import torch

    m = build_model(pretrained=False)
    out = m(torch.randn(2, 3, 224, 224))
    print(out.shape)  # expected: torch.Size([2, 2])