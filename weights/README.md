# weights/ - model weights (never committed to git)

Shared via the team Google Drive folder `SmartAttend/weights/`.

## Naming convention

`<module>/<model>_<version>_<key metric>.pth`, for example:

- `recognition/arcface_v2_auc0.953.pth`
- `liveness/mobilenetv3_v1_acer0.041.pth`
- `emotion/resnet18_v3_acc0.684.pth`

The best version is also copied to `<model>_best.pth`, which is the path referenced in `configs/config.yaml`.

## Weights log

Add one row every time a file is uploaded to Drive (this table is tracked in git):

| Date | File | Trained by | Dataset | Epochs | Metric | Notes |
|---|---|---|---|---|---|---|
| 2026-10-28 | `emotion/mini_xception_best.pth` | Hung (TV3) | FER-2013 | 60 | Acc 59.91%, F1 0.5625 | Trained from scratch (~57k params), 48x48, disgust recall 72.07%, CPU latency 2.66ms |
| 2026-11-01 | `emotion/resnet18_best.pth` | Hung (TV3) | FER-2013 | 30 | Acc 66.69%, F1 0.6359 | ImageNet fine-tune, layer-wise LR, 96x96, disgust recall 70.27%, CPU latency 14.35ms |
