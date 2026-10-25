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
| | | | | | | |
