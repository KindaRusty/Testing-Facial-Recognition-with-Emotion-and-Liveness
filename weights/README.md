# weights/ — trọng số model (không commit lên git)

Chia sẻ qua Google Drive của nhóm: `SmartAttend/weights/`.

## Quy ước đặt tên

`<module>/<model>_<phiên bản>_<chỉ số chính>.pth`, ví dụ:

- `recognition/arcface_v2_auc0.953.pth`
- `liveness/mobilenetv3_v1_acer0.041.pth`
- `emotion/resnet18_v3_acc0.684.pth`

Bản tốt nhất được copy thành `<model>_best.pth`, là đường dẫn mà `configs/config.yaml` trỏ tới.

## Nhật ký trọng số

Mỗi khi upload một file lên Drive, thêm một dòng vào bảng này (bảng nằm trong git):

| Ngày | File | Người train | Dataset | Epoch | Chỉ số | Ghi chú |
|---|---|---|---|---|---|---|
| | | | | | | |
