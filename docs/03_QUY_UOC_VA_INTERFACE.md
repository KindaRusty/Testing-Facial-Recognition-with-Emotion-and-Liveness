# 03 — Quy ước làm việc và interface giữa các module

> Đọc kỹ mục 2 (Interface). Đây là "hợp đồng" giúp 4 người làm song song mà không phải chờ nhau.

---

## 1. Quy trình Git

### 1.1 Nhánh

```
main     ← stable only; merged from dev at milestone 2 (15/11) and code freeze (18/11)
 └── dev ← integration branch; everyone opens PRs into it
      ├── feature/tv1-triplet
      ├── feature/tv1-face-db
      ├── feature/tv2-liveness-model
      ├── feature/tv3-emotion-resnet
      └── feature/tv4-pipeline
```

### 1.2 Quy trình hằng ngày

```bash
git checkout dev && git pull                     # 1. get the latest code
git checkout -b feature/tv1-arcface              # 2. branch off for the new task
# ... code ...
pytest                                           # 3. run tests before committing
git add src/smartattend/recognition/arcface.py   # 4. stage specific files (avoid a blind "git add .")
git commit -m "recognition: add ArcFace head"
git push -u origin feature/tv1-arcface           # 5. push, then open a Pull Request into dev on GitHub
```

### 1.3 Quy tắc

| Quy tắc | Lý do |
|---|---|
| **Không push thẳng vào `main`** | `main` là bản để demo và nộp |
| PR vào `dev` cần **1 người khác duyệt** (đọc qua, chạy thử nếu là code app) | Mọi người đều biết code của nhau, giúp ích khi phỏng vấn |
| Mỗi người **chỉ sửa thư mục của mình** + file mình được giao | Tránh xung đột |
| Muốn sửa `common/` hoặc `configs/config.yaml` → **báo nhóm trước** | Ảnh hưởng mọi người |
| **Không commit** data, weights, `kaggle.json`, video, notebook còn output | Đã chặn trong `.gitignore`, nhưng vẫn phải cẩn thận |
| Pull `dev` vào nhánh mình ít nhất 2 ngày/lần | Xung đột nhỏ dễ xử lý hơn xung đột lớn |

### 1.4 Commit message

Dạng `<module>: <việc đã làm>`, tiếng Anh, ngắn gọn:

```
recognition: add batch-hard triplet loss
detection: add MediaPipe detector with eye alignment
liveness: extract frames from self-collected videos
emotion: add class weights for imbalanced FER-2013
app: wire detection -> liveness -> recognition -> emotion pipeline
docs: update timeline after milestone 1
```

### 1.5 Phân quyền thư mục

| Thư mục / file | Chủ sở hữu | Người khác có được sửa? |
|---|---|---|
| `src/smartattend/detection/` | Hùng (TV1) | Không (tạo PR và nhờ Hùng duyệt) |
| `src/smartattend/recognition/` | Hùng (TV1) | Không |
| `src/smartattend/liveness/` | Hiếu (TV2) | Không |
| `src/smartattend/emotion/` | Hưng (TV3) | Không |
| `src/smartattend/app/` | Kiên (TV4) | Không |
| `src/smartattend/common/` | Cả nhóm | Báo nhóm trước khi sửa |
| `configs/config.yaml` | Cả nhóm | Chỉ sửa **phần của mình** |
| `results/` | Kiên quản lý (biên tập report) | Mọi người thêm file của mình |
| `docs/` | Cả nhóm | Có |

---

## 2. Interface giữa các module (BẮT BUỘC TUÂN THỦ)

Định nghĩa trong `src/smartattend/common/interfaces.py`. Pipeline của Kiên **chỉ** gọi qua các lớp này, nên model thật và model giả thay thế cho nhau được.

### 2.1 Quy ước ảnh

```
Webcam ──(BGR uint8, any size)──► FaceDetector (TV1)
                                              │
                         aligned RGB uint8 face (112, 112, 3)
                                              │
          ┌───────────────────────┬───────────┴───────────┐
          ▼                       ▼                       ▼
   FaceEmbedder (TV1)    LivenessChecker (TV2)   EmotionClassifier (TV3)
   resizes internally    resizes internally      converts to 48×48 grayscale
```

- **Thứ tự chạy** do pipeline của Kiên quyết định: detection → liveness → recognition → emotion (mặt SPOOF dừng sau liveness). Sơ đồ trên chỉ thể hiện **định dạng dữ liệu**: cả 3 model đều nhận cùng một ảnh mặt.
- **Chỉ detector nhận frame BGR** (định dạng mặc định của OpenCV). Mọi thứ giữa các module là **RGB**.
- Mỗi model **tự xử lý bên trong**: resize, chuẩn hoá (normalize), chuyển grayscale. App không cần biết model cần gì.

### 2.2 Bốn lớp

| Lớp | Người viết | Hàm | Đầu vào | Đầu ra |
|---|---|---|---|---|
| `FaceDetector` | TV1 | `detect(frame_bgr)` | frame BGR | `list[DetectedFace]` gồm `box (x,y,w,h)`, `face` RGB 112×112, `score` |
| `FaceEmbedder` | TV1 | `embed(face)` | RGB 112×112 | `np.ndarray (512,) float32`, **đã chuẩn hoá L2** |
| `LivenessChecker` | TV2 | `check(face)` | RGB 112×112 | `LivenessResult(is_real: bool, score: float ∈ [0,1])`, score là **xác suất mặt THẬT** |
| `EmotionClassifier` | TV3 | `predict(face)` | RGB 112×112 | `EmotionResult(label: str, probs: (7,))`, nhãn theo `EMOTION_LABELS` |

Ngoài 4 interface trên, Hùng cung cấp thêm **`FaceDatabase`** (`enroll`, `identify`, `find_duplicate`) trong `recognition/face_db.py`. Đặc tả nằm trong `members/TV1_FACE_DETECTION_RECOGNITION.md` mục 3.5.

### 2.3 Mẫu cài đặt một model thật

```python
# src/smartattend/recognition/inference.py  (TV1)
import numpy as np
import torch

from smartattend.common.config import load_config, resolve
from smartattend.common.interfaces import FaceEmbedder
from smartattend.common.metrics import l2_normalize


class TorchFaceEmbedder(FaceEmbedder):
    def __init__(self, cfg: dict | None = None, device: str | None = None):
        cfg = (cfg or load_config())["recognition"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(cfg)                     # defined by TV1
        state = torch.load(resolve(cfg["weights"]), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def embed(self, face: np.ndarray) -> np.ndarray:
        x = preprocess(face).to(self.device)              # resize + normalize EXACTLY as in training
        emb = self.model(x).cpu().numpy()[0]
        return l2_normalize(emb).astype(np.float32)
```

### 2.4 Kiểm tra tuân thủ

Khi có model thật, thêm nó vào danh sách `parametrize` trong `tests/test_interfaces.py` rồi chạy `pytest`. **PR nào làm test fail sẽ không được merge.**

### 2.5 Tính độ tương đồng: một chỗ duy nhất

Dùng `smartattend.common.metrics.similarity_score(a, b, metric)` ở **cả** script đánh giá ROC **lẫn** `FaceDatabase` (đều của Hùng), và trong innovation gom cụm người lạ của Kiên. Hàm này luôn trả về giá trị "**cao hơn = giống hơn**" (Euclidean được đổi dấu). Nhờ vậy ngưỡng chọn từ ROC dùng thẳng trong app được, không bị nhầm chiều.

---

## 3. File cấu hình `configs/config.yaml`

- **Không hard-code** đường dẫn, ngưỡng, tên file weights trong code. Luôn đọc qua `load_config()` và `resolve()`.
- Mỗi người chỉ sửa **mục của mình** (`recognition`, `liveness`, `emotion`, `app`).
- Ngưỡng là **kết quả thí nghiệm**: khi đổi ngưỡng, ghi lý do và nguồn vào commit message, ví dụ `recognition: threshold 0.45 -> 0.52 (EER point, see results/tables/recognition_auc.csv)`.

---

## 4. Quy ước code

> 🌐 **Ngôn ngữ: toàn bộ code dùng tiếng Anh.** Bao gồm tên biến/hàm/lớp, comment, docstring, thông báo log và lỗi, **chữ hiển thị trên giao diện**, commit message, tên nhánh, README trong source code. Chỉ các file plan nội bộ trong `docs/` được viết tiếng Việt.
> Lý do: source code và video demo được nộp cho giảng viên, và report viết bằng tiếng Anh, nên giao diện xuất hiện trong ảnh chụp và video cũng phải là tiếng Anh.

| Quy ước | Ví dụ |
|---|---|
| Comment ngắn, giải thích **vì sao** chứ không lặp lại code làm gì | `# Average over frames so the label does not flicker` thay vì `# compute mean` |
| Docstring cho mọi module, lớp public, hàm public | `"""Return an L2-normalised float32 vector of shape (512,)."""` |
| Chữ trên giao diện bằng tiếng Anh | `"Unknown person"`, `"Register"`, `"Checked in at 08:31"` |
| Tên file, hàm, biến: `snake_case` | `train_triplet.py`, `compute_auc()` |
| Tên lớp: `PascalCase` | `TorchFaceEmbedder` |
| Hằng số: `UPPER_CASE` | `FACE_SIZE` |
| Mỗi file train chạy được bằng dòng lệnh với tham số | `python -m smartattend.recognition.train --loss triplet --epochs 30` |
| Không để `print` debug trong code đã merge | Dùng `logging` hoặc `tqdm` |
| Seed cố định trong mọi script train | `seed_everything(42)` |
| Đường dẫn dùng `pathlib.Path` | Chạy được trên cả Windows lẫn macOS |

**Cấu trúc file gợi ý cho mỗi module ML (TV1–TV3):**

```
src/smartattend/<module>/
├── __init__.py
├── dataset.py      # Dataset / DataLoader / augmentation
├── models.py       # network architecture (backbone + head)
├── losses.py       # custom loss functions (if any)
├── train.py        # training loop, checkpointing, appends to experiments.csv
├── evaluate.py     # metrics; writes tables to results/tables and figures to results/figures
└── inference.py    # interface implementation used by the app
```

---

## 5. Chia sẻ weights

1. Train xong → đặt tên theo quy ước trong `weights/README.md`, ví dụ `arcface_v2_auc0.953.pth`.
2. Upload lên Drive `SmartAttend/weights/<module>/`.
3. Thêm một dòng vào **bảng nhật ký** trong `weights/README.md` (bảng này nằm trong git).
4. Bản tốt nhất → copy thành `<model>_best.pth` và cập nhật `configs/config.yaml`.
5. Nhắn nhóm: *"Đã có weights mới cho <module>, AUC/ACER/Acc = …"*

> Chỉ lưu `state_dict` (`torch.save(model.state_dict(), path)`), không lưu cả object model. File nhỏ hơn và không hỏng khi code thay đổi.

---

## 6. Chia quota GPU

Google Sheet **"GPU booking"** (Kiên quản lý, trong vai trò PM):

| Tài khoản Kaggle | Chủ | Tuần 1 | Tuần 2 | Tuần 3 | Tuần 4 |
|---|---|---|---|---|---|
| kaggle-hung-tv1 | Hùng | Softmax/Triplet | Triplet/ArcFace | ArcFace | Innovation A (nếu chọn) |
| kaggle-hieu | Hiếu | Liveness | Liveness | Liveness | dự phòng |
| kaggle-hung-tv3 | Hưng | Emotion | Emotion | dự phòng | dự phòng |
| kaggle-kien | Kiên | **Hùng: Triplet (phụ)** | **Hùng** | dự phòng | dự phòng |

Kiên hầu như không cần GPU, nên quota của Kiên nhường cho **Hùng**, module tốn GPU nhất. Mỗi người tự dùng tài khoản của mình; nhờ người khác chạy hộ bằng cách chia sẻ notebook, **không chia sẻ mật khẩu**.

---

## 7. Nhật ký thí nghiệm `results/tables/experiments.csv`

**Mỗi lần train đều phải ghi**, kể cả lần thất bại. Đây là nguyên liệu chính cho phần Results/Discussion và cho phỏng vấn ("em đã thử những gì?").

```csv
date,member,module,run_name,backbone,loss,lr,batch_size,epochs,optimizer,augmentation,metric_name,metric_value,weights_file,notes
2026-10-29,TV1,recognition,softmax_v1,resnet18,ce,0.1,256,20,sgd,flip+crop,auc_cosine,0.912,softmax_v1_auc0.912.pth,baseline
2026-11-02,TV1,recognition,triplet_v1,resnet18,triplet_m0.3,0.001,128,30,adam,flip+crop,auc_cosine,0.701,-,collapsed after epoch 5 -> lower lr
```

---

## 8. Thế nào là "XONG" (Definition of Done)

Một việc chỉ được tính là xong khi:

- [ ] Code nằm trong `dev` qua PR đã được duyệt
- [ ] `pytest` pass
- [ ] Chạy được trên máy của **người khác** (ít nhất là máy của Kiên, người tích hợp)
- [ ] Kết quả đã ghi vào `experiments.csv` và có biểu đồ/bảng trong `results/`
- [ ] Weights đã upload lên Drive và ghi vào nhật ký
- [ ] Có 3–5 gạch đầu dòng nháp cho report (đã làm gì, vì sao chọn vậy)

---

## 9. GitHub Issues, Project và theo dõi đóng góp

**Issues:** toàn bộ việc trong plan đã có sẵn thành Issue **#4–#68**:
- 5 issue cha (epic): **#4** cả nhóm · **#5** Hùng · **#6** Hiếu · **#7** Hưng · **#8** Kiên. Mỗi epic có thanh tiến độ của các sub-issue.
- Label: module (`detection-recognition`, `liveness`, `emotion`, `integration`, `report`, `pm`, `shared`), ưu tiên (`P0`, `P1`), tuần (`week-1` … `week-5`), loại (`epic`, `milestone`, `innovation`).
- Đầu mỗi Issue ghi sẵn **Owner · Due · Estimate · Priority**.
- **Project và Milestones** phải tạo bằng giao diện GitHub: làm theo checklist trong Issue **#9** (Kiên).

**Quy tắc khi làm việc với Issue:**
- PR ghi `Closes #<số>` trong mô tả, để khi merge thì Issue tự đóng và thẻ tự chuyển sang Done.
- Khi đóng Issue, điền trường **Actual hours** trên Project.
- Bị chặn: thêm label `blocked` và ghi rõ đang chờ ai. Cần giúp: label `help-wanted`. Đề xuất ý tưởng: tạo Issue mới với label `idea`.

**Bằng chứng cho phiếu peer evaluation** (6 tiêu chí, mỗi tiêu chí 1–5 điểm):

| Tiêu chí | Bằng chứng |
|---|---|
| Dependability | Ngày đóng Issue so với Due date; điểm danh trong `docs/meetings/` |
| Intellectual Contribution | Issue có label `idea`; cột "Proposed by" trong biên bản họp |
| Overall Contribution | Issue đã đóng, PR đã merge, **PR review cho người khác** |
| Quality & effort | Estimate so với Actual hours; số vòng sửa sau review; test pass |
| Interacting with teammates | Bình luận trong review, Issue `help-wanted` đã hỗ trợ |
| Knowledge & skills | Kết quả model, `experiments.csv`, buổi giảng chéo (#62) |

- Mỗi người **commit bằng tài khoản của chính mình**. Khi làm cặp, thêm dòng `Co-authored-by: Tên <email>` vào commit.
- Report trên Google Docs: biên tập phần của người khác bằng chế độ **Suggesting**.
- Số commit hay số dòng code **không** phản ánh chất lượng. Dữ liệu chỉ là bằng chứng tham khảo, không thay cho đánh giá trung thực.

**Biên bản họp:** copy `docs/meetings/TEMPLATE.md` thành `docs/meetings/YYYY-MM-DD.md` cho mỗi buổi họp (Issue #46).

---

## 10. Đạo đức và quyền riêng tư

- Chỉ thu ảnh/video khuôn mặt của **thành viên trong nhóm** (và người khác **có đồng ý bằng văn bản**). Mẫu form đồng ý nằm trong `members/TV2_ANTI_SPOOFING.md`.
- Dữ liệu tự quay **chỉ lưu trong Drive của nhóm**, không công khai, **xoá sau khi kết thúc môn học**.
- Report nên có một đoạn ngắn về đạo đức: đồng ý của người dùng, lưu embedding thay vì ảnh, rủi ro của việc giám sát cảm xúc nơi làm việc. Đây là điểm cộng cho phần Discussion.
