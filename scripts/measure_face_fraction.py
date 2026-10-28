import pathlib, random
import cv2
import mediapipe as mp
import numpy as np

root = pathlib.Path("data/raw/face_kaggle/classification_data/train_data")
random.seed(0)
ids = random.sample(sorted(p for p in root.iterdir() if p.is_dir()), 300)
det = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

fracs, cx, cy = [], [], []
for d in ids:
    img = cv2.imread(str(sorted(d.iterdir())[0]))
    if img is None:
        continue
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)  # 64px is too small to detect reliably
    res = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.detections:
        continue
    best = max(res.detections, key=lambda r: r.score[0])
    bb = best.location_data.relative_bounding_box
    fracs.append(max(bb.width, bb.height))
    cx.append(bb.xmin + bb.width / 2)
    cy.append(bb.ymin + bb.height / 2)

f = float(np.median(fracs))
print(f"detected {len(fracs)}/300 images")
print(f"median face-box size = {f:.2f} of image side; centre = ({np.median(cx):.2f}, {np.median(cy):.2f})")
print(f"suggested face.margin = {(1 / f - 1) / 2:.2f}")