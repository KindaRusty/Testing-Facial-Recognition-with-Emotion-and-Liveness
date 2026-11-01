import random, pathlib
from PIL import Image

root = pathlib.Path("data/raw/face_kaggle/classification_data/train_data")
random.seed(0)
ids = random.sample(sorted(p for p in root.iterdir() if p.is_dir()), 20)
tiles = [
    Image.open(sorted(i.iterdir())[0]).convert("RGB").resize((128, 128), Image.NEAREST)
    for i in ids
]
sheet = Image.new("RGB", (128 * 5, 128 * 4))
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % 5) * 128, (k // 5) * 128))
pathlib.Path("results/figures").mkdir(parents=True, exist_ok=True)
sheet.save("results/figures/face_samples_train.png")