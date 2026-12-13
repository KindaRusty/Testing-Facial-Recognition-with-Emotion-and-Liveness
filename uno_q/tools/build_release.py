"""Pack the board app and its models into one zip for Arduino App Lab.

python uno_q/tools/build_release.py <version>

The zip goes to dist/, which git ignores. Run export_models.py first if the models are missing.
"""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "uno_q" / "face-attend"
MODELS = ["detector.onnx", "meta.json"] + [
    f"{name}.ncnn.{kind}" for name in ("recognition", "liveness", "emotion_resnet18", "emotion_mini_xception")
    for kind in ("param", "bin")]


def release_files():
    """Name in the zip -> file. Only known files, so registered faces and keys can never get in."""
    files = {name: APP / name for name in ("app.yaml", "README.md")}
    for pattern in ("assets/*", "python/*.py", "python/requirements.txt", "sketch/*"):
        files.update({path.relative_to(APP).as_posix(): path for path in APP.glob(pattern) if path.is_file()})
    files.update({f"python/models/{name}": APP / "python" / "models" / name for name in MODELS})
    files["tools/laptop_camera.py"] = ROOT / "uno_q" / "tools" / "laptop_camera.py"
    files["LICENSE"] = ROOT / "LICENSE"
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="for example 1.0.0")
    version = parser.parse_args().version
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        parser.error("the version must look like 1.0.0")
    files = release_files()
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise SystemExit("Missing files, run export_models.py first:\n  " + "\n  ".join(missing))
    json.loads(files["python/models/meta.json"].read_text())

    target = ROOT / "dist" / f"face-attend-uno-q-v{version}.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            info = zipfile.ZipInfo(f"face-attend/{name}")  # Fixed date: the same files give the same zip
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            data = path.read_bytes()
            if path.suffix not in (".bin", ".onnx"):
                data = data.replace(b"\r\n", b"\n")
            archive.writestr(info, data)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{target}\n{len(files)} files, {target.stat().st_size / 1e6:.1f} MB, SHA-256 {digest}")


if __name__ == "__main__":
    main()
