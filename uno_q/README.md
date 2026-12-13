# SmartAttend on the Arduino UNO Q

**English** | [Tiếng Việt](README.vi.md)

This folder runs the SmartAttend models on an Arduino UNO Q (4 GB). A laptop or a phone sends its camera video to the board over USB or Wi-Fi. The board detects faces, checks liveness, recognises registered people and predicts expressions, then shows the result on a web page. The LED matrix plays a heart animation when somebody is recognised.

The board app is separate from the desktop app. It has its own gallery, and it does not record attendance.

| Path | Contents |
|---|---|
| `face-attend/` | The App Lab app: `python/` (AI and web server), `assets/` (web pages), `sketch/` (LED matrix) |
| `tools/laptop_camera.py` | Sends the laptop camera to the board |
| `tools/export_models.py` | Converts the trained weights to ncnn for the board |
| `tools/build_release.py` | Packs the app and its models into one zip |

## Set up

You need an UNO Q set up with [Arduino App Lab](https://www.arduino.cc/en/software/) and connected to Wi-Fi. Run the commands from the repository root, in the [project environment](../README.md#quick-start).

### 1. Make the board models

Model files are not in git. Place the [trained weights](../README.md#2-add-the-model-weights) in `weights/`, including `weights/emotion/mini_xception_best.pth`, then convert them:

```powershell
python -m pip install ncnn pnnx websockets
python uno_q/tools/export_models.py
```

This writes the `.ncnn.param` and `.ncnn.bin` files and `meta.json` to `face-attend/python/models/`. The face detector `detector.onnx` is already there.

### 2. Copy the app to the board and start it

```powershell
scp -r uno_q/face-attend arduino@<board-ip>:/home/arduino/ArduinoApps/
```

In a terminal on the board:

```bash
arduino-app-cli app start ~/ArduinoApps/face-attend
arduino-app-cli app logs ~/ArduinoApps/face-attend --follow
```

The first start needs internet access to install the Python packages. Stop other apps that use port 7000, 7443 or 8080 first.

To share a version that needs neither this repository nor the weights, build a release zip:

```powershell
python uno_q/tools/build_release.py 1.0.0
```

It writes `dist/face-attend-uno-q-v1.0.0.zip`. Import that file in Arduino App Lab, or unzip it and copy the `face-attend` folder to the board as above. Copying over an older version keeps the registered people.

### 3. Connect a camera

Open `http://<board-ip>:7000`. One camera can send at a time.

**Laptop camera over Wi-Fi**

```powershell
python uno_q/tools/laptop_camera.py <board-ip>
```

**Laptop camera over USB**, which is smoother. Use `adb` from the Arduino tools folder, then open `http://127.0.0.1:7000`:

```powershell
$adb = "$env:LOCALAPPDATA\Arduino15\packages\arduino\tools\adb\32.0.0\adb.exe"
& $adb -d forward tcp:7000 tcp:7000
& $adb -d forward tcp:8080 tcp:8080
python uno_q/tools/laptop_camera.py 127.0.0.1
```

**Phone camera**, with the phone on the same Wi-Fi as the board:

1. On the board's page, open **Use a phone as the camera** and scan the QR code.
2. Accept the certificate warning. The board signs its own certificate, because phone browsers only allow the camera on HTTPS pages.
3. Press **Start** and allow the camera.

Restart the app after the board joins another Wi-Fi, so that the QR code has the new address. Some guest networks block traffic between devices; use a hotspot there.

### 4. Register people

Enter a name on the page and click **Register face**. The board takes 8 photos while the person turns slightly left and right.

## How it differs from the desktop app

- **Networks:** ncnn runs the three face networks and ONNX Runtime runs the MediaPipe face detector. The preprocessing matches the desktop app.
- **Scheduling:** detection and liveness run on every analysed frame. At most one recognition or expression job runs per frame, so a name can appear a few frames later when several people arrive together.
- **Video:** it is streamed separately from the AI, which always takes the newest frame.
- **Matching:** plain cosine similarity with a threshold of 0.60. In the test below, the cohort score normalisation of the desktop code gave strangers a name far more often.

To change the trade-offs, edit `MATCH_THRESHOLD` and `RECOGNITION_EVERY` in `python/pipeline.py`, or set `EMOTION_MODEL = "mini_xception"` in `python/main.py` for a faster, less accurate expression model.

## Results

### Speed

Readings from the app's page with a laptop camera over USB:

| Faces | AI |
|---:|---:|
| 1 | 20.1 FPS |
| 2 | 12.3 FPS |
| 3 | 10.7 FPS |

A phone over Wi-Fi sent a median of 25 FPS (19 to 29) during a 30-second test. The AI ran at a median of 18.6 FPS with one face.

Moving the face networks from ONNX Runtime to ncnn and scheduling the heavy jobs cut the mean processing time per frame:

| Faces | Before | After |
|---:|---:|---:|
| 1 | 490 ms | 47 ms |
| 2 | 810 ms | 73 ms |
| 3 | 1,136 ms | 87 ms |

This test used 60 JPEG frames per scene and skipped the first 10. It includes JPEG decoding and encoding.

### Accuracy

These results come from the team's recordings of four people, replayed on a laptop through the board's pipeline. The threshold was chosen on the same recordings, so results with other people may be worse.

| Case | Result |
|---|---|
| Registered person, other recordings (including dark and far) | 1,024 of 2,040 face frames correct (50.2%), 937 unknown (45.9%), 25 wrong name (1.2%), 54 marked fake (2.6%) |
| Person who is not registered | 158 of 962 face frames given a name (16.4%) |
| Spoof recordings | 753 of 756 face frames marked fake (99.6%); some of them may have been used to train the liveness model |

## Privacy

Face embeddings are stored on the board in `face-attend/data/gallery.npz`; photos are not saved. The pages have no password. Anyone on the same network can watch the video, add or remove people, and send video when no other camera is active. Use the app on a network you trust.

## Third-party files

- `python/models/detector.onnx`: face detector from [MediaPipe](https://github.com/google-ai-edge/mediapipe) 0.10.21 (Apache 2.0), converted with tf2onnx
- `assets/qrcode.min.js`: [QRCode.js](https://github.com/davidshimjs/qrcodejs) ([MIT](face-attend/assets/qrcode.LICENSE.txt))
- `sketch/heart_frames.h`: from Arduino's examples (MPL 2.0)
