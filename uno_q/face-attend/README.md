# Face Attend

Face recognition, liveness and expression recognition on the Arduino UNO Q, with a phone or laptop as the camera. Part of [SmartAttend](https://github.com/KindaRusty/Testing-Facial-Recognition-with-Emotion-and-Liveness).

1. Connect the board to Wi-Fi and stop other apps that use port 7000, 7443 or 8080.
2. Run the app. The first start needs internet access to install the Python packages.
3. Open `http://<board-ip>:7000`.
4. Connect one camera:
   - **Phone:** open **Use a phone as the camera** on the page, scan the QR code, accept the certificate warning and press **Start**. The phone must be on the same Wi-Fi as the board.
   - **Laptop:** install Python, then run `python -m pip install opencv-python websockets` and `python laptop_camera.py <board-ip>`. The release zip has this script in `tools/`.
5. Enter a name and click **Register face**. Look at the camera, then turn slightly left and right.

A green box is a registered person, yellow is unknown, and red is a suspected fake. The LED matrix plays a heart animation when somebody is recognised.

The pages have no password. Anyone on the same network can watch the video and change the list of people, so use a network you trust. Registered faces stay on the board in `data/gallery.npz`.
