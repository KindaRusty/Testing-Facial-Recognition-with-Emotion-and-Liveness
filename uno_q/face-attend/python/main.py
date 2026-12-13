import asyncio
import json
import logging
import os
import threading
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from arduino.app_bricks.web_ui import WebUI
from arduino.app_peripherals.camera import Camera
from arduino.app_utils import App, Bridge
from arduino.app_utils.tls_cert_manager import TLSCertificateManager
from fastapi import Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from starlette.requests import ClientDisconnect

from pipeline import Pipeline

EMOTION_MODEL = "resnet18"  # "mini_xception" is 10 times faster on the board but less accurate
HTTPS_PORT = 7443  # Phone browsers only allow the camera on an HTTPS page. Also listed in app.yaml
MAX_JPEG = 1024 * 1024

pipeline = Pipeline(EMOTION_MODEL, Path(__file__).parent.parent / "data" / "gallery.npz")
print("Speed of each model on this board:", flush=True)
for part in (pipeline.detector, pipeline.liveness, pipeline.embedder, pipeline.emotion):
    print(f"  {part.net.name:<22} {part.net.benchmark():6.1f} ms", flush=True)

latest = {"jpeg": b"", "state": "{}", "number": 0}
latest_lock = threading.Lock()
capture_ready = threading.Condition()
captured = None  # (sequence, optional decoded image, JPEG, camera FPS, capture time)
camera_owner, owner_seen = None, 0.0  # The one camera in use, and when it last sent something
phone_number = 0  # Number of the newest photo from the phone


def next_capture(after):
    with capture_ready:
        if capture_ready.wait_for(lambda: captured is not None and captured[0] != after, timeout=1):
            return captured


async def preview():
    async def frames():
        sequence = 0
        while True:
            item = await asyncio.to_thread(next_capture, sequence)
            if item is None:
                continue
            sequence, _, jpeg, _, captured_at = item
            if time.monotonic() - captured_at > 2:
                continue
            header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\nX-Frame: {sequence}\r\n\r\n"
            yield header.encode("ascii") + jpeg + b"\r\n"

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def get_state():
    now = time.monotonic()
    with capture_ready:
        item = captured
    if item is None or now - item[4] > 2:
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    with latest_lock:
        state = latest["state"]
        updated = latest.get("time", 0)
    if not updated or now - updated > 2:
        state = json.dumps({"number": 0, "fps": 0, "camera_fps": item[3], "faces": [],
                            "names": pipeline.names(), "message": pipeline.message})
    return Response(state, media_type="application/json", headers={"Cache-Control": "no-store"})


def get_frame(after: int = 0):
    """The newest frame, or 204 if the page already has it (after = its number)."""
    with latest_lock:
        jpeg, state, number = latest["jpeg"], latest["state"], latest["number"]
        updated = latest.get("time", 0)
    if number == after or not jpeg or time.monotonic() - updated > 2:
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    # JSON with ASCII escapes, so names with accents are safe in a header
    return Response(jpeg, media_type="image/jpeg", headers={"X-State": state, "Cache-Control": "no-store"})


def post_register(name: str):
    pipeline.register(name)
    return {"message": pipeline.message}


def post_remove(name: str):
    pipeline.remove(name)
    return {"message": pipeline.message}


ui = WebUI()
ui.expose_api("GET", "/frame", get_frame)
ui.expose_api("GET", "/preview", preview)
ui.expose_api("GET", "/state", get_state)
ui.expose_api("POST", "/register", post_register)
ui.expose_api("POST", "/remove", post_remove)

# tools/laptop_camera.py connects to this port and sends JPEG frames
camera = Camera("ws://0.0.0.0:8080", resolution=(640, 480), fps=30)
camera.start()

camera_times = []
ai_times = []
last_report = time.monotonic()


def rate(times, now):
    if times and now - times[-1] > 2:
        times.clear()
    times.append(now)
    del times[:-30]
    return round((len(times) - 1) / (now - times[0]), 1) if len(times) > 1 else 0


def claim(sender):
    """Called with capture_ready held. False while another camera is sending."""
    global camera_owner, owner_seen
    now = time.monotonic()
    if camera_owner not in (None, sender) and now - owner_seen < 2:
        return False
    camera_owner, owner_seen = sender, now
    return True


def is_camera_jpeg(jpeg):
    if not jpeg or len(jpeg) > MAX_JPEG or not jpeg.endswith(b"\xff\xd9"):
        return False
    try:
        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as header:
            return header.size == (640, 480) and header.mode == "RGB"
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False


def publish(frame, jpeg):
    """Called with capture_ready held, from any camera."""
    global captured
    now = time.monotonic()
    sequence = captured[0] + 1 if captured else 1
    captured = sequence, frame, jpeg, rate(camera_times, now), now
    capture_ready.notify_all()


@ui.app.websocket("/camera/jpeg")
async def jpeg_camera(socket: WebSocket):
    """Frames from tools/laptop_camera.py."""
    global camera_owner
    sender = object()
    await socket.accept()
    with capture_ready:
        accepted = claim(sender)
    try:
        if accepted:
            await socket.send_text("ready")
        while accepted:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            jpeg = message.get("bytes")
            if not is_camera_jpeg(jpeg):
                await socket.close(code=1003, reason="Expected a 640x480 RGB JPEG")
                return
            with capture_ready:
                accepted = claim(sender)
                if accepted:
                    publish(None, jpeg)
        await socket.close(code=1008, reason="Camera already in use")
    except WebSocketDisconnect:
        pass
    finally:
        with capture_ready:
            if camera_owner is sender:
                camera_owner = None


@ui.app.post("/camera/photo")
async def phone_camera(request: Request, sender: str, number: int):
    """One frame from assets/phone.html; the reply is the newest AI result.

    Not a WebSocket: iPhones refuse those with a self-signed certificate. The phone sends a few
    photos at a time, so one can arrive after a newer one; that one is skipped.
    """
    global phone_number
    jpeg = bytearray()
    try:
        async for chunk in request.stream():
            jpeg += chunk
            if len(jpeg) > MAX_JPEG:
                return Response(status_code=413)
    except ClientDisconnect:
        return Response(status_code=400)
    jpeg = bytes(jpeg)
    if not is_camera_jpeg(jpeg):
        return Response(status_code=415)
    with capture_ready:
        new_phone = camera_owner != sender
        if not claim(sender):
            return Response(status_code=409)
        if new_phone or number > phone_number:
            phone_number = number
            publish(None, jpeg)
    return get_state()


@ui.app.get("/phone-url")
def phone_url(request: Request):
    return {"url": f"https://{os.getenv('HOST_IP') or request.url.hostname}:{HTTPS_PORT}/phone.html"}


def serve_https():
    """Serve the same pages as port 7000 over HTTPS."""
    try:
        certificate, key = TLSCertificateManager.get_or_create_certificates()
        uvicorn.run(ui.app, host="0.0.0.0", port=HTTPS_PORT, ssl_certfile=certificate, ssl_keyfile=key,
                    lifespan="off", log_level="warning")
    except (Exception, SystemExit):
        logging.exception("The phone camera page is not available")


def capture_loop():
    frame = camera.capture()
    if frame is None:
        return
    with capture_ready:
        if not claim("port 8080"):
            return
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if ok:
        with capture_ready:
            if claim("port 8080"):
                publish(frame, encoded.tobytes())


def analyse(item):
    global last_report
    sequence, frame, jpeg, camera_fps, capture_time = item
    start = time.perf_counter()
    if frame is None:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED)
        if frame is None:
            return
    faces, new = pipeline.process(frame)
    elapsed = (time.perf_counter() - start) * 1000
    now = time.monotonic()
    fps = rate(ai_times, now)
    state = {"faces": faces, "names": pipeline.names(), "message": pipeline.message,
             "fps": fps, "camera_fps": camera_fps, "ms": round(elapsed), "number": sequence}
    with latest_lock:
        latest.update(jpeg=jpeg, state=json.dumps(state), number=sequence, time=capture_time)

    for name in new:
        print(f"Recognized: {name}", flush=True)
        Bridge.call("person_recognized")
    if now - last_report > 5 and faces:
        last_report = now
        stages = ", ".join(f"{stage} {ms:.0f}" for stage, ms in pipeline.timings.items())
        print(f"{fps:.1f} FPS, {elapsed:.0f} ms this frame ({stages})", flush=True)


def analysis_loop():
    sequence = 0
    while True:
        item = next_capture(sequence)
        if item is not None:
            sequence = item[0]
            try:
                analyse(item)
            except Exception:
                logging.exception("Could not analyze camera frame %s", sequence)
                time.sleep(0.25)


threading.Thread(target=analysis_loop, name="face-analysis", daemon=True).start()
threading.Thread(target=serve_https, name="https", daemon=True).start()
App.run(user_loop=capture_loop)
