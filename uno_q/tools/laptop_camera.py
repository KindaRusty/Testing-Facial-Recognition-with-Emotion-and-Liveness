"""Use this laptop's camera as the camera of the "Face Attend" app.

python uno_q/tools/laptop_camera.py <board-ip>
"""
import argparse
import math
import sys
import time
from contextlib import ExitStack, contextmanager

import cv2
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import connect


@contextmanager
def connect_camera(host, port):
    with ExitStack() as stack:
        if port is None:
            try:
                socket = stack.enter_context(connect(f"ws://{host}:7000/camera/jpeg", compression=None, open_timeout=3))
            except (InvalidHandshake, OSError):
                port = 8080  # Board running the original camera service.
            else:
                if socket.recv(timeout=3) != "ready":
                    raise OSError("Unexpected reply from the JPEG camera")
                yield socket
                return
        yield stack.enter_context(connect(f"ws://{host}:{port}/?raw=true&client_name=laptop", compression=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("host", help="IP address of the UNO Q")
    parser.add_argument("--port", type=int, help="use the original camera protocol on this port")
    parser.add_argument("--source", default="0", help="camera number or video file")
    parser.add_argument("--fps", type=float, default=30, help="target frames per second (default 30)")
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive and finite")

    if args.source.isdigit():
        camera = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    else:
        camera = cv2.VideoCapture(args.source)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if args.source.isdigit():
        camera.set(cv2.CAP_PROP_FPS, args.fps)
    if not camera.isOpened():
        raise SystemExit("Cannot open the camera. Is another app using it?")

    interval = 1 / args.fps
    next_frame = time.monotonic()
    try:
        with connect_camera(args.host, args.port) as ws:
            print(f"Connected. Open http://{args.host}:7000 in a browser. Ctrl+C to stop.")
            while True:
                ok, frame = camera.read()  # Read every frame, so the one we send is recent
                if not ok:
                    raise SystemExit("The camera stopped sending images")
                now = time.monotonic()
                if now < next_frame - 0.001:
                    if args.source.isdigit():
                        continue
                    time.sleep(next_frame - now)
                next_frame = max(next_frame + interval, time.monotonic())
                frame = cv2.flip(cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA), 1)
                ws.send(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
    finally:
        camera.release()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")
    except ConnectionClosed as e:
        raise SystemExit(f"Board closed the connection: {e}")
    except OSError as e:
        raise SystemExit(f"Cannot reach the board: {e}\nIs the app running, and are both on the same Wi-Fi?")
