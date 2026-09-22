"""Track AprilTags with a smartphone camera, from Python.

Run this, then open the printed https:// URL on a phone on the same Wi-Fi.
Two modes, chosen with --detect:

  python (default)  The phone POSTs JPEG frames to /frame. Python detects tags
                    with OpenCV, draws the overlay, and shows the video in a
                    window. Full frames cross the network, so it is slower, but
                    you get the pixels in Python and can calibrate properly.

  phone             The phone detects tags itself with OpenCV.js -- the same
                    aruco detector and IPPE_SQUARE solver as the python mode,
                    compiled to WASM -- draws its own overlay, and POSTs only
                    poses to /tags as JSON: a couple of hundred bytes per
                    update instead of a JPEG. Much faster, but no video reaches
                    Python, so the window shows a bird's-eye map instead.

HTTPS with a self-signed cert is required: browsers only grant camera access
on secure origins, so the phone will show a certificate warning to accept once.
"""

import argparse
import socket
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, render_template, request

from apriltag_pose import FAMILIES, FOV_PRESETS, AprilTagPoseDetector

# ---------------------------------------------------------------------------
# Edit these, or override them with the matching command-line flags.

TAG_SIZE_M = 0.148       # edge of the tag's BLACK square, in metres.
                         # Excludes the white quiet zone. Measure it with a
                         # ruler: every reported distance scales with this.
                         # 0.148 = length of an iPhone 15 (147.6 mm).

TAG_FAMILY = "36h11"     # 36h11, 36h10, 25h9 or 16h5
CAMERA = "iphone15"      # FOV preset; see FOV_PRESETS in apriltag_pose.py

# Set by --detect at startup; see the two modes in the module docstring.
DETECT_ON_PHONE = False
FOV_DEG = FOV_PRESETS[CAMERA]
DETECT_LONG = 640       # phone-mode detection resolution on the long image axis
# ---------------------------------------------------------------------------

app = Flask(__name__)

_lock = threading.Lock()
_latest = {"jpeg": None, "frame": None, "t": 0.0, "count": 0, "tags": []}

detector = None          # set in __main__; None disables detection


def process_frame(frame):
    """Called for every frame received from the phone (BGR numpy array).

    Detects AprilTags, draws their 3D pose onto the frame in place, and
    returns the detection list. Put robot logic here.
    """
    if detector is None:
        return []
    detections = detector.detect(frame)
    detector.draw(frame, detections)
    return detections


@app.route("/")
def index():
    if DETECT_ON_PHONE:
        return render_template("phone_ondevice.html", tag_size=TAG_SIZE_M,
                               fov_deg=FOV_DEG, family=TAG_FAMILY,
                               detect_long=DETECT_LONG)
    return render_template("phone.html")


@app.route("/tags", methods=["POST"])
def tags():
    """On-phone mode: the phone sends poses only, no pixels."""
    payload = request.get_json(force=True, silent=True) or {}
    detections = []
    for t in payload.get("tags", []):
        xyz = np.array(t["xyz"], dtype=np.float64)
        detections.append({"id": int(t["id"]), "xyz": xyz,
                           "distance": float(t.get("distance", np.linalg.norm(xyz))),
                           "rvec": t.get("rvec"), "corners": t.get("corners")})
    on_tags(detections)
    with _lock:
        _latest["tags"] = detections
        _latest["t"] = time.time()
        _latest["count"] += 1
    return ("", 204)


def on_tags(detections):
    """Called for every pose update from the phone. Put robot logic here."""
    return detections


@app.route("/frame", methods=["POST"])
def frame():
    data = request.get_data()
    if not data:
        return ("empty", 400)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return ("bad jpeg", 400)
    detections = process_frame(img)
    if detections:
        # Re-encode so /view shows the overlay too, not the raw phone frame.
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            data = buf.tobytes()
    with _lock:
        _latest["jpeg"] = data
        _latest["frame"] = img
        _latest["tags"] = detections
        _latest["t"] = time.time()
        _latest["count"] += 1
    return ("", 204)


def get_latest_frame():
    """Most recent frame as a BGR numpy array, or None."""
    with _lock:
        return _latest["frame"]


def get_latest_tags():
    """Detections from the most recent frame (see AprilTagPoseDetector.detect)."""
    with _lock:
        return _latest["tags"]


@app.route("/view")
def view():
    """MJPEG stream of whatever the phone is sending — open on the laptop."""

    def gen():
        last = -1
        while True:
            with _lock:
                jpeg, count = _latest["jpeg"], _latest["count"]
            if jpeg is not None and count != last:
                last = count
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            else:
                time.sleep(0.01)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")


@app.route("/status")
def status():
    with _lock:
        tags = _latest["tags"]
        return {"frames": _latest["count"],
                "age": round(time.time() - _latest["t"], 2) if _latest["t"] else None,
                "tags": [{"id": t["id"],
                          "xyz": [round(float(v), 4) for v in t["xyz"]],
                          "distance": round(t["distance"], 4)} for t in tags]}


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def render_map(tags, size=(640, 640), range_m=3.0):
    """Bird's-eye plot of tag positions, for on-phone mode where no video arrives.

    Camera sits at the bottom centre looking up the image; X is right, Z is
    depth away from the camera.
    """
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    px_per_m = min(w / (2 * range_m), (h - 40) / range_m)
    cam = (w // 2, h - 30)

    for r in range(1, int(range_m) + 1):          # range rings, 1 m apart
        cv2.circle(img, cam, int(r * px_per_m), (45, 45, 45), 1)
        cv2.putText(img, f"{r}m", (cam[0] + int(r * px_per_m) - 24, cam[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.drawMarker(img, cam, (200, 200, 200), cv2.MARKER_TRIANGLE_UP, 14, 2)

    for t in tags:
        x, _, z = [float(v) for v in t["xyz"]]
        px = int(cam[0] + x * px_per_m)
        py = int(cam[1] - z * px_per_m)
        if not (0 <= px < w and 0 <= py < h):
            continue
        cv2.circle(img, (px, py), 7, (255, 255, 0), -1)
        label = f"id {t['id']}  {t['distance']:.2f}m"
        cv2.putText(img, label, (px + 12, py + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (px + 12, py + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 0), 1, cv2.LINE_AA)

    cv2.putText(img, "detection on phone - poses only", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
    return img


def show_map_window(title="AprilTag map"):
    """Bird's-eye view window for on-phone detection mode."""
    last = -1
    while True:
        with _lock:
            tags, count, t0 = _latest["tags"], _latest["count"], _latest["t"]
        stale = t0 and (time.time() - t0) > 1.0
        if count != last or stale:
            last = count
            cv2.imshow(title, render_map([] if stale else tags))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def show_window(title="Phone camera"):
    """Display incoming frames in an OpenCV window. Must run on the main thread."""
    waiting = np.zeros((240, 640, 3), np.uint8)
    cv2.putText(waiting, "waiting for phone...", (80, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    last = -1
    while True:
        with _lock:
            frame, count = _latest["frame"], _latest["count"]
        if frame is not None and count != last:
            last = count
            cv2.imshow(title, frame)
        elif last < 0:
            cv2.imshow(title, waiting)
        key = cv2.waitKey(10) & 0xFF
        if key in (ord("q"), 27):
            break
        # Window closed with the X button.
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--no-window", action="store_true",
                   help="run headless (use /view in a browser instead)")
    p.add_argument("--tag-size", type=float, default=TAG_SIZE_M,
                   help=f"black square edge length in metres (default {TAG_SIZE_M})")
    p.add_argument("--family", default=TAG_FAMILY, choices=sorted(FAMILIES),
                   help=f"AprilTag family (default {TAG_FAMILY})")
    p.add_argument("--camera", default=CAMERA, choices=sorted(FOV_PRESETS),
                   help=f"FOV preset (default {CAMERA})")
    p.add_argument("--fov", type=float,
                   help="override the preset: FOV in degrees across the long image axis")
    p.add_argument("--calib", help="path to .npz with camera_matrix and dist_coeffs")
    p.add_argument("--detect-long", type=int, default=DETECT_LONG,
                   help="phone-mode detection resolution on the long image axis "
                        f"(default {DETECT_LONG}; raise for range, lower for speed)")
    p.add_argument("--detect", default="python", choices=("python", "phone"),
                   help="where tags are detected: 'python' streams video, "
                        "'phone' detects on-device and sends poses only")
    args = p.parse_args()

    fov = args.fov if args.fov is not None else FOV_PRESETS[args.camera]
    DETECT_ON_PHONE = args.detect == "phone"
    FOV_DEG = fov
    DETECT_LONG = args.detect_long
    TAG_SIZE_M = args.tag_size
    TAG_FAMILY = args.family

    ip = lan_ip()
    print(f"\n  Mode: detect on {args.detect}")
    print(f"  Detecting tag{args.family}, tag size {args.tag_size} m")

    if DETECT_ON_PHONE:
        if args.calib:
            print("  NOTE: --calib is ignored in phone mode; the phone uses --fov/--camera.")
        print(f"  Intrinsics on phone from {args.camera} ({fov} deg) "
              "— distances are approximate.")
        print(f"\n  Phone  -> https://{ip}:{args.port}/   (accept the certificate warning)")
        print(f"  Laptop -> https://{ip}:{args.port}/status\n")
    else:
        K = dist = None
        if args.calib:
            c = np.load(args.calib)
            K, dist = c["camera_matrix"], c["dist_coeffs"]
            print(f"  Using intrinsics from {args.calib}")
        else:
            print(f"  Intrinsics guessed from {args.camera} ({fov} deg) "
                  "— distances are approximate.")
        detector = AprilTagPoseDetector(tag_size=args.tag_size, family=args.family,
                                        fov_deg=fov, camera_matrix=K,
                                        dist_coeffs=dist)
        print(f"\n  Phone  -> https://{ip}:{args.port}/   (accept the certificate warning)")
        print(f"  Laptop -> https://{ip}:{args.port}/view\n")

    def serve():
        app.run(host="0.0.0.0", port=args.port, ssl_context="adhoc",
                threaded=True, debug=False)

    if args.no_window:
        serve()
    else:
        threading.Thread(target=serve, daemon=True).start()
        print("  Press q or Esc in the window to quit.\n")
        show_map_window() if DETECT_ON_PHONE else show_window()
