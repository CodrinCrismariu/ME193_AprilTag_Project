"""AprilTag detection and 3D pose estimation, drawn onto the frame.

Uses OpenCV's built-in AprilTag dictionaries (cv2.aruco) plus solvePnP with
IPPE_SQUARE, which is the planar-square solver AprilTag pose needs.

Pose is only as good as the intrinsics. With no calibration file, intrinsics
are guessed from the frame size and an assumed field of view, so distances
will be off by roughly the same percentage the FOV guess is off. Calibrate the
phone camera and pass the result for numbers you can trust.
"""

import numpy as np
import cv2

FAMILIES = {
    "36h11": cv2.aruco.DICT_APRILTAG_36h11,
    "36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "16h5": cv2.aruco.DICT_APRILTAG_16h5,
}

# FOV across the LONG image axis, per camera. The iPhone 15 main ("1x") camera
# is a 26mm-equivalent lens: 79.5 deg diagonal on a 3:2 frame, which works out
# to 67.3 deg across the width of its native 4:3 frame. Video modes crop the
# 4:3 sensor vertically, so the long-axis figure holds for 16:9 capture too.
FOV_PRESETS = {
    "iphone15": 67.3,       # also iPhone 14/15/16 main camera, 1x
    "iphone-ultrawide": 120.0,
    "generic": 65.0,
}


def guess_intrinsics(width, height, fov_deg=67.3):
    """Pinhole intrinsics from frame size and FOV across the LONG image axis.

    Keying off the long axis keeps the estimate correct whether the phone
    hands us a landscape or a portrait frame.
    """
    long_px = max(width, height)
    f = (long_px / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    K = np.array([[f, 0, width / 2.0],
                  [0, f, height / 2.0],
                  [0, 0, 1.0]], dtype=np.float64)
    return K, np.zeros((5, 1))


class AprilTagPoseDetector:
    def __init__(self, tag_size=0.10, family="36h11", fov_deg=67.3,
                 camera_matrix=None, dist_coeffs=None):
        self.tag_size = tag_size      # metres; assign any time to change it
        self.fov_deg = fov_deg
        self.K = camera_matrix
        self.dist = dist_coeffs if dist_coeffs is not None else np.zeros((5, 1))
        self._K_shape = None          # frame size the guessed K was built for

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(FAMILIES[family]), params)

    @property
    def obj_pts(self):
        """Tag corners in the tag frame, in aruco's corner order
        (top-left, top-right, bottom-right, bottom-left). Z points out of the
        tag. Derived from tag_size on each call, so tag_size can change live."""
        s = self.tag_size / 2.0
        return np.array([[-s,  s, 0], [s,  s, 0],
                         [s, -s, 0], [-s, -s, 0]], dtype=np.float64)

    def _intrinsics(self, frame):
        h, w = frame.shape[:2]
        if self.K is not None and self._K_shape is None:
            return self.K, self.dist                      # user-supplied
        if self._K_shape != (w, h):
            self.K, self.dist = guess_intrinsics(w, h, self.fov_deg)
            self._K_shape = (w, h)
        return self.K, self.dist

    def detect(self, frame):
        """Return [{id, corners, rvec, tvec, xyz, distance}, ...]."""
        K, dist = self._intrinsics(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for quad, tag_id in zip(corners, ids.flatten()):
            img_pts = quad.reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(self.obj_pts, img_pts, K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            xyz = tvec.flatten()
            out.append({"id": int(tag_id), "corners": img_pts,
                        "rvec": rvec, "tvec": tvec, "xyz": xyz,
                        "distance": float(np.linalg.norm(xyz))})
        return out

    def draw(self, frame, detections):
        """Draw tag outline, axes and 3D position onto frame (in place)."""
        K, dist = self._intrinsics(frame)
        for det in detections:
            pts = det["corners"].astype(np.int32)
            # Cyan, not green: drawFrameAxes uses green for the Y axis.
            cv2.polylines(frame, [pts], True, (255, 255, 0), 2)
            cv2.drawFrameAxes(frame, K, dist, det["rvec"], det["tvec"],
                              self.tag_size * 0.5, 2)

            x, y, z = det["xyz"]
            lines = [f"id {det['id']}",
                     f"x{x:+.2f} y{y:+.2f} z{z:+.2f} m",
                     f"dist {det['distance']:.2f} m"]
            ox, oy = pts[:, 0].min(), pts[:, 1].min() - 8
            for i, text in enumerate(reversed(lines)):
                ty = int(oy - i * 18)
                cv2.putText(frame, text, (int(ox), ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3,
                            cv2.LINE_AA)
                cv2.putText(frame, text, (int(ox), ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1,
                            cv2.LINE_AA)
        return frame
