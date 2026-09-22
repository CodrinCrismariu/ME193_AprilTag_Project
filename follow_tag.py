"""Drive the trike toward an AprilTag seen by the phone mounted on it.

The phone is on the robot looking forward, so a tag pose in the CAMERA frame is
already what the controller needs:

    x  right of the camera (metres)
    y  down
    z  forward, away from the camera

Two independent proportional loops:

  STEERING from the bearing to the tag, atan2(x, z). Bearing, not raw x: a tag
  0.3 m to the side matters far more at 0.5 m range than at 3 m, and the angle
  captures that for free.

  SPEED from the range error, z - standoff. Using z rather than the full 3D
  distance means "half a metre in front of me", which is what the standoff is
  about; at large bearings they differ a lot.

Both are clamped and slew-limited, and a watchdog stops the robot when tag
updates stop arriving -- a follower that keeps driving on a stale pose is the
one failure mode that ends with the robot in a wall.

The kinematics live in trike.py: given a speed and a steering angle it works
out slip-free wheel speeds. This module only decides the speed and the angle.
"""

import argparse
import math
import threading
import time

import numpy as np

import phone_stream as ps

# --- Control gains -------------------------------------------------------
STANDOFF_M = 0.50        # where to stop in front of the tag
STANDOFF_TOL_M = 0.06    # deadband, so it settles instead of hunting

KP_STEER = 1.5           # steering degrees per degree of bearing error
KP_SPEED = 130.0         # speed units per metre of range error

# Damping on the CLOSING RATE. Without it, going faster just means overshooting
# the standoff and reversing back -- the proportional term cannot see how fast
# the gap is shutting, only how big it is. This is what buys the speed.
KD_SPEED = 55.0          # speed units per (metre/second) of closing rate
KD_FILTER = 0.6          # EMA on the rate estimate; pose noise differentiates badly

MAX_SPEED = 100.0        # -100..100; 100 is the trike's own limit
MIN_SPEED = 18.0         # below this the drive motor stalls rather than creeps
MAX_STEER_DEG = 55.0     # trike.MAX_STEER_DEG is 60; stay inside it

SPEED_SLEW = 300.0       # max change in speed units per second
BEARING_EASE_DEG = 40.0  # bearing at which forward speed is eased off the most
EASE_FLOOR = 0.35        # never ease below this: the trike steers only while
                         # moving, so a full stop at a large bearing is a trap
TURN_SPEED = 55.0        # speed cap while the tag is well off to one side

LOST_TIMEOUT_S = 0.4     # no pose for this long -> stop
CONTROL_HZ = 15.0        # Bluetooth latency is ~175 ms; much faster just floods it

# Mount correction: degrees the camera looks LEFT of straight ahead. Nonzero
# if the phone sits at an angle on the robot.
CAMERA_YAW_DEG = 0.0


class FollowController:
    """Turns a tag pose into (speed, steer_deg). No hardware, no I/O."""

    def __init__(self, standoff=STANDOFF_M, kp_steer=KP_STEER, kp_speed=KP_SPEED,
                 max_speed=MAX_SPEED, min_speed=MIN_SPEED,
                 max_steer=MAX_STEER_DEG, tol=STANDOFF_TOL_M,
                 camera_yaw=CAMERA_YAW_DEG, lost_timeout=LOST_TIMEOUT_S,
                 kd_speed=KD_SPEED):
        self.standoff = standoff
        self.kp_steer = kp_steer
        self.kp_speed = kp_speed
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_steer = max_steer
        self.tol = tol
        self.camera_yaw = camera_yaw
        self.lost_timeout = lost_timeout
        self.kd_speed = kd_speed
        self.speed = 0.0
        self._last_t = None
        self._last_z = None
        self._rate = 0.0        # filtered dz/dt, negative while closing

    def bearing_deg(self, xyz):
        """Angle to the tag: POSITIVE when the tag is to the RIGHT."""
        x, _, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        return math.degrees(math.atan2(x, max(z, 1e-6))) - self.camera_yaw

    def update(self, xyz, now, age=0.0):
        """(speed, steer_deg, note) for the current pose.

        xyz: tag position in the camera frame, or None when no tag is seen.
        age: seconds since that pose was measured.
        """
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now

        if xyz is None or age > self.lost_timeout:
            self.speed = self._slew(0.0, dt)
            return 0.0, 0.0, "no tag" if xyz is None else "pose stale"

        z = float(xyz[2])
        if z <= 0.0:
            # Tag behind the camera: a trike cannot spin in place, so stop.
            self.speed = self._slew(0.0, dt)
            return 0.0, 0.0, "tag behind camera"

        # Closing rate, filtered: pose noise differentiates into garbage, and an
        # unfiltered D term would fight the noise instead of the approach.
        if self._last_z is not None and dt > 0.0:
            raw = (z - self._last_z) / dt
            self._rate += (1.0 - KD_FILTER) * (raw - self._rate)
        self._last_z = z

        bearing = self.bearing_deg(xyz)

        # Steering: +steer is LEFT on the trike, +bearing is to the RIGHT.
        steer = -self.kp_steer * bearing
        steer = max(-self.max_steer, min(self.max_steer, steer))

        # Speed from range error along the camera axis.
        err = z - self.standoff
        if abs(err) <= self.tol:
            target = 0.0
            note = "at standoff"
        else:
            # P on the gap, D on how fast it is shutting. Closing fast means
            # _rate is negative, which brakes early instead of at the deadband.
            target = self.kp_speed * err + self.kd_speed * self._rate
            # Ease off when pointing well away from the tag, so it turns toward
            # the tag rather than lunging sideways past it. Never eases to
            # zero: this trike steers only while driving, so a robot stopped at
            # a large bearing can never turn to recover. EASE_FLOOR is the
            # crawl that keeps steering authority alive.
            ease = math.cos(math.radians(
                min(abs(bearing), BEARING_EASE_DEG) * 90.0 / BEARING_EASE_DEG))
            target *= max(EASE_FLOOR, ease)
            cap = self.max_speed
            if abs(bearing) > BEARING_EASE_DEG:
                # Well off-axis: hold it to a turning crawl. Any faster and the
                # robot arcs wide past the tag instead of coming round to it,
                # because a trike's turn radius grows with speed it cannot undo.
                cap = min(cap, TURN_SPEED)
            target = max(-cap, min(cap, target))
            # Outside the deadband, command at least enough to actually move:
            # below the stall floor the motor buzzes without turning. But only
            # while still pushing TOWARD the target -- when the D term has
            # turned the command around to brake, forcing the floor back up
            # would cancel exactly the braking that lets the rest run fast.
            if abs(target) < self.min_speed:
                target = (math.copysign(self.min_speed, target)
                          if target * err > 0 else 0.0)
            note = "closing" if err > 0 else "backing off"

        self.speed = self._slew(target, dt)

        # Reversing flips which way a steering angle swings the nose, so the
        # correction has to flip with it or the robot runs away from the tag.
        if self.speed < 0:
            steer = -steer

        return self.speed, steer, note

    def _slew(self, target, dt):
        # No elapsed time means no allowance to change: holding the current
        # speed is right, and returning `target` here would let the very first
        # update jump straight to full speed, defeating the limiter.
        if dt <= 0.0:
            return self.speed
        step = SPEED_SLEW * dt
        if target > self.speed:
            return min(target, self.speed + step)
        return max(target, self.speed - step)


def pick_tag(tags, tag_id=None):
    """The tag to follow: the requested id, else the nearest one."""
    if not tags:
        return None
    if tag_id is not None:
        matches = [t for t in tags if t["id"] == tag_id]
        return min(matches, key=lambda t: t["distance"]) if matches else None
    return min(tags, key=lambda t: t["distance"])


def control_loop(trike, tag_id=None, controller=None, hz=CONTROL_HZ, stop_event=None):
    """Read the latest pose, command the trike, repeat. Runs until stopped."""
    ctrl = controller or FollowController()
    period = 1.0 / hz
    while stop_event is None or not stop_event.is_set():
        with ps._lock:
            tags, t0 = ps._latest["tags"], ps._latest["t"]
        now = time.time()
        age = (now - t0) if t0 else 1e9
        tag = pick_tag(tags, tag_id)
        xyz = tag["xyz"] if tag is not None else None

        speed, steer, note = ctrl.update(xyz, now, age)
        try:
            if speed == 0.0 and steer == 0.0:
                trike.drive_at(0, 0.0, settle=False)
            else:
                # settle=False: a blocking steering move would stall the loop
                # for longer than a control period.
                trike.drive_at(int(round(speed)), steer, settle=False)
        except Exception as exc:
            print(f"  drive error: {exc}")

        if tag is not None:
            x, _, z = [float(v) for v in xyz]
            print(f"\r  id {tag['id']}  x{x:+.2f} z{z:.2f}  "
                  f"bearing {ctrl.bearing_deg(xyz):+5.1f}  "
                  f"speed {speed:+5.1f}  steer {steer:+5.1f}  {note}   ",
                  end="", flush=True)
        else:
            print(f"\r  {note}{' ' * 50}", end="", flush=True)
        time.sleep(period)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--tag-id", type=int, help="follow only this tag id")
    p.add_argument("--tag-size", type=float, default=ps.TAG_SIZE_M)
    p.add_argument("--standoff", type=float, default=STANDOFF_M,
                   help="metres to stop in front of the tag")
    p.add_argument("--max-speed", type=float, default=MAX_SPEED)
    p.add_argument("--camera-yaw", type=float, default=CAMERA_YAW_DEG,
                   help="degrees the phone looks LEFT of straight ahead")
    p.add_argument("--dry-run", action="store_true",
                   help="print commands without connecting to the robot")
    args = p.parse_args()

    ps.DETECT_ON_PHONE = True
    ps.TAG_SIZE_M = args.tag_size

    ctrl = FollowController(standoff=args.standoff, max_speed=args.max_speed,
                            camera_yaw=args.camera_yaw)

    if args.dry_run:
        class FakeTrike:
            def drive_at(self, speed, steer, settle=True):
                return speed, steer
            def stop(self, straighten=True):
                pass
            def disconnect(self):
                pass
        trike = FakeTrike()
        print("  DRY RUN: not connecting to the robot")
    else:
        import trike as trike_mod
        print("  connecting to robot ...")
        trike = trike_mod.Trike().connect(progress=lambda m: print("   ", m))

    ip = ps.lan_ip()
    print(f"\n  Phone -> https://{ip}:{args.port}/   (accept the certificate warning)")
    print(f"  Following {'tag ' + str(args.tag_id) if args.tag_id is not None else 'the nearest tag'}"
          f", standoff {args.standoff} m, tag size {args.tag_size} m")
    print("  Press q or Esc in the map window to stop.\n")

    threading.Thread(target=lambda: ps.app.run(host="0.0.0.0", port=args.port,
                                               ssl_context="adhoc", threaded=True),
                     daemon=True).start()
    stop_event = threading.Event()
    threading.Thread(target=control_loop, daemon=True,
                     kwargs=dict(trike=trike, tag_id=args.tag_id,
                                 controller=ctrl, stop_event=stop_event)).start()
    try:
        ps.show_map_window()
    finally:
        stop_event.set()
        time.sleep(0.2)
        print("\n  stopping")
        trike.stop()
        trike.disconnect()


if __name__ == "__main__":
    main()
