# Following an AprilTag with a LEGO Trike

**ME193 · Robotics** — a LEGO tricycle that chases a printed marker, using a phone as its only sensor.

<img src="assets/robot-hero.jpg" width="560" alt="The trike with an iPhone 15 mounted upright on it">

An iPhone rides on the robot, watches for an AprilTag, and works out where that tag is in 3D. It sends
three numbers to a laptop, which decides how fast to drive and how hard to steer and talks to the LEGO
motors over Bluetooth.

---

## 1 · What it does

The robot holds a fixed standoff behind a hand-held tag. Move the tag, and it follows — turning to keep
the tag centred, slowing as it closes, stopping half a metre short.

![Four stills from the 52-second run: tag acquired, closing, tag swings right, holding standoff](assets/follow-sequence.jpg)

![The trike driving across the lab floor, tracking a hand-held AprilTag for twenty seconds](assets/clip-follow.gif)

*Twenty seconds, uncut: the tag leads, the robot re-acquires it and drives the length of the room,
steering to keep it centred the whole way.*

![The robot tracking the tag along a taped path](assets/clip-path.gif)

*Following the tag along the taped line — still driving when the clip cuts.*

Full-quality video: [`clip-follow.mp4`](assets/clip-follow.mp4) ·
[`clip-path.mp4`](assets/clip-path.mp4) · [`clip-onscreen.mp4`](assets/clip-onscreen.mp4)

---

## 2 · The robot

A tricycle: two independently driven rear wheels that do not steer, and one steered wheel at the front.
The phone is clamped upright in LEGO beams, looking forward over the nose.

![The trike with parts labelled: phone, steering motor, steered wheel, drive wheels](assets/robot-annotated.jpg)

| | |
|---|---|
| Wheelbase `L` | 85 mm |
| Track `W` | 70 mm |
| Drive wheels | 62 mm dia., driven independently by one **DoubleMotor** in tank mode |
| Steering | one **SingleMotor**, direct 1:1, absolute encoder (centre = 98) |
| Control | **No hub** — the two motors are the only electronics. Each connects over BLE by card colour and serial (**yellow 0994**) via `legoeducation` |
| Camera | iPhone 15 main (1×) lens, 67.3° across the long image axis |

The steering is driven to **absolute** encoder positions rather than relative offsets, so error cannot
accumulate across commands and the zero survives a power cycle.

---

## 3 · Architecture

![System architecture: phone detects and posts JSON, laptop runs the controller, trike drives; the loop closes through the world](assets/architecture.svg)

The feedback loop is physical. Nothing tells the controller what the robot did — the robot moves, the
camera bolted to it sees a different view, and the next pose reflects the change.

---

## 4 · The main design decision: where does the detector run?

The obvious build streams video to Python. That works, but every frame is a JPEG on a Wi-Fi link, and
the control loop waits on it.

Instead the phone runs the detector itself — the *same* OpenCV `aruco` detector and the same
`SOLVEPNP_IPPE_SQUARE` planar solver, compiled to WebAssembly — and posts only the pose.

![Comparison of the two modes: streaming JPEGs versus detecting on the phone and sending ~150 bytes](assets/modes.svg)

Both modes still ship (`--detect python` / `--detect phone`), because the streaming mode is what lets
you get real pixels into Python for calibration work.

**Evidence it actually runs at speed** — the phone's own screen, mid-run. Note the stats readout:
**27 fps**, 1 tag, detecting at 640×360.

<img src="assets/phone-ui.jpg" width="680" alt="The phone screen during a run, showing the cyan tag outline, a distance label, and a 27 fps readout">

![The phone's display while the robot drives, overlay tracking the tag live](assets/clip-onscreen.gif)

---

## 5 · What the camera reports

`solvePnP` returns the tag centre in the camera frame. The controller uses two numbers from it.

![Top-down view of the camera frame showing x right, z forward, the bearing angle, and the standoff ring](assets/camera-frame.svg)

Steering is driven by the **bearing**, `atan2(x, z)`, not by raw sideways offset. A tag 0.3 m off-axis
is a serious error at 0.5 m range and a trivial one at 3 m; the angle captures that for free.

Two things this depends on, both worth stating plainly:

- **Tag size is a hand-measured constant** (`TAG_SIZE_M = 0.148`, the black square only, excluding the
  white border). Every reported distance scales linearly with it. Ours is about the length of an iPhone 15.
- **Intrinsics are guessed from the lens FOV, not calibrated.** Focal length is keyed off the *long*
  image axis, so portrait and landscape both work — verified to 2.6 mm on a 1.2 m synthetic target in
  16:9, 9:16 and 4:3. But an FOV guess that is 5% off makes every distance 5% off.

---

## 6 · Kinematics: why the wheels turn at different speeds

Neither rear wheel steers, so each can only roll straight ahead. That forces the centre of rotation
onto the line through them, and every wheel must circle that one point — or it scrubs sideways.

![Diagram of the instantaneous centre of rotation with the no-slip wheel speed equations](assets/kinematics.svg)

Written as a ratio, `R` never appears, so there is no singularity when the wheel points straight ahead.
And when a commanded speed would clip, **both** wheels are rescaled together — clamping one alone would
change the ratio and put the slip straight back.

One detail that matters on real hardware: the drive speeds are computed from the angle the steering
motor **actually reached**, read back from the encoder, not the angle that was requested. The motor has
roughly 3° of deadband. Matching the wheels to the real angle trades a small heading error for no slip,
which is the right trade.

---

## 7 · Control

![Block diagram of the steering and speed loops, with the watchdog and the derivative term called out](assets/control.svg)

Steering is pure proportional on bearing. Speed is **P + D**: proportional on the range error, derivative
on the filtered closing rate. The derivative term is what makes speed possible — a proportional term
only sees how *big* the gap is, never how fast it is shutting, so at speed it brakes far too late.

Three failures found while building this, all of which look like tuning problems and are not:

- **Zero speed at large bearings.** Easing the throttle off when the tag is well off-axis is right, but
  easing it to *zero* is a trap: a trike only steers while it is moving, so a robot stopped at a 50°
  bearing can never turn to recover. Hence a floor (`EASE_FLOOR = 0.35`) that keeps steering authority alive.
- **The stall floor fought the derivative term.** Below ~18 the drive motor buzzes instead of turning, so
  commands are pushed up to that floor — which forced the robot *forward* at exactly the moment D was
  trying to brake. The floor now applies only while still pushing toward the tag.
- **The slew limiter did nothing on the first call.** With `dt = 0` it returned the target, letting the
  very first update jump straight to full speed. It now holds the current speed instead.

A watchdog stops the robot when poses stop arriving for 0.4 s. A follower that keeps driving on a stale
pose is the one failure mode that ends with the robot in a wall.

---

## 8 · Results, and what is actually verified

Measured on the real robot:

- **27 fps** on-device detection at 640×360 (visible on the phone in §4).
- The robot acquires, closes, turns to track a moving tag, and holds standoff — the runs in §1.
- Pose payload ~150 bytes at 20 Hz, against 15–30 kB per JPEG frame.

Verified in simulation or synthetic tests only — **not** on hardware:

- The current speed settings (`MAX_SPEED = 100`, `TURN_SPEED = 55`). The videos above were recorded at
  the earlier, slower gains.
- The bicycle-model sim assumes **0.6 m/s at full throttle**, which is a guess, not a measurement, and
  it does **not** model the ~175 ms Bluetooth latency. Latency is precisely what destabilises high gains,
  so real overshoot will be worse than the sim suggests.
- The sim's overshoot metric came out *negative* (settling ~55 mm **short** of the standoff), so it did
  not meaningfully test braking. That check needs redoing before trusting full speed.

So: start conservatively on hardware and work up.

```
.venv\Scripts\python.exe follow_tag.py --max-speed 50
```

---

## 9 · Running it

```bash
# 1. Follow a tag (phone-side detection, robot connected)
.venv\Scripts\python.exe follow_tag.py --max-speed 50

# 2. Tracking only, no robot
.venv\Scripts\python.exe phone_stream.py --detect phone

# 3. Stream video into Python instead (slower, but you get the pixels)
.venv\Scripts\python.exe phone_stream.py --detect python
```

Then open the printed `https://<ip>:8443/` on the phone and accept the certificate warning. HTTPS is not
optional — browsers only grant camera access on a secure origin.

Useful flags: `--tag-size` (metres, black square only), `--standoff`, `--camera-yaw` (if the phone sits
at an angle), `--detect-long` (raise for range, lower for speed), `--dry-run`.

---

## 10 · Code

| File | What it holds |
|---|---|
| `follow_tag.py` | the PD follower, watchdog, and control loop |
| `trike.py` | no-slip tricycle kinematics and the LEGO motor interface |
| `phone_stream.py` | Flask server, both detection modes, the map window |
| `apriltag_pose.py` | detection, `solvePnP`, intrinsics, overlay drawing |
| `templates/phone_ondevice.html` | the on-phone detector (OpenCV.js) |
| `templates/phone.html` | the streaming-mode page |
