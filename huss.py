"""
Flat-hand "chop" detector v3 (rapid-fire) -> plays huss.wav

    pip install mediapipe==0.10.21 opencv-python pygame numpy

Layout:
    huss_gesture_v3.py
    sounds/huss.wav

Keys: q quit | d toggle overlay
"""
import time
from collections import deque

import numpy as np

SOUND_PATH = "sounds/huss.wav"

# ---------------- tunables ----------------
EXT_MIN = 2.0           # finger straightness
SPREAD_MAX = 3.0        # fingers together
ANGLE_RANGES = [(-80, -10), (-170, -100)]   # both diagonals => mirror-safe
MIN_ON_FRAMES = 2       # 2 = safe default. 1 = faster but false-triggers on non-chop hand movement.
COOLDOWN = 0.35         # min gap between plays (s). THE SPEED KNOB: 0.25 = faster (may double-fire), 0.45 = calmer.
REARM_TRAVEL = 1.0      # a hand also re-arms after moving this many palm-widths since its last play
TRACK_MAX_DIST = 2.5    # palm-widths: max jump to still count as the same hand between frames
TRACK_TTL = 0.35        # seconds a lost hand track is kept alive
# ------------------------------------------


def features(p):
    """p: (21,2) landmarks in PIXELS."""
    ext = np.mean([
        np.linalg.norm(p[t] - p[0]) / np.linalg.norm(p[m] - p[0])
        for t, m in [(8, 5), (12, 9), (16, 13), (20, 17)]
    ])
    tips = p[[8, 12, 16, 20]]
    palm_w = np.linalg.norm(p[5] - p[17]) + 1e-6
    spread = (np.ptp(tips[:, 0]) + np.ptp(tips[:, 1])) / palm_w
    v = p[9] - p[0]
    ang = float(np.degrees(np.arctan2(v[1], v[0])))
    center = p[[0, 5, 9, 13, 17]].mean(0)
    return float(ext), float(spread), ang, center, float(palm_w)


def is_blade(ext, spread, ang):
    diag = any(lo < ang < hi for lo, hi in ANGLE_RANGES)
    return ext > EXT_MIN and spread < SPREAD_MAX and diag


class Track:
    def __init__(self, center, t):
        self.center, self.t_seen = center, t
        self.on_frames = 0
        self.armed = True
        self.play_center = None


class GestureEngine:
    """Feed it the hands of each frame; it returns True when huss should play."""

    def __init__(self):
        self.tracks = []
        self.last_play = -9.0
        self.last_blade = False

    def _match(self, center, palm_w, used, t):
        best, bd = None, TRACK_MAX_DIST * palm_w
        for tr in self.tracks:
            if id(tr) in used or t - tr.t_seen > TRACK_TTL:
                continue
            d = np.linalg.norm(tr.center - center)
            if d < bd:
                best, bd = tr, d
        return best

    def update(self, hands_px, t):
        """hands_px: list of (21,2) pixel arrays. Returns True if a huss should play now."""
        self.tracks = [tr for tr in self.tracks if t - tr.t_seen <= TRACK_TTL]
        used, play, any_blade = set(), False, False

        for p in hands_px:
            ext, spread, ang, center, palm_w = features(p)
            tr = self._match(center, palm_w, used, t)
            if tr is None:
                tr = Track(center, t)
                self.tracks.append(tr)
            used.add(id(tr))
            tr.center, tr.t_seen = center, t

            blade = is_blade(ext, spread, ang)
            any_blade |= blade
            if not blade:
                tr.on_frames, tr.armed = 0, True
                continue

            tr.on_frames += 1
            # re-arm if this hand has travelled far since it last triggered (continuous chopping)
            if (not tr.armed and tr.play_center is not None
                    and np.linalg.norm(center - tr.play_center) > REARM_TRAVEL * palm_w):
                tr.armed = True

            if tr.on_frames >= MIN_ON_FRAMES and tr.armed and t - self.last_play > COOLDOWN:
                play = True
                self.last_play = t
                tr.armed, tr.play_center = False, center

        # a track not seen this frame (blur dropout) counts as "released" so it re-arms
        for tr in self.tracks:
            if id(tr) not in used:
                tr.on_frames, tr.armed = 0, True

        self.last_blade = any_blade
        return play


def main():
    import cv2
    import pygame
    import mediapipe as mp

    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=256)
    pygame.mixer.set_num_channels(16)          # let plays overlap on rapid chops
    huss = pygame.mixer.Sound(SOUND_PATH)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.4, min_tracking_confidence=0.4,
    )
    draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    engine = GestureEngine()
    debug, plays, last_play_ui = True, 0, 0.0
    seen = deque(maxlen=60)
    tprev, fps = time.time(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        hands_px = []
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                hands_px.append(np.array([[l.x * w, l.y * h] for l in lm.landmark]))
                if debug:
                    draw.draw_landmarks(frame, lm, mp.solutions.hands.HAND_CONNECTIONS)
        seen.append(bool(hands_px))

        now = time.time()
        if engine.update(hands_px, now):
            huss.play()
            plays += 1
            last_play_ui = now

        fps = 0.9 * fps + 0.1 / max(now - tprev, 1e-6)
        tprev = now

        if debug:
            flash = now - last_play_ui < 0.2
            cv2.putText(frame, "HUSS!" if flash else ("BLADE" if engine.last_blade else "-"), (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0) if engine.last_blade else (0, 0, 255), 3)
            cv2.putText(frame, f"fps {fps:4.1f} | hand seen {100*sum(seen)//len(seen)}% | plays {plays}",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("huss", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("d"):
            debug = not debug

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
