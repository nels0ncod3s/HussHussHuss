"""
Flat-hand "chop" detector -> plays huss.wav

Setup:
    pip install mediapipe==0.10.21 opencv-python pygame numpy
    (pinned on purpose: newer mediapipe versions removed the mp.solutions API used here)

Folder layout:
    huss_gesture.py
    sounds/huss.wav

Keys: q = quit, d = toggle debug overlay
"""
import time
import cv2
import numpy as np
import pygame
import mediapipe as mp

SOUND_PATH = "sounds/huss.wav"
COOLDOWN = 0.45        # seconds between plays (stops one chop from firing 10x)
MIN_ON_FRAMES = 2      # pose must hold this many frames (kills 1-frame flicker)
EXT_MIN = 2.2          # finger extension: tip distance / knuckle distance from wrist
SPREAD_MAX = 2.6       # fingers must be together (blade hand), not splayed

pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=256)  # small buffer = low latency
huss = pygame.mixer.Sound(SOUND_PATH)

hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.4,   # low on purpose: fast chops are motion-blurred
    min_tracking_confidence=0.4,
)
draw = mp.solutions.drawing_utils


def blade_pose(p):
    """p: (21,2) normalized landmarks. True if the hand is flat, fingers together, on a diagonal."""
    ext = np.mean([
        np.linalg.norm(p[t] - p[0]) / np.linalg.norm(p[m] - p[0])
        for t, m in [(8, 5), (12, 9), (16, 13), (20, 17)]
    ])
    tips = p[[8, 12, 16, 20]]
    spread = (np.ptp(tips[:, 0]) + np.ptp(tips[:, 1])) / np.linalg.norm(p[5] - p[17])
    v = p[9] - p[0]
    ang = np.degrees(np.arctan2(v[1], v[0]))
    # both diagonals, so it works whether or not your camera is mirrored
    diagonal = (-70 < ang < -15) or (-165 < ang < -110)
    return ext > EXT_MIN and spread < SPREAD_MAX and diagonal, ext, spread, ang


cap = cv2.VideoCapture(0)
on_frames, armed, last_play, debug = 0, True, 0.0, True

while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    is_blade, info = False, ""
    if res.multi_hand_landmarks:
        for lm in res.multi_hand_landmarks:
            p = np.array([[l.x, l.y] for l in lm.landmark])
            ok_pose, ext, spread, ang = blade_pose(p)
            if ok_pose:
                is_blade = True
            info = f"ext={ext:.2f} spread={spread:.2f} ang={ang:.0f}"
            if debug:
                draw.draw_landmarks(frame, lm, mp.solutions.hands.HAND_CONNECTIONS)

    on_frames = on_frames + 1 if is_blade else 0
    if not is_blade:
        armed = True  # re-arm once the pose is released

    now = time.time()
    if on_frames >= MIN_ON_FRAMES and armed and now - last_play > COOLDOWN:
        huss.play()
        last_play, armed = now, False

    if debug:
        color = (0, 255, 0) if is_blade else (0, 0, 255)
        cv2.putText(frame, f"BLADE" if is_blade else "-", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, info, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("huss", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("d"):
        debug = not debug

cap.release()
cv2.destroyAllWindows()
