"""
HUSS - hand-chop detector with in-app training and a dashboard.

    pip install mediapipe==0.10.21 opencv-python pygame numpy scikit-learn pillow

Layout:
    huss_app.py
    sounds/huss.wav          (data/ is created automatically)
    assets/Inter-*.otf       (UI font; optional, falls back to system fonts)

Run:  python huss_app.py            (camera 0)
      python huss_app.py --source 1 (other camera, or a video file path)
      python huss_app.py --scale 0.85 (smaller window for small screens)

Workflow:
  1. Click [REC CHOP], do your chop for ~20 s (one hand at a time is cleanest), click again to stop.
  2. Click [REC OTHER], move your hands normally for ~20-30 s: wave, scratch, reach, rest,
     hands over face, typing, gestures that are NOT the chop. Click again to stop.
  3. Click [TRAIN]. The app switches to MODEL mode. Tune Threshold / Cooldown with the sliders.
Keys: 1 rec chop | 2 rec other | t train | m switch RULE/MODEL | q quit
"""
import argparse
import os
import pickle
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

SOUND_PATH = "sounds/huss.wav"
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "samples.npz")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")

# rule-mode thresholds (used before you train a model)
EXT_MIN, SPREAD_MAX = 2.0, 3.0
ANGLE_RANGES = [(-80, -10), (-170, -100)]

TRACK_MAX_DIST = 2.5    # palm-widths a hand may jump between frames and still be "the same hand"
TRACK_TTL = 0.35        # seconds to keep a lost hand alive
REARM_TRAVEL = 1.0      # palm-widths a hand must travel after a play to re-arm without releasing

HAND_CONN = list(mp.solutions.hands.HAND_CONNECTIONS)


# ============================== features ==============================
def normalize(p):
    """(21,2) pixel landmarks -> wrist-centred, scaled by wrist->middle-knuckle length."""
    rel = p - p[0]
    return (rel / (np.linalg.norm(p[9] - p[0]) + 1e-6)).astype(np.float32)


def rule_values(rel):
    ext = np.mean([np.linalg.norm(rel[t]) / (np.linalg.norm(rel[m]) + 1e-6)
                   for t, m in [(8, 5), (12, 9), (16, 13), (20, 17)]])
    tips = rel[[8, 12, 16, 20]]
    spread = (np.ptp(tips[:, 0]) + np.ptp(tips[:, 1])) / (np.linalg.norm(rel[5] - rel[17]) + 1e-6)
    ang = float(np.degrees(np.arctan2(rel[9][1], rel[9][0])))
    return float(ext), float(spread), ang


def rule_is_blade(rel):
    ext, spread, ang = rule_values(rel)
    diag = any(lo < ang < hi for lo, hi in ANGLE_RANGES)
    return ext > EXT_MIN and spread < SPREAD_MAX and diag


def feat_from_rel(rel):
    ext, spread, ang = rule_values(rel)
    a = np.radians(ang)
    return np.concatenate([rel[1:].ravel(), [ext, spread, np.cos(a), np.sin(a)]]).astype(np.float32)


def augment(rel, rng):
    """Mirror, small rotation, small aspect squash, jitter: makes ~40 s of data go much further."""
    out = []
    for _ in range(6):
        r = rel.copy()
        if rng.random() < 0.5:
            r[:, 0] *= -1
        th = np.radians(rng.uniform(-15, 15))
        c, s = np.cos(th), np.sin(th)
        r = r @ np.array([[c, -s], [s, c]], dtype=np.float32).T
        r *= np.array([rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)], dtype=np.float32)
        r += rng.normal(0, 0.015, r.shape).astype(np.float32)
        out.append(r)
    return out


# ============================== dataset + model ==============================
class Dataset:
    def __init__(self):
        self.rels, self.ys = [], []
        if os.path.exists(DATA_PATH):
            z = np.load(DATA_PATH)
            self.rels, self.ys = list(z["rels"]), list(z["ys"])

    def add(self, rel, y):
        if len(self.ys) < 30000:
            self.rels.append(rel)
            self.ys.append(y)

    def count(self, y):
        return int(sum(1 for v in self.ys if v == y))

    def save(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        if self.ys:
            np.savez(DATA_PATH, rels=np.array(self.rels), ys=np.array(self.ys))

    def clear(self):
        self.rels, self.ys = [], []
        if os.path.exists(DATA_PATH):
            os.remove(DATA_PATH)


class BladeModel:
    def __init__(self):
        self.clf, self.info = None, "no model yet"
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.clf, self.info = pickle.load(f)
            except Exception:
                self.clf, self.info = None, "no model yet"

    @property
    def ready(self):
        return self.clf is not None

    def proba(self, rel):
        return float(self.clf.predict_proba(feat_from_rel(rel)[None])[0, 1])

    def fit(self, ds):
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        n1, n0 = ds.count(1), ds.count(0)
        if n1 < 40 or n0 < 40:
            return False, f"need 40+ of each (chop {n1}, other {n0})"
        rng = np.random.default_rng(0)
        rels, ys = np.array(ds.rels), np.array(ds.ys)

        def build(idx):
            X, y = [], []
            for i in idx:
                for r in [rels[i]] + augment(rels[i], rng):
                    X.append(feat_from_rel(r))
                    y.append(ys[i])
            return np.array(X), np.array(y)

        def make():
            return make_pipeline(StandardScaler(), MLPClassifier((48, 24), alpha=1e-3, max_iter=400, random_state=0))

        # honest check: contiguous time blocks, so near-duplicate neighbouring frames can't leak
        n = len(ys)
        blocks = np.array_split(np.arange(n), 5)
        accs = []
        for k in range(5):
            te = blocks[k]
            tr = np.concatenate([blocks[j] for j in range(5) if j != k])
            if len(set(ys[tr])) < 2 or len(set(ys[te])) < 1:
                continue
            Xtr, ytr = build(tr)
            m = make().fit(Xtr, ytr)
            Xte = np.array([feat_from_rel(rels[i]) for i in te])
            accs.append(float((m.predict(Xte) == ys[te]).mean()))
        Xall, yall = build(np.arange(n))
        self.clf = make().fit(Xall, yall)
        cv = f"{100 * np.mean(accs):.0f}%" if accs else "n/a"
        self.info = f"trained on {n1} chop / {n0} other | held-out acc {cv}"
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump((self.clf, self.info), f)
        return True, self.info


# ============================== detection engine ==============================
class Track:
    def __init__(self, center, t):
        self.center, self.t_seen = center, t
        self.on_frames, self.armed, self.play_center = 0, True, None


class Engine:
    def __init__(self):
        self.tracks, self.last_play = [], -9.0
        self.thr, self.cooldown, self.use_model = 0.6, 0.35, False

    def update(self, hands_px, t, model):
        """Returns (play?, [dict(p, score, blade) per hand])."""
        self.tracks = [tr for tr in self.tracks if t - tr.t_seen <= TRACK_TTL]
        used, play, info = set(), False, []
        min_on = 1 if (self.use_model and model.ready) else 2

        for p in hands_px:
            rel = normalize(p)
            if self.use_model and model.ready:
                score = model.proba(rel)
                blade = score >= self.thr
            else:
                blade = rule_is_blade(rel)
                score = 1.0 if blade else 0.0
            center = p[[0, 5, 9, 13, 17]].mean(0)
            palm_w = np.linalg.norm(p[5] - p[17]) + 1e-6

            tr, best = None, TRACK_MAX_DIST * palm_w
            for c in self.tracks:
                if id(c) in used:
                    continue
                d = np.linalg.norm(c.center - center)
                if d < best:
                    tr, best = c, d
            if tr is None:
                tr = Track(center, t)
                self.tracks.append(tr)
            used.add(id(tr))
            tr.center, tr.t_seen = center, t
            info.append(dict(p=p, score=score, blade=blade))

            if not blade:
                tr.on_frames, tr.armed = 0, True
                continue
            tr.on_frames += 1
            if (not tr.armed and tr.play_center is not None
                    and np.linalg.norm(center - tr.play_center) > REARM_TRAVEL * palm_w):
                tr.armed = True
            if tr.on_frames >= min_on and tr.armed and t - self.last_play > self.cooldown:
                play, self.last_play = True, t
                tr.armed, tr.play_center = False, center

        for tr in self.tracks:           # dropout (motion blur) counts as released
            if id(tr) not in used:
                tr.on_frames, tr.armed = 0, True
        return play, info


# ============================== GUI ==============================
# Borderless "glass card" dashboard. Shapes are anti-aliased through cached rounded masks,
# text is drawn with Pillow + the bundled Inter font (falls back to OpenCV text if unavailable).
from functools import lru_cache

try:
    from PIL import Image, ImageDraw, ImageFont
    HAVE_PIL = True
except Exception:  # pragma: no cover
    HAVE_PIL = False

W, H = 1100, 720
VX, VY, VW, VH = 24, 84, 656, 492          # video card (4:3)
PX, PW = 704, 372                           # right column

# palette (RGB: the whole canvas is RGB, converted to BGR only at display time)
BG1, BG2 = (16, 18, 26), (8, 9, 14)
TXT, MUTED, DIM = (241, 245, 249), (148, 163, 184), (100, 116, 139)
GREEN, BLUE, RED, AMBER = (74, 222, 128), (96, 165, 250), (248, 113, 113), (251, 191, 36)
TRACK, INK, WHITE = (36, 41, 54), (10, 12, 18), (255, 255, 255)

HERE = os.path.dirname(os.path.abspath(__file__))


class Fonts:
    """Bundled Inter first (assets/), then common system fonts."""
    REG = [os.path.join(HERE, "assets", "Inter-Regular.otf"), "C:/Windows/Fonts/segoeui.ttf",
           "/System/Library/Fonts/SFNS.ttf", "/Library/Fonts/Arial.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    BOLD = [os.path.join(HERE, "assets", "Inter-SemiBold.otf"), "C:/Windows/Fonts/segoeuib.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]

    def __init__(self):
        self.cache, self.ok = {}, False
        if HAVE_PIL:
            for path in self.REG:
                try:
                    ImageFont.truetype(path, 12)
                    self.ok = True
                    break
                except Exception:
                    continue

    def get(self, size, bold=False):
        key = (size, bold)
        if key not in self.cache:
            for path in (self.BOLD if bold else self.REG) + self.REG:
                try:
                    self.cache[key] = ImageFont.truetype(path, size)
                    break
                except Exception:
                    continue
        return self.cache[key]


FONTS = Fonts()


@lru_cache(maxsize=1024)
def text_mask(s, size, bold, anchor):
    f = FONTS.get(size, bold)
    l, t, r, b = f.getbbox(s, anchor=anchor)
    im = Image.new("L", (r - l + 4, b - t + 4), 0)
    ImageDraw.Draw(im).text((2 - l, 2 - t), s, font=f, fill=255, anchor=anchor)
    return np.asarray(im, np.float32) / 255.0, l - 2, t - 2


def tw(s, size, bold=False):
    if FONTS.ok:
        return int(FONTS.get(size, bold).getlength(s))
    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 1)[0][0]


# ---------- anti-aliased shape helpers ----------
@lru_cache(maxsize=512)
def rr_mask(w, h, r):
    ss = 4
    R = max(0, min(r, w // 2, h // 2)) * ss
    m = np.zeros((h * ss, w * ss), np.uint8)
    cv2.rectangle(m, (R, 0), (w * ss - R - 1, h * ss - 1), 255, -1)
    cv2.rectangle(m, (0, R), (w * ss - 1, h * ss - R - 1), 255, -1)
    for cx, cy in [(R, R), (w * ss - R - 1, R), (R, h * ss - R - 1), (w * ss - R - 1, h * ss - R - 1)]:
        cv2.circle(m, (cx, cy), R, 255, -1, cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def blend(cv, x, y, m, color, alpha=1.0):
    """Blend `color` (RGB tuple or HxWx3 array) into canvas through float mask m placed at (x, y)."""
    h, w = m.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, cv.shape[1]), min(y + h, cv.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    mm = (m[y0 - y:y1 - y, x0 - x:x1 - x] * alpha)[..., None]
    col = color[y0 - y:y1 - y, x0 - x:x1 - x] if isinstance(color, np.ndarray) else np.asarray(color, np.float32)
    cv[y0:y1, x0:x1] = (cv[y0:y1, x0:x1] * (1 - mm) + col * mm).astype(np.uint8)


def paint(cv, x, y, w, h, r, color, alpha=1.0):
    if w > 0 and h > 0:
        blend(cv, int(x), int(y), rr_mask(int(w), int(h), int(r)), color, alpha)


@lru_cache(maxsize=16)
def glow_mask(w, h, r, blur):
    pad = blur * 2
    big = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    big[pad:pad + h, pad:pad + w] = rr_mask(w, h, r)
    return cv2.GaussianBlur(big, (0, 0), blur / 2), pad


def glow(cv, x, y, w, h, r, color, alpha, blur=22):
    m, pad = glow_mask(w, h, r, blur)
    blend(cv, x - pad, y - pad, m, color, alpha)


def put_rounded(cv, x, y, img, r):
    """Copy img into canvas and round only its four corners (cheap)."""
    h, w = img.shape[:2]
    m = rr_mask(w, h, r)
    corners = [(0, 0), (w - r, 0), (0, h - r), (w - r, h - r)]
    saved = [cv[y + sy:y + sy + r, x + sx:x + sx + r].astype(np.float32) for sx, sy in corners]
    cv[y:y + h, x:x + w] = img
    for (sx, sy), a in zip(corners, saved):
        mm = m[sy:sy + r, sx:sx + r][..., None]
        b = img[sy:sy + r, sx:sx + r].astype(np.float32)
        cv[y + sy:y + sy + r, x + sx:x + sx + r] = (b * mm + a * (1 - mm)).astype(np.uint8)


def hgrad(w, h, c1, c2):
    t = np.linspace(0, 1, max(w, 1), dtype=np.float32)[None, :, None]
    return np.broadcast_to(np.array(c1, np.float32) * (1 - t) + np.array(c2, np.float32) * t, (h, w, 3))


class Slider:
    def __init__(self, name, x, y, w, lo, hi, val, fmt):
        self.name, self.x, self.y, self.w, self.lo, self.hi, self.val, self.fmt = name, x, y, w, lo, hi, val, fmt

    def hit(self, mx, my):
        return self.x - 10 <= mx <= self.x + self.w + 10 and self.y - 16 <= my <= self.y + 16

    def set_x(self, mx):
        f = min(max((mx - self.x) / self.w, 0.0), 1.0)
        self.val = self.lo + f * (self.hi - self.lo)


class App:
    def __init__(self, source, play_fn=None, scale=1.0):
        self.ds, self.model, self.engine = Dataset(), BladeModel(), Engine()
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                              min_detection_confidence=0.4, min_tracking_confidence=0.4)
        self.play_fn, self.plays, self.flash_until = play_fn, 0, 0.0
        self.rec = None                       # None | 1 (chop) | 0 (other)
        self.scale, self.mouse = scale, (-1, -1)
        self.sl_thr = Slider("Threshold", PX + 22, 434, PW - 44, 0.30, 0.95, 0.60, "{:.2f}")
        self.sl_cd = Slider("Cooldown", PX + 22, 476, PW - 44, 0.15, 0.80, 0.35, "{:.2f}s")
        self.sliders, self.drag = [self.sl_thr, self.sl_cd], None
        seg_w = (PW - 40) // 2
        bw = (PW - 40 - 10) // 2
        bx = PX + 20
        self.buttons = {
            "mode_rule": (bx, 360, seg_w, 34), "mode_model": (bx + seg_w, 360, seg_w, 34),
            "rec_chop": (bx, 616, bw, 30), "rec_other": (bx + bw + 10, 616, bw, 30),
            "train": (bx, 652, bw, 30), "clear": (bx + bw + 10, 652, bw, 30),
        }
        self.labels = {"mode_rule": "Rule", "mode_model": "Model", "rec_chop": "Record chop",
                       "rec_other": "Record other", "train": "Train", "clear": "Clear data"}
        if self.model.ready:
            self.engine.use_model = True
        self.msg, self.msg_until = "", 0.0
        self.seen, self.hist = deque(maxlen=60), deque(maxlen=210)
        self.fps, self.tprev, self.last_score = 0.0, time.time(), 0.0
        self.info, self.t_now, self.frame, self.q = [], 0.0, None, []
        self.static = self.build_static()
        self.cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if str(source).isdigit():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

    # ---------- actions ----------
    def say(self, s, secs=4.0):
        self.msg, self.msg_until = s, time.time() + secs

    def click(self, name):
        if name == "mode_rule":
            self.engine.use_model = False
        elif name == "mode_model":
            if self.model.ready:
                self.engine.use_model = True
            else:
                self.say("No model yet. Record some data, then press Train.")
        elif name in ("rec_chop", "rec_other"):
            want = 1 if name == "rec_chop" else 0
            self.rec = None if self.rec == want else want
            if self.rec is None:
                self.ds.save()
        elif name == "train":
            self.rec = None
            self.ds.save()
            ok, m = self.model.fit(self.ds)
            if ok:
                self.engine.use_model = True
            self.say(m, 8)
        elif name == "clear":
            self.ds.clear()
            self.say("Training data cleared")

    def on_mouse(self, ev, x, y, flags, _):
        x, y = int(x / self.scale), int(y / self.scale)
        self.mouse = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            for n, (bx, by, bw, bh) in self.buttons.items():
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    self.click(n)
                    return
            for s in self.sliders:
                if s.hit(x, y):
                    self.drag = s
                    s.set_x(x)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag.set_x(x)
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None

    # ---------- per frame ----------
    def step(self, frame, t):
        h, w = frame.shape[:2]
        res = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands_px = []
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                hands_px.append(np.array([[l.x * w, l.y * h] for l in lm.landmark]))
        self.seen.append(bool(hands_px))

        self.engine.thr, self.engine.cooldown = self.sl_thr.val, self.sl_cd.val
        play, self.info = self.engine.update(hands_px, t, self.model)

        if self.rec is not None:
            for hd in self.info:
                self.ds.add(normalize(hd["p"]), self.rec)

        if play:
            self.plays += 1
            self.flash_until = t + 0.35
            if self.play_fn:
                self.play_fn()
        self.last_score = max([hd["score"] for hd in self.info], default=0.0)
        self.hist.append((self.last_score, play))

        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.tprev, 1e-6)
        self.tprev = now
        self.t_now = t
        self.frame = frame

    # ---------- text queue (flushed once per frame) ----------
    def T(self, s, x, y, size=14, color=TXT, bold=False, anchor="la", alpha=1.0):
        self.q.append((s, int(x), int(y), size, color, bold, anchor, alpha))

    def flush(self, cv):
        q, self.q = self.q, []
        for s, x, y, size, col, bold, anchor, alpha in q:
            if FONTS.ok:
                m, dx, dy = text_mask(s, size, bold, anchor)
                blend(cv, x + dx, y + dy, m, col, alpha)
            else:   # OpenCV fallback
                sc = size / 30
                (tw_, th_), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 2 if bold else 1)
                px = x - (tw_ if anchor[0] == "r" else tw_ // 2 if anchor[0] == "m" else 0)
                py = y + (th_ if anchor[1] == "a" else th_ // 2 if anchor[1] == "m" else 0)
                cv2.putText(cv, s, (px, py), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2 if bold else 1, cv2.LINE_AA)
        return cv

    # ---------- static layer (drawn once) ----------
    def build_static(self):
        t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        bg = (np.array(BG1, np.float32) * (1 - t) + np.array(BG2, np.float32) * t)
        cv = np.ascontiguousarray(np.broadcast_to(bg, (H, W, 3)).astype(np.uint8))
        for cx, cy, rad, col, a in [(150, 40, 330, BLUE, 0.10), (W - 80, H - 40, 300, GREEN, 0.06)]:
            m = np.zeros((H, W), np.float32)
            cv2.circle(m, (cx, cy), rad, 1.0, -1, cv2.LINE_AA)
            blend(cv, 0, 0, cv2.GaussianBlur(m, (0, 0), 120), col, a)

        for x, y, w, h in [(VX, 592, VW, 104), (PX, 84, PW, 180), (PX, 348, PW, 146), (PX, 506, PW, 190)]:
            paint(cv, x, y, w, h, 20, WHITE, 0.055)
        cw = (PW - 24) // 3
        for i in range(3):
            paint(cv, PX + i * (cw + 12), 276, cw, 60, 16, WHITE, 0.055)

        T = self.T
        T("HUSS", 24, 20, 28, TXT, True)
        T("hand-chop sound trigger", 108, 33, 13, DIM)
        T("Chop score", PX + 22, 102, 12, MUTED, True)
        for i, lab in enumerate(["FPS", "HAND SEEN", "PLAYS"]):
            T(lab, PX + i * (cw + 12) + 14, 290, 10, DIM, True)
        T("Threshold (model mode)", self.sl_thr.x, 412, 12, MUTED)
        T("Cooldown", self.sl_cd.x, 454, 12, MUTED)
        T("Training data", PX + 22, 524, 12, MUTED, True)
        T("Score history", VX + 20, 606, 12, MUTED, True)
        return self.flush(cv)

    # ---------- dynamic drawing ----------
    def vmap(self, x, y, w, h):
        s = min(VW / w, VH / h)
        return VX + (VW - w * s) / 2 + (w - x) * s, VY + (VH - h * s) / 2 + y * s   # mirrored

    def draw_video(self, cv):
        now = time.time()
        fl = max(0.0, min(1.0, (self.flash_until - self.t_now) / 0.35))
        if fl > 0:
            glow(cv, VX, VY, VW, VH, 22, GREEN, 0.55 * fl, 26)
        elif self.rec is not None:
            glow(cv, VX, VY, VW, VH, 22, RED if self.rec == 1 else AMBER, 0.22 + 0.16 * np.sin(now * 4), 26)

        if getattr(self, '_box', None) is None:
            self._box = np.full((VH, VW, 3), (9, 10, 15), np.uint8)   # letterbox bars stay dark
        box = self._box
        h, w = self.frame.shape[:2]
        s = min(VW / w, VH / h)
        nw, nh = int(w * s), int(h * s)
        ox, oy = (VW - nw) // 2, (VH - nh) // 2
        fr = cv2.cvtColor(cv2.flip(self.frame, 1), cv2.COLOR_BGR2RGB)
        box[oy:oy + nh, ox:ox + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        put_rounded(cv, VX, VY, box, 22)

        for hd in self.info:                       # skeleton, with a dark under-stroke for contrast
            pts = [tuple(int(v) for v in self.vmap(px, py, w, h)) for px, py in hd["p"]]
            col = GREEN if hd["blade"] else (226, 232, 240)
            for a, b in HAND_CONN:
                cv2.line(cv, pts[a], pts[b], (0, 0, 0), 4, cv2.LINE_AA)
            for a, b in HAND_CONN:
                cv2.line(cv, pts[a], pts[b], col, 2, cv2.LINE_AA)
            for q in pts:
                cv2.circle(cv, q, 3, col, -1, cv2.LINE_AA)
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            lab = (f"{hd['score']:.2f}" if (self.engine.use_model and self.model.ready)
                   else ("blade" if hd["blade"] else "-"))
            lw = tw(lab, 13, True) + 20
            lx, ly = min(xs), max(VY + 8, min(ys) - 34)
            paint(cv, lx, ly, lw, 24, 12, INK, 0.72)
            self.T(lab, lx + lw // 2, ly + 12, 13, GREEN if hd["blade"] else MUTED, True, "mm")

        if fl > 0:
            self.T("HUSS!", VX + 28, VY + 20, 64, GREEN, True, alpha=fl)
        if self.rec is not None:
            c = RED if self.rec == 1 else AMBER
            paint(cv, VX + 18, VY + VH - 46, 150, 30, 15, INK, 0.72)
            cv2.circle(cv, (VX + 36, VY + VH - 31), int(5 + 1.5 * np.sin(now * 6)), c, -1, cv2.LINE_AA)
            self.T("Recording chop" if self.rec == 1 else "Recording other", VX + 52, VY + VH - 31, 12, TXT, True, "lm")
        if time.time() < self.msg_until:                      # toast
            mw = tw(self.msg, 13) + 36
            tx = VX + (VW - mw) // 2
            paint(cv, tx, VY + VH - 56, mw, 36, 18, INK, 0.82)
            self.T(self.msg, tx + mw // 2, VY + VH - 38, 13, TXT, False, "mm")

    def draw_gauge(self, cv):
        use_m = self.engine.use_model and self.model.ready
        score, thr = self.last_score, self.engine.thr
        active = (score >= thr) if use_m else (score > 0.5)
        cx, cy, R, th = PX + 90, 186, 56, 10
        cv2.ellipse(cv, (cx, cy), (R, R), 0, 135, 405, TRACK, th, cv2.LINE_AA)
        for a in (135, 405):
            cv2.circle(cv, (int(cx + R * np.cos(np.radians(a))), int(cy + R * np.sin(np.radians(a)))),
                       th // 2, TRACK, -1, cv2.LINE_AA)
        sweep = 270 * min(max(score, 0.0), 1.0)
        col = GREEN if active else BLUE
        if sweep > 2:
            cv2.ellipse(cv, (cx, cy), (R, R), 0, 135, 135 + sweep, col, th, cv2.LINE_AA)
            for a in (135, 135 + sweep):
                cv2.circle(cv, (int(cx + R * np.cos(np.radians(a))), int(cy + R * np.sin(np.radians(a)))),
                           th // 2, col, -1, cv2.LINE_AA)
        if use_m:
            a = np.radians(135 + 270 * thr)
            p1 = (int(cx + (R - 11) * np.cos(a)), int(cy + (R - 11) * np.sin(a)))
            p2 = (int(cx + (R + 11) * np.cos(a)), int(cy + (R + 11) * np.sin(a)))
            cv2.line(cv, p1, p2, TXT, 2, cv2.LINE_AA)
            self.T(f"{score:.2f}", cx, cy - 2, 30, TXT, True, "mm")
            self.T("score", cx, cy + 22, 11, DIM, False, "mm")
        else:
            self.T("BLADE" if active else "idle", cx, cy, 20, GREEN if active else MUTED, True, "mm")

        sx = PX + 182
        status, scol = (("Chop detected", GREEN) if active else ("Waiting", MUTED))
        if self.rec is not None:
            status, scol = "Recording", (RED if self.rec == 1 else AMBER)
        self.T("STATUS", sx, 122, 10, DIM, True)
        self.T(status, sx, 138, 19, scol, True)
        self.T("MODE", sx, 178, 10, DIM, True)
        self.T("Model" if use_m else "Rule", sx, 194, 15, TXT, True)
        self.T("THRESHOLD", sx, 220, 10, DIM, True)
        self.T(f"{thr:.2f}" if use_m else "n/a", sx, 236, 15, TXT, True)

    def draw_stats(self, cv):
        cw = (PW - 24) // 3
        vals = [f"{self.fps:.0f}", f"{100 * sum(self.seen) // max(1, len(self.seen))}%", str(self.plays)]
        for i, v in enumerate(vals):
            self.T(v, PX + i * (cw + 12) + 14, 308, 20, TXT, True)

    def hovered(self, name):
        x, y, w, h = self.buttons[name]
        mx, my = self.mouse
        return x <= mx <= x + w and y <= my <= y + h

    def draw_controls(self, cv):
        use_m = self.engine.use_model and self.model.ready
        x, y, w, h = PX + 20, 360, PW - 40, 34
        paint(cv, x, y, w, h, 17, WHITE, 0.07)
        sel = "mode_model" if use_m else "mode_rule"
        bx, by, bw, bh = self.buttons[sel]
        paint(cv, bx + 3, by + 3, bw - 6, bh - 6, 14, BLUE)
        for n in ("mode_rule", "mode_model"):
            bx, by, bw, bh = self.buttons[n]
            if n != sel and self.hovered(n):
                paint(cv, bx + 3, by + 3, bw - 6, bh - 6, 14, WHITE, 0.06)
            self.T(self.labels[n], bx + bw // 2, by + bh // 2, 13, INK if n == sel else MUTED, True, "mm")

        for s in self.sliders:
            f = (s.val - s.lo) / (s.hi - s.lo)
            kx = s.x + int(s.w * f)
            vt = s.fmt.format(s.val)
            self.T(vt, s.x + s.w, s.y - 22, 12, TXT, True, "ra")
            paint(cv, s.x, s.y - 3, s.w, 6, 3, TRACK)
            paint(cv, s.x, s.y - 3, max(6, kx - s.x), 6, 3, hgrad(max(6, kx - s.x), 6, BLUE, GREEN))
            glow(cv, kx - 9, s.y - 9, 18, 18, 9, BLUE, 0.35 if self.drag is s else 0.15, 10)
            cv2.circle(cv, (kx, s.y), 9, WHITE, -1, cv2.LINE_AA)

    def draw_data(self, cv):
        now = time.time()
        for i, (lab, n, col) in enumerate([("Chop", self.ds.count(1), RED), ("Other", self.ds.count(0), AMBER)]):
            x = PX + 22 + i * ((PW - 44) // 2 + 6)
            bw = (PW - 44) // 2 - 6
            self.T(lab, x, 542, 12, MUTED)
            self.T(str(n), x + bw, 541, 14, TXT, True, "ra")
            paint(cv, x, 564, bw, 5, 2, TRACK)
            paint(cv, x, 564, max(5, int(bw * min(n / 300, 1))), 5, 2, col)
        info = self.model.info if self.model.ready else "No model yet. Record both classes, then Train."
        for i, ln in enumerate(self.wrap(info, 44)[:2]):
            self.T(ln, PX + 22, 580 + i * 15, 11, DIM)

        for n in ("rec_chop", "rec_other", "train", "clear"):
            x, y, w, h = self.buttons[n]
            hov = self.hovered(n)
            if n in ("rec_chop", "rec_other"):
                want = 1 if n == "rec_chop" else 0
                if self.rec == want:
                    c = RED if want else AMBER
                    paint(cv, x, y, w, h, h // 2, c)
                    cv2.circle(cv, (x + 18, y + h // 2), int(4 + 1.2 * np.sin(now * 6)), INK, -1, cv2.LINE_AA)
                    self.T("Stop", x + w // 2 + 6, y + h // 2, 12, INK, True, "mm")
                else:
                    paint(cv, x, y, w, h, h // 2, WHITE, 0.14 if hov else 0.08)
                    cv2.circle(cv, (x + 18, y + h // 2), 4, RED if want else AMBER, -1, cv2.LINE_AA)
                    self.T(self.labels[n], x + w // 2 + 6, y + h // 2, 12, TXT, True, "mm")
            elif n == "train":
                paint(cv, x, y, w, h, h // 2, GREEN, 1.0 if hov else 0.92)
                self.T("Train", x + w // 2, y + h // 2, 12, INK, True, "mm")
            else:
                paint(cv, x, y, w, h, h // 2, WHITE, 0.14 if hov else 0.08)
                self.T("Clear data", x + w // 2, y + h // 2, 12, MUTED, True, "mm")

    @staticmethod
    def wrap(s, n):
        out, cur = [], ""
        for wd in s.split():
            if len(cur) + len(wd) + 1 > n:
                out.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        return out + [cur] if cur else out

    def draw_spark(self, cv):
        x0, y0, w, h = VX + 20, 634, VW - 40, 48
        if len(self.hist) < 2:
            return
        step = w / (self.hist.maxlen - 1)
        pts = np.array([[x0 + i * step, y0 + h - h * min(max(s, 0), 1)] for i, (s, _) in enumerate(self.hist)])
        if self.engine.use_model and self.model.ready:
            ty = int(y0 + h - h * self.engine.thr)
            for x in range(x0, x0 + w, 12):
                cv2.line(cv, (x, ty), (x + 5, ty), DIM, 1, cv2.LINE_AA)
        ax0, ay0 = int(x0) - 2, int(y0) - 2
        area = np.zeros((h + 6, w + 6), np.float32)
        poly = (np.vstack([pts, [pts[-1][0], y0 + h], [pts[0][0], y0 + h]]) - [ax0, ay0]).astype(np.int32)
        cv2.fillPoly(area, [poly], 1.0, cv2.LINE_AA)
        blend(cv, ax0, ay0, area, BLUE, 0.16)
        for i, (_, pl) in enumerate(self.hist):
            if pl:
                cv2.circle(cv, (int(pts[i][0]), y0 - 4), 3, GREEN, -1, cv2.LINE_AA)
        cv2.polylines(cv, [pts.astype(np.int32)], False, BLUE, 2, cv2.LINE_AA)

    def render(self):
        """Returns a BGR image ready for cv2.imshow."""
        cv = self.static.copy()
        # header status pill
        now = time.time()
        if self.rec is not None:
            pill, col = ("Recording chop" if self.rec == 1 else "Recording other"), (RED if self.rec == 1 else AMBER)
        elif self.engine.use_model and self.model.ready:
            pill, col = "Listening  ·  model", GREEN
        else:
            pill, col = "Listening  ·  rule", BLUE
        pw = tw(pill, 13, True) + 48
        paint(cv, W - 24 - pw, 22, pw, 34, 17, col, 0.16)
        cv2.circle(cv, (W - 24 - pw + 20, 39), int(4 + 1.2 * np.sin(now * 5)), col, -1, cv2.LINE_AA)
        self.T(pill, W - 24 - pw + 34, 39, 13, col, True, "lm")

        if self.frame is not None:
            self.draw_video(cv)
        self.draw_gauge(cv)
        self.draw_stats(cv)
        self.draw_controls(cv)
        self.draw_data(cv)
        self.draw_spark(cv)
        cv = self.flush(cv)
        out = cv2.cvtColor(cv, cv2.COLOR_RGB2BGR)
        if self.scale != 1.0:
            out = cv2.resize(out, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return out


def make_player():
    try:
        import pygame
        pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=256)
        pygame.mixer.set_num_channels(16)
        snd = pygame.mixer.Sound(SOUND_PATH)
        return snd.play
    except Exception as e:
        print("Audio unavailable:", e)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--scale", type=float, default=1.0, help="window size, e.g. 0.85 for small screens")
    args = ap.parse_args()
    app = App(args.source, make_player(), args.scale)
    if not app.cap.isOpened():
        print("Could not open the video source. On Mac, allow camera access for your terminal.")
        return
    cv2.namedWindow("HUSS", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("HUSS", app.on_mouse)
    while True:
        ok, frame = app.cap.read()
        if not ok:
            break
        app.step(frame, time.time())
        cv2.imshow("HUSS", app.render())
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q") or cv2.getWindowProperty("HUSS", cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k == ord("1"):
            app.click("rec_chop")
        elif k == ord("2"):
            app.click("rec_other")
        elif k == ord("t"):
            app.click("train")
        elif k == ord("m"):
            app.click("mode_rule" if app.engine.use_model else "mode_model")
    app.ds.save()
    app.cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
