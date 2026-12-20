"""
HUSS - hand-chop detector with in-app training and a dashboard.

    pip install mediapipe==0.10.21 opencv-python pygame numpy scikit-learn

Layout:
    huss_app.py
    sounds/huss.wav          (data/ is created automatically)

Run:  python huss_app.py            (camera 0)
      python huss_app.py --source 1 (other camera, or a video file path)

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
W, H = 1040, 670
VX, VY, VW, VH = 20, 76, 640, 480
PX = 684
BG, CARD, EDGE = (30, 27, 26), (46, 42, 40), (66, 61, 58)
TXT, MUTED = (238, 238, 238), (155, 150, 148)
GREEN, RED, AMBER, BLUE = (110, 214, 120), (96, 96, 240), (60, 184, 250), (250, 170, 90)
F, FB = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX


def rrect(img, x, y, w, h, color, r=10, fill=True, th=1):
    x2, y2 = x + w, y + h
    pts = [(x + r, y), (x2 - r, y), (x2, y + r), (x2, y2 - r), (x2 - r, y2), (x + r, y2), (x, y2 - r), (x, y + r)]
    if fill:
        cv2.rectangle(img, (x + r, y), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x, y + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x + r, y + r), (x2 - r, y + r), (x + r, y2 - r), (x2 - r, y2 - r)]:
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.polylines(img, [np.array(pts)], True, color, th, cv2.LINE_AA)


def text(img, s, x, y, scale=0.5, color=TXT, font=F, th=1):
    cv2.putText(img, s, (x, y), font, scale, color, th, cv2.LINE_AA)


def text_w(s, scale=0.5, font=F, th=1):
    return cv2.getTextSize(s, font, scale, th)[0][0]


class Slider:
    def __init__(self, name, x, y, w, lo, hi, val, fmt):
        self.name, self.x, self.y, self.w, self.lo, self.hi, self.val, self.fmt = name, x, y, w, lo, hi, val, fmt

    def hit(self, mx, my):
        return self.x - 8 <= mx <= self.x + self.w + 8 and self.y - 14 <= my <= self.y + 14

    def set_x(self, mx):
        f = min(max((mx - self.x) / self.w, 0.0), 1.0)
        self.val = self.lo + f * (self.hi - self.lo)


class App:
    def __init__(self, source, play_fn=None):
        self.ds, self.model, self.engine = Dataset(), BladeModel(), Engine()
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                              min_detection_confidence=0.4, min_tracking_confidence=0.4)
        self.play_fn, self.plays, self.flash_until = play_fn, 0, 0.0
        self.rec = None                       # None | 1 (chop) | 0 (other)
        self.sl_thr = Slider("Threshold", PX + 16, 332, W - PX - 40, 0.30, 0.95, 0.60, "{:.2f}")
        self.sl_cd = Slider("Cooldown", PX + 16, 380, W - PX - 40, 0.15, 0.80, 0.35, "{:.2f}s")
        self.sliders, self.drag = [self.sl_thr, self.sl_cd], None
        cw = (W - PX - 40 - 10) // 2
        bx = PX + 16
        self.buttons = {
            "mode_rule": (bx, 262, cw, 30, "RULE"), "mode_model": (bx + cw + 10, 262, cw, 30, "MODEL"),
            "rec_chop": (bx, 470, cw, 34, "REC CHOP"), "rec_other": (bx + cw + 10, 470, cw, 34, "REC OTHER"),
            "train": (bx, 514, cw, 34, "TRAIN"), "clear": (bx + cw + 10, 514, cw, 34, "CLEAR DATA"),
        }
        if self.model.ready:
            self.engine.use_model = True
        self.msg, self.msg_until = "", 0.0
        self.seen, self.hist = deque(maxlen=60), deque(maxlen=210)
        self.fps, self.tprev, self.last_score = 0.0, time.time(), 0.0
        self.info = []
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
                self.say("No model yet: record data, then TRAIN")
        elif name in ("rec_chop", "rec_other"):
            want = 1 if name == "rec_chop" else 0
            self.rec = None if self.rec == want else want
            if self.rec is None:
                self.ds.save()
        elif name == "train":
            self.rec = None
            self.ds.save()
            self.say("Training...", 30)
            ok, m = self.model.fit(self.ds)
            if ok:
                self.engine.use_model = True
            self.say(m, 8)
        elif name == "clear":
            self.ds.clear()
            self.say("Training data cleared")

    def on_mouse(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            for n, (bx, by, bw, bh, _l) in self.buttons.items():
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
            self.flash_until = t + 0.25
            if self.play_fn:
                self.play_fn()
        self.last_score = max([hd["score"] for hd in self.info], default=0.0)
        self.hist.append((self.last_score, play))

        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.tprev, 1e-6)
        self.tprev = now
        self.t_now = t
        self.frame = frame

    # ---------- drawing ----------
    def draw_video(self, canvas):
        fr = self.frame.copy()
        h, w = fr.shape[:2]
        for hd in self.info:
            p = hd["p"].astype(int)
            col = GREEN if hd["blade"] else (230, 230, 230)
            for a, b in HAND_CONN:
                cv2.line(fr, tuple(p[a]), tuple(p[b]), col, 2, cv2.LINE_AA)
            for q in p:
                cv2.circle(fr, tuple(q), 3, col, -1, cv2.LINE_AA)
        fr = cv2.flip(fr, 1)                      # mirror for a natural "selfie" view
        for hd in self.info:
            p = hd["p"]
            x0, y0 = int(w - p[:, 0].max()) - 8, int(p[:, 1].min()) - 10
            lab = f"{hd['score']:.2f}" if (self.engine.use_model and self.model.ready) else ("BLADE" if hd["blade"] else "-")
            col = GREEN if hd["blade"] else MUTED
            cv2.rectangle(fr, (x0, y0 - 22), (x0 + text_w(lab, 0.55) + 12, y0 - 2), (0, 0, 0), -1)
            text(fr, lab, x0 + 6, y0 - 7, 0.55, col)
        s = min(VW / w, VH / h)
        nw, nh = int(w * s), int(h * s)
        fr = cv2.resize(fr, (nw, nh))
        canvas[VY:VY + VH, VX:VX + VW] = 0
        ox, oy = (VW - nw) // 2, (VH - nh) // 2
        canvas[VY + oy:VY + oy + nh, VX + ox:VX + ox + nw] = fr
        rec_col = None
        if self.t_now < self.flash_until:
            rec_col = GREEN
        elif self.rec is not None:
            rec_col = RED if self.rec == 1 else AMBER
        cv2.rectangle(canvas, (VX - 2, VY - 2), (VX + VW + 1, VY + VH + 1), rec_col or EDGE, 4 if rec_col else 1)
        if self.t_now < self.flash_until:
            text(canvas, "HUSS!", VX + 18, VY + 70, 2.0, GREEN, FB, 3)

    def draw_panel(self, c):
        text(c, "SCORE", PX + 16, 100, 0.45, MUTED)
        rrect(c, PX, 76, W - PX - 20, 96, CARD)
        mode_model = self.engine.use_model and self.model.ready
        big = f"{self.last_score:.2f}" if mode_model else ("BLADE" if self.last_score > 0.5 else "idle")
        text(c, big, PX + 16, 142, 1.5, GREEN if self.last_score >= self.engine.thr else TXT, FB, 2)
        bx, by, bw = PX + 16, 154, W - PX - 52
        rrect(c, bx, by, bw, 8, EDGE, 4)
        if mode_model:
            rrect(c, bx, by, max(8, int(bw * self.last_score)), 8, GREEN if self.last_score >= self.engine.thr else BLUE, 4)
            tx = bx + int(bw * self.engine.thr)
            cv2.line(c, (tx, by - 5), (tx, by + 13), TXT, 2)

        for i, (lab, val) in enumerate([("FPS", f"{self.fps:.0f}"),
                                        ("HAND SEEN", f"{100 * sum(self.seen) // max(1, len(self.seen))}%"),
                                        ("PLAYS", str(self.plays))]):
            cw = (W - PX - 20 - 20) // 3
            x = PX + i * (cw + 10)
            rrect(c, x, 184, cw, 56, CARD)
            text(c, lab, x + 10, 204, 0.38, MUTED)
            text(c, val, x + 10, 230, 0.8, TXT, FB)

        text(c, "DETECTION MODE", PX + 16, 256, 0.4, MUTED)
        for s in self.sliders:
            text(c, s.name, s.x, s.y - 14, 0.45, TXT)
            vtxt = s.fmt.format(s.val)
            text(c, vtxt, s.x + s.w - text_w(vtxt, 0.45), s.y - 14, 0.45, MUTED)
            rrect(c, s.x, s.y - 3, s.w, 6, EDGE, 3)
            f = (s.val - s.lo) / (s.hi - s.lo)
            rrect(c, s.x, s.y - 3, max(6, int(s.w * f)), 6, BLUE, 3)
            cv2.circle(c, (s.x + int(s.w * f), s.y), 9, TXT, -1, cv2.LINE_AA)
        text(c, "(threshold applies in MODEL mode)", PX + 16, 404, 0.38, MUTED)

        text(c, "TRAINING DATA", PX + 16, 432, 0.4, MUTED)
        text(c, f"chop {self.ds.count(1)}   other {self.ds.count(0)}", PX + 16, 454, 0.55, TXT)
        for n, (x, y, w, h, lab) in self.buttons.items():
            active = ((n == "mode_model" and mode_model) or (n == "mode_rule" and not mode_model)
                      or (n == "rec_chop" and self.rec == 1) or (n == "rec_other" and self.rec == 0))
            col = CARD
            if active:
                col = {"rec_chop": RED, "rec_other": AMBER}.get(n, (88, 150, 96))
            rrect(c, x, y, w, h, col)
            rrect(c, x, y, w, h, EDGE, fill=False)
            if active and n.startswith("rec"):
                cv2.circle(c, (x + 16, y + h // 2), 5, (255, 255, 255), -1, cv2.LINE_AA)
            tx = x + (w - text_w(lab, 0.5)) // 2
            text(c, lab, tx, y + h // 2 + 6, 0.5, (20, 20, 20) if active and n in ("rec_other",) else TXT)

        info = self.model.info if self.model.ready else "no model yet - record, then TRAIN"
        for i, ln in enumerate(self.wrap(info, 36)):
            text(c, ln, PX + 16, 576 + i * 18, 0.42, MUTED)
        if time.time() < self.msg_until and self.msg != self.model.info:
            for i, ln in enumerate(self.wrap(self.msg, 36)):
                text(c, ln, PX + 16, 622 + i * 18, 0.45, AMBER)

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

    def draw_spark(self, c):
        x0, y0, w, h = VX, VY + VH + 16, VW, 80
        rrect(c, x0, y0, w, h, CARD)
        text(c, "score history", x0 + 10, y0 + 16, 0.4, MUTED)
        n = len(self.hist)
        if n < 2:
            return
        step = (w - 20) / (self.hist.maxlen - 1)
        ty = int(y0 + h - 8 - (h - 28) * self.engine.thr)
        if self.engine.use_model and self.model.ready:
            for x in range(x0 + 10, x0 + w - 10, 10):
                cv2.line(c, (x, ty), (x + 5, ty), MUTED, 1)
        pts = []
        for i, (s, pl) in enumerate(self.hist):
            x = int(x0 + 10 + i * step)
            y = int(y0 + h - 8 - (h - 28) * s)
            pts.append((x, y))
            if pl:
                cv2.line(c, (x, y0 + 22), (x, y0 + h - 6), GREEN, 2)
        cv2.polylines(c, [np.array(pts)], False, BLUE, 2, cv2.LINE_AA)

    def render(self):
        c = np.full((H, W, 3), BG, np.uint8)
        text(c, "HUSS", 20, 48, 1.1, TXT, FB, 2)
        text(c, "hand-chop sound trigger", 118, 46, 0.5, MUTED)
        if self.rec is not None:
            pill, col = ("REC CHOP" if self.rec == 1 else "REC OTHER"), (RED if self.rec == 1 else AMBER)
        elif self.engine.use_model and self.model.ready:
            pill, col = "LISTENING - MODEL", GREEN
        else:
            pill, col = "LISTENING - RULE", BLUE
        pw = text_w(pill, 0.55) + 36
        rrect(c, W - 20 - pw, 22, pw, 32, col)
        text(c, pill, W - 20 - pw + 18, 44, 0.55, (20, 20, 20), F, 2)
        self.draw_video(c)
        self.draw_panel(c)
        self.draw_spark(c)
        return c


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
    ap.add_argument("--source", default="0")
    args = ap.parse_args()
    app = App(args.source, make_player())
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
