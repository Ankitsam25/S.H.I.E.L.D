"""Time-based drowsiness logic. No camera or neural network here, so it can be tested alone."""
from collections import deque
import numpy as np

CALIBRATION_S = 8.0      # look at the road normally
CLOSED_SCORE = 0.74      # chosen on 664 hand-checked dataset frames (see README)
LONG_CLOSURE_S = 1.0     # eyes shut this long -> alarm
SLOW_CLOSURE_S = 0.30    # shorter closures are normal blinks and do not count towards PERCLOS
WINDOW_S = 60.0
PERCLOS_WARN, PERCLOS_ALARM = 0.08, 0.15
# Real yawns in the dataset have mouth height/width 0.46-1.05 but a jaw score of only 0.12-0.77, so either one counts.
MOUTH_OPEN, JAW_OPEN, MOUTH_GAP_S = 0.45, 0.5, 0.3
YAWN_S, YAWN_WINDOW_S, YAWNS_WARN = 1.2, 300.0, 3
HEAD_DROP_DEG, HEAD_DROP_S = 20.0, 2.0
NO_FACE_S = 3.0
RECOVER_S = 1.0


class DrowsinessEngine:
    def __init__(self):
        self.t0 = None; self.cal = []; self.base = None
        self.closed_since = self.open_since = self.yawn_since = self.mouth_t = self.drop_since = self.missing_since = None
        self.slow = deque(); self.yawns = deque(); self.yawn_counted = False
        self.alarm = False

    def _closed(self, f):
        """EyeNet alone calls half-open eyes closed, so the landmark lid score must agree with it."""
        base = self.base["blink"] if self.base else 0.2
        lid = float(np.clip((f["blink"] - base) / (0.7 - base), 0, 1))
        return (f["eye_closed"] + lid) / 2

    def update(self, t, f):
        """t: seconds. f: dict(mar, blink, jaw, pitch, eye_closed) or None if no face. Returns a status dict."""
        if self.t0 is None: self.t0 = t
        if f is None: return self._no_face(t)
        self.missing_since = None
        score = self._closed(f); closed = score > CLOSED_SCORE

        if self.base is None:
            if not closed: self.cal.append((f["blink"], f["pitch"]))
            if t - self.t0 >= CALIBRATION_S and len(self.cal) >= 20:
                a = np.array(self.cal); self.base = dict(blink=float(np.clip(np.median(a[:, 0]), .2, .4)), pitch=float(np.median(a[:, 1])))

        # eye closure
        if closed:
            self.open_since = None
            if self.closed_since is None: self.closed_since = t
        else:
            if self.open_since is None: self.open_since = t
            if self.closed_since is not None:
                if t - self.closed_since >= SLOW_CLOSURE_S: self.slow.append((self.closed_since, t))
                self.closed_since = None
        shut_for = t - self.closed_since if closed else 0.0
        while self.slow and self.slow[0][1] < t - WINDOW_S: self.slow.popleft()
        shut = sum(b - max(a, t - WINDOW_S) for a, b in self.slow) + (shut_for if shut_for >= SLOW_CLOSURE_S else 0)
        perclos = min(1.0, shut / WINDOW_S)      # always a full minute, so one closure cannot dominate early on

        # yawns
        if f["jaw"] > JAW_OPEN or f["mar"] > MOUTH_OPEN:
            self.mouth_t = t
            if self.yawn_since is None: self.yawn_since, self.yawn_counted = t, False
            if not self.yawn_counted and t - self.yawn_since >= YAWN_S: self.yawns.append(t); self.yawn_counted = True
        elif self.mouth_t is None or t - self.mouth_t > MOUTH_GAP_S: self.yawn_since = None      # ignore one flickering frame
        yawning = self.yawn_since is not None and self.yawn_counted
        while self.yawns and self.yawns[0] < t - YAWN_WINDOW_S: self.yawns.popleft()

        # head dropped compared with the driver's own normal position (either sign: camera above or below)
        drop = abs((f["pitch"] - self.base["pitch"] + 180) % 360 - 180) if self.base else 0.0
        if drop > HEAD_DROP_DEG: self.drop_since = t if self.drop_since is None else self.drop_since
        else: self.drop_since = None
        head_for = t - self.drop_since if self.drop_since is not None else 0.0

        reasons, level = [], 0
        def flag(lv, text):
            nonlocal level
            level = max(level, lv); reasons.append(text)
        if shut_for >= LONG_CLOSURE_S: flag(2, f"Eyes closed {shut_for:.1f}s")
        if perclos >= PERCLOS_ALARM: flag(2 if shut_for >= SLOW_CLOSURE_S else 1, f"Eyes often closed ({perclos:.0%})")
        elif perclos >= PERCLOS_WARN: flag(1, f"Eyes often closed ({perclos:.0%})")
        if head_for >= HEAD_DROP_S: flag(2 if closed else 1, "Head down / not facing road")
        if len(self.yawns) >= YAWNS_WARN: flag(1, f"{len(self.yawns)} yawns in 5 min")

        recovered = self.open_since is not None and t - self.open_since >= RECOVER_S
        if shut_for >= LONG_CLOSURE_S or (level == 2 and not recovered): self.alarm = True
        elif recovered: self.alarm = False
        if self.alarm: level = 2; reasons = reasons or ["Waking up"]
        elif level == 2: level = 1
        state = ("CALIBRATING" if self.base is None and level == 0 else ("ALERT", "WARNING", "DROWSY")[level])
        return dict(state=state, alarm=self.alarm, reasons=reasons, perclos=perclos, shut_for=shut_for, eye_score=score, closed=closed,
                    yawns=len(self.yawns), yawning=yawning, head=drop, progress=min(1, (t - self.t0) / CALIBRATION_S))

    def _no_face(self, t):
        if self.missing_since is None: self.missing_since = t
        gone = t - self.missing_since
        # Losing the face while the eyes were shut may be a head falling forward: keep the alarm on.
        if gone > 0.5 and self.closed_since is not None and not self.alarm and self.missing_since - self.closed_since >= 0.5:
            self.alarm = True
        if gone > 10: self.alarm = False; self.closed_since = None
        state = "DROWSY" if self.alarm else ("NO FACE" if gone >= NO_FACE_S else "SEARCHING")
        return dict(state=state, alarm=self.alarm, reasons=["Face not visible"], perclos=0.0, shut_for=0.0, eye_score=0.0, closed=False,
                    yawns=len(self.yawns), yawning=False, head=0.0, progress=min(1, (t - self.t0) / CALIBRATION_S))
