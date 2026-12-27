"""SHIELD live driver drowsiness monitor.  Keys: Q quit, R recalibrate, M mute."""
import argparse, csv, sys, time, wave
from datetime import datetime
import cv2, numpy as np
from vision import ROOT, R_EYE, L_EYE
from pipeline import Detector
try: import winsound
except ImportError: winsound = None

COL = dict(ALERT=(90, 190, 60), CALIBRATING=(200, 150, 40), WARNING=(0, 165, 255), DROWSY=(40, 40, 230))
SOUND = ROOT / "models" / "alarm.wav"

class Alarm:
    def __init__(self):
        self.on = False
        if not SOUND.exists():
            t = np.arange(22050) / 22050
            s = np.sign(np.sin(2 * np.pi * np.where(t % .5 < .25, 880, 1320) * t)) * .6
            with wave.open(str(SOUND), "wb") as w:
                w.setparams((1, 2, 22050, 0, "NONE", "")); w.writeframes((s * 32767).astype("<i2").tobytes())
    def set(self, on):
        if on == self.on: return
        self.on = on
        if winsound is None: print("\a", end="", flush=True)
        elif on: winsound.PlaySound(str(SOUND), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
        else: winsound.PlaySound(None, 0)

def draw(img, s, fps, muted):
    h, w = img.shape[:2]; k = h / 720; c = COL.get(s["state"], (150, 150, 150))
    def text(x, y, msg, size=.7, col=(255, 255, 255), th=2):
        cv2.putText(img, msg, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size * k, (0, 0, 0), int(th + 3), cv2.LINE_AA)
        cv2.putText(img, msg, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size * k, col, th, cv2.LINE_AA)
    if s["pts"] is not None:
        for e in (R_EYE, L_EYE): cv2.polylines(img, [s["pts"][e].astype(int)], True, c, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w, int(64 * k)), c, -1)
    label = f"CALIBRATING {s['progress']:.0%} - look at the road" if s["state"] == "CALIBRATING" else s["state"]
    text(16 * k, 45 * k, label, 1.2, th=3)
    if s["alarm"]: cv2.rectangle(img, (4, 4), (w - 4, h - 4), COL["DROWSY"], int(14 * k))
    for i, r in enumerate(s["reasons"]): text(16 * k, (104 + 34 * i) * k, r, .8)
    rows = [f"Eyes: {'closed' if s['closed'] else 'open'} ({s['eye_score']:.2f})", f"PERCLOS (60s): {s['perclos']:.0%}", f"Yawns (5 min): {s['yawns']}"]
    if s["shield"] is not None: rows.append(f"SHIELD score (info only): {s['shield']:.2f}")
    rows.append(f"{fps:.0f} FPS" + ("  MUTED" if muted else ""))
    for i, r in enumerate(rows): text(16 * k, h - (20 + 30 * (len(rows) - 1 - i)) * k, r, .65)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0); ap.add_argument("--video"); ap.add_argument("--save")
    ap.add_argument("--no-window", action="store_true"); ap.add_argument("--no-shield", action="store_true")
    a = ap.parse_args()
    if a.video: cap = cv2.VideoCapture(a.video)
    else:
        cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit("Camera/video could not be opened. Close other camera apps, check Windows Settings > Privacy > Camera, or try --camera 1")
    print("Loading models..."); det, bell = Detector(not a.no_shield), Alarm()
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30; n = fails = 0; fps = 0.0; muted = bool(a.video); out = None; last = None
    (ROOT / "reports").mkdir(exist_ok=True)
    t0 = time.perf_counter(); prev = t0
    with open(ROOT / "reports" / "events.csv", "a", newline="") as fh:
        log = csv.writer(fh)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if a.video or fails > 60: print("Video finished." if a.video else "Camera stopped sending frames."); break
                    time.sleep(.03); continue
                fails = 0
                t = n / vfps if a.video else time.perf_counter() - t0; n += 1
                s = det.step(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
                now = time.perf_counter(); fps = .9 * fps + .1 / max(now - prev, 1e-3); prev = now
                bell.set(s["alarm"] and not muted)
                if s["state"] != last:
                    last = s["state"]; log.writerow([datetime.now().isoformat(timespec="seconds"), f"{t:.1f}", last, "; ".join(s["reasons"])]); fh.flush()
                    print(f"{t:7.1f}s  {last:12s} {'; '.join(s['reasons'])}", flush=True)
                draw(frame, s, fps, muted)
                if a.save:
                    if out is None: out = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), vfps, frame.shape[1::-1])
                    out.write(frame)
                if not a.no_window:
                    cv2.imshow("SHIELD", frame); key = cv2.waitKey(1) & 255
                    if key in (ord("q"), 27) or cv2.getWindowProperty("SHIELD", cv2.WND_PROP_VISIBLE) < 1: break
                    if key == ord("m"): muted = not muted
                    if key == ord("r"): det.reset()
        except KeyboardInterrupt: pass
        finally:
            bell.set(False); cap.release(); cv2.destroyAllWindows()
            if out is not None: out.release()
    print(f"{n} frames, {n / (time.perf_counter() - t0):.1f} FPS average")

if __name__ == "__main__": main()
