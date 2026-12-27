"""Build a video with a known timeline from dataset frames of one person (person ID as argument)."""
import sys, zipfile, cv2, numpy as np
from vision import ROOT, FEATURES
m = np.load(ROOT/"data/cache/meta.npz"); b = m["feat"][:, FEATURES.index("blink")]
who = sys.argv[1]; best = None
for y in (0, 1):
    q = (m["person"] == who) & (m["y"] == y); o, c = np.where(q & (b < .33))[0], np.where(q & (b > .6))[0]
    if best is None or min(len(o), len(c)) > min(len(best[0]), len(best[1])): best = (o, c)
o, c = best; print("person", who, "open", len(o), "closed", len(c)); assert len(o) and len(c)
def load(i):
    s, l = m["split"][i], ("alert", "drowsy")[m["y"][i]]
    im = cv2.imdecode(np.frombuffer(zipfile.ZipFile(ROOT/f"data/zips/{s}.zip").read(f"{s}/{l}/{who}_{m['frame'][i]}.jpg"), np.uint8), 1)
    k = 720/max(im.shape[:2]); return cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
O, C = [load(i) for i in o[:4]], [load(i) for i in c[:2]]
fps = 20; w = cv2.VideoWriter(str(ROOT/f"reports/test_{who}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, O[0].shape[1::-1])
def put(im, s):
    for _ in range(round(s*fps)): w.write(np.clip(im + np.random.normal(0, 3, im.shape), 0, 255).astype(np.uint8))
for k in range(8): put(O[0], 2.3); put(C[0], .2)            # 0-20 s: awake, normal blinks
put(C[-1], 3); put(O[0], 6)                                 # 20-23 s: microsleep, then awake
w.release()
