"""Zip files -> cached crops + landmark features, with the person ID of every frame."""
import multiprocessing as mp_, sys, time, zipfile
import cv2, numpy as np
from vision import ROOT, FEATURES, SIZE, make_landmarker, detect, crops

CACHE = ROOT / "data" / "cache"

def init():
    global LM, Z
    cv2.setNumThreads(1)
    LM = make_landmarker(); Z = {}

def work(job):
    split, name = job
    if split not in Z:
        Z[split] = zipfile.ZipFile(ROOT / "data" / "zips" / f"{split}.zip")
    img = cv2.imdecode(np.frombuffer(Z[split].read(name), np.uint8), cv2.IMREAD_COLOR)
    if img is None: return None
    s = 960 / max(img.shape[:2])
    if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    d = detect(LM, rgb)
    c = crops(rgb, d[0]) if d else None
    return (c[0], c[1], [d[1][k] for k in FEATURES]) if c else None

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    jobs = [(s, n) for s in ("train", "validation", "test")
            for n in zipfile.ZipFile(ROOT / "data" / "zips" / f"{s}.zip").namelist() if n.endswith(".jpg")]
    if limit: jobs = jobs[::max(1, len(jobs) // limit)]
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.time(); face, eyes, feat, meta, missed = [], [], [], [], 0
    with mp_.Pool(6, init) as pool:
        for (split, name), r in zip(jobs, pool.imap(work, jobs, chunksize=8)):
            if r is None: missed += 1; continue
            person, frame = name.split("/")[-1][:-4].split("_")
            face.append(r[0]); eyes.append(r[1]); feat.append(r[2])
            meta.append((split, person, int(frame), int("/drowsy/" in name)))
    print(f"{len(face)} ok, {missed} without a face, {time.time()-t:.0f}s")
    if limit: sys.exit()
    np.save(CACHE / "face.npy", np.stack(face)); np.save(CACHE / "eyes.npy", np.stack(eyes))
    sp, pe, fr, y = zip(*meta)
    np.savez(CACHE / "meta.npz", feat=np.array(feat, np.float32), split=sp, person=pe, frame=fr, y=y)
