"""Score the closed-eye rule on full-face frames of one split and draw every closed or borderline eye for review."""
import sys, zipfile, cv2, numpy as np, torch
import eyenet
from engine import CLOSED_SCORE
from vision import ROOT, make_landmarker, detect
split = sys.argv[1] if len(sys.argv) > 1 else "validation"
torch.set_num_threads(2); lm = make_landmarker(); net = eyenet.build(); net.load_state_dict(torch.load(eyenet.FILE, weights_only=True)); net.eval()
z = zipfile.ZipFile(ROOT/f"data/zips/{split}.zip"); R = []
for n in [i for i in z.namelist() if i.endswith(".jpg")]:
    im = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 1); s = 960/max(im.shape[:2])
    im = cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB); d = detect(lm, im)
    if d is None: continue
    c = eyenet.eye_crops(im, d[0])
    with torch.inference_mode(): p = net(eyenet.to_tensor(c))[:, 0].sigmoid().mean().item()
    R.append((n, (p + np.clip((d[1]["blink"] - .2) / .5, 0, 1)) / 2, np.hstack(c)))
s = np.array([r[1] for r in R]); order = np.argsort(-s); closed = order[s[order] > CLOSED_SCORE]; near = order[(s[order] <= CLOSED_SCORE) & (s[order] > .45)]
print(len(R), "faces | rule says closed", len(closed), "| borderline open", len(near))
def grid(ix):
    cells = []
    for j, i in enumerate(ix):
        c = cv2.resize(cv2.cvtColor(R[i][2], cv2.COLOR_RGB2BGR), (240, 120), interpolation=cv2.INTER_CUBIC); c = np.clip(c * max(1, min(4, 100 / (c.mean() + 1))), 0, 255).astype(np.uint8).copy()
        cv2.putText(c, f"{j} {s[i]:.2f}", (3, 18), 0, .55, (0, 255, 255), 2); cells.append(c)
    while len(cells) % 7: cells.append(np.zeros((120, 240, 3), np.uint8))
    return np.vstack([np.hstack(cells[k:k+7]) for k in range(0, len(cells), 7)])
cv2.imwrite(str(ROOT/f"reports/{split}_eyes.jpg"), np.vstack([grid(closed), np.full((12, 1680, 3), 255, np.uint8), grid(near)]))
