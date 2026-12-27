"""Closed-eye rule on the dataset people who wear glasses in some or all frames (never used in training). Usage: eval_glasses.py eyenet_v1 eyenet"""
import sys, numpy as np, torch
import eyenet
from engine import CLOSED_SCORE
from vision import ROOT
z = np.load(ROOT / "data/cache/eye_crops.npz")          # labels: row in eye_crops.npz, file, label
lab = [l.strip().split(",") for l in open(ROOT / "reports/glasses_labels.csv")]; ix = [int(l[0]) for l in lab]; y = np.array([l[2] for l in lab])
C, V = z["c"][ix], z["v"][ix]; lid = np.clip((V[:, 0] - .2) / .5, 0, 1); w = V[:, 5:7] ** 2; torch.set_num_threads(3)
for name in sys.argv[1:] or ["eyenet"]:
    net = eyenet.build(); net.load_state_dict(torch.load(ROOT / f"models/{name}.pth", weights_only=True)); net.eval()
    with torch.inference_mode(): p = torch.cat([net(eyenet.to_tensor(C[i:i+32].reshape(-1, 96, 96, 3)))[:, 0].sigmoid() for i in range(0, len(C), 32)]).numpy().reshape(-1, 2)
    p = (p * w).sum(1) / w.sum(1); s = (p + lid) / 2; c, o, e = y == "closed", y == "open", y == "easy_open"
    print(f"{name}: EyeNet alone: closed caught {(p[c]>.5).sum()}/{c.sum()}, hard open wrong {(p[o]>.5).sum()}/{o.sum()}, easy open wrong {(p[e]>.5).sum()}/{e.sum()}")
    for t in (.66, .7, CLOSED_SCORE): print(f"   full rule > {t}: closed caught {(s[c]>t).sum()}/{c.sum()}, hard open wrong {(s[o]>t).sum()}/{o.sum()}, easy open wrong {(s[e]>t).sum()}/{e.sum()}")
    print("   missed at limit:", [lab[i][1].split("/")[1] + f" p{p[i]:.2f} lid{lid[i]:.2f}" for i in np.where(c & (s <= CLOSED_SCORE))[0]])
