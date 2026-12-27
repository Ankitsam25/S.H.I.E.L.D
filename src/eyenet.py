"""EyeNet: is one eye open or closed? Run this file to train it."""
import time
import cv2, numpy as np, torch
from torch import nn
from torchvision import models
from vision import ROOT, R_EYE, L_EYE
from model import MEAN, STD

EYE = 96
FILE = ROOT / "models" / "eyenet.pth"

def build(pretrained=False):
    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    net.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(576, 1))
    return net

def eye_crops(rgb, pts):
    """Two upright square crops, about 1.9 eye-widths wide; left eye mirrored to match the right."""
    out = []
    for idx, flip in ((R_EYE, False), (L_EYE, True)):
        a, b = pts[idx[0]], pts[idx[3]]
        c, d = (a + b) / 2, b - a
        ang, scale = np.degrees(np.arctan2(d[1], d[0])), EYE / (1.9 * np.linalg.norm(d) + 1e-6)
        M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(ang), float(scale))
        M[:, 2] += EYE / 2 - c
        e = cv2.warpAffine(rgb, M, (EYE, EYE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        out.append(e[:, ::-1] if flip else e)
    return out

def to_tensor(imgs):
    x = np.stack(imgs).astype(np.float32) / 255
    return torch.from_numpy(((x - np.float32(MEAN)) / np.float32(STD)).transpose(0, 3, 1, 2)).contiguous()

def main(epochs=6):
    import pyarrow.parquet as pq
    from sklearn.metrics import confusion_matrix, roc_auc_score
    torch.manual_seed(0); torch.set_num_threads(3); rng = np.random.default_rng(0)
    d = pq.read_table(ROOT / "data/eyes_ext/train.parquet").to_pydict()
    X = [cv2.cvtColor(cv2.imdecode(np.frombuffer(i["bytes"], np.uint8), 1), cv2.COLOR_BGR2RGB) for i in d["image"]]
    y = 1 - np.array(d["label"])                                   # 1 = closed
    # names look like _100_jpg.rf.<hash>.jpg: the same photo appears several times, so split by photo
    g = np.array([str(l) + (i["path"] or "").split("/")[-1].split(".rf.")[0] for i, l in zip(d["image"], d["label"])])
    photos = rng.permutation(np.unique(g)); test = np.isin(g, photos[: len(photos) // 5])
    print(len(X), "images from", len(photos), "photos; test", test.sum(), flush=True)
    assert len(photos) > 100
    tr, te = np.where(~test)[0], np.where(test)[0]
    def aug(im):
        if rng.random() < .5: im = im[:, ::-1]
        M = cv2.getRotationMatrix2D((72.5, 72.5), rng.uniform(-15, 15), rng.uniform(.8, 1.35) * EYE / 145)
        M[:, 2] += EYE / 2 - 72.5 + rng.uniform(-8, 8, 2)
        im = cv2.warpAffine(np.ascontiguousarray(im), M, (EYE, EYE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < .35:                                     # webcam-like loss of detail
            s = int(rng.integers(20, 60)); im = cv2.resize(cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA), (EYE, EYE))
        return np.clip(im * rng.uniform(.4, 1.3) + rng.uniform(-15, 15), 0, 255)
    net = build(True); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-2)
    steps = epochs * (len(tr) // 32); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for ep in range(epochs):
        net.train(); t = time.time(); tot = 0; perm = rng.permutation(tr)
        for b in range(len(tr) // 32):
            i = perm[b * 32:b * 32 + 32]
            loss = nn.functional.binary_cross_entropy_with_logits(net(to_tensor([aug(X[j]) for j in i]))[:, 0], torch.tensor(y[i]).float())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        print(f"epoch {ep+1} loss {tot/(b+1):.3f} {time.time()-t:.0f}s", flush=True)
    net.eval()
    with torch.inference_mode():
        p = torch.cat([net(to_tensor([cv2.resize(X[j], (EYE, EYE), interpolation=cv2.INTER_AREA) for j in te[k:k+64]]))[:, 0].sigmoid() for k in range(0, len(te), 64)]).numpy()
    print(f"EyeNet, unseen photos: accuracy {((p>.5)==y[te]).mean():.4f} AUC {roc_auc_score(y[te], p):.4f}\n", confusion_matrix(y[te], p > .5))
    torch.save(net.state_dict(), FILE)

if __name__ == "__main__":
    main()
