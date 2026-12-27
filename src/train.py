"""Train SHIELD. --fold 0..4: unseen people; random: the paper's split; final: everyone."""
import argparse, time
import cv2, numpy as np, torch
from torch import nn
from vision import ROOT, clahe
from model import TwoStreamSHIELD, MEAN, STD

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True); ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--max-batches", type=int)
a = ap.parse_args()
torch.set_num_threads(a.threads); cv2.setNumThreads(1); torch.manual_seed(42)
rng = np.random.default_rng(42)
C = ROOT / "data" / "cache"
m = np.load(C / "meta.npz"); y, person, split = m["y"], m["person"], m["split"]
face, eyes = np.load(C / "face.npy", mmap_mode="r"), np.load(C / "eyes.npy", mmap_mode="r")
people = np.random.default_rng(0).permutation(np.unique(person))
if a.fold == "random": tr, te = np.where(split == "train")[0], np.where(split == "test")[0]
elif a.fold == "final": tr, te = np.arange(len(y)), np.array([], int)
else:
    held = np.isin(person, people[int(a.fold)::5]); tr, te = np.where(~held)[0], np.where(held)[0]
    assert not set(person[tr]) & set(person[te])

def augment(x):
    if rng.random() < .5:   # light changes come BEFORE CLAHE, so dim cabins are seen in training
        x = np.clip(255 * (x / 255.) ** rng.uniform(.6, 1.7) * rng.uniform(.3, 1.2), 0, 255).astype(np.uint8)
    x = clahe(x)
    M = cv2.getRotationMatrix2D((112, 112), rng.uniform(-10, 10), rng.uniform(.95, 1.15))
    return cv2.warpAffine(x, M, (224, 224), borderMode=cv2.BORDER_REFLECT)

mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))
def tensor(xs): return ((torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 255 - mean) / std).contiguous(memory_format=torch.channels_last)
def batch(idx, train):
    f, e = [], []
    for i in idx:
        A, B = face[i], eyes[i]
        if train:
            if rng.random() < .5: A, B = A[:, ::-1], B[:, ::-1]
            A, B = augment(np.ascontiguousarray(A)), augment(np.ascontiguousarray(B))
        else: A, B = clahe(np.ascontiguousarray(A)), clahe(np.ascontiguousarray(B))
        f.append(A); e.append(B)
    return tensor(f), tensor(e)

net = TwoStreamSHIELD().to(memory_format=torch.channels_last)
frozen = [net.face_features[:4], net.eye_features[:4]]   # generic edge/texture layers: big CPU saving
for q in frozen: q.requires_grad_(False)
opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], 1e-4, weight_decay=1e-2)
lossf = nn.CrossEntropyLoss(label_smoothing=.05)
for ep in range(a.epochs):
    net.train(); [q.eval() for q in frozen]; t = time.time(); tot = n = 0
    perm = rng.permutation(tr)[:len(tr) // 2]   # ~58 near-identical frames per video, so half per epoch
    for b in range(0, len(perm) - 31, 32):
        if a.max_batches and b // 32 >= a.max_batches: break
        idx = perm[b:b + 32]
        loss = lossf(net(*batch(idx, True)), torch.from_numpy(y[idx]).long())
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); n += 1
    print(f"[{a.fold}] epoch {ep+1} loss {tot/n:.3f} {time.time()-t:.0f}s ({(time.time()-t)/n:.2f}s/batch)", flush=True)
if a.max_batches: raise SystemExit
torch.save(net.state_dict(), ROOT / "models" / f"shield_{a.fold}.pth")
if len(te):
    net.eval(); p = []
    with torch.inference_mode():
        for b in range(0, len(te), 64): p.append(net(*batch(te[b:b + 64], False)).softmax(1)[:, 1].numpy())
    p = np.concatenate(p); np.savez(ROOT / "reports" / f"pred_{a.fold}.npz", idx=te, p=p)
    print(f"[{a.fold}] TEST accuracy {((p > .5) == y[te]).mean():.4f}", flush=True)
