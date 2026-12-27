"""Paper split versus unseen people, from the saved predictions."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from vision import ROOT
m = np.load(ROOT/"data/cache/meta.npz"); y, P = m["y"], m["person"]
def show(name, i, p):
    print(f"{name:28s} n={len(i)} accuracy {accuracy_score(y[i], p>.5):.4f} F1 {f1_score(y[i], p>.5):.4f} AUC {roc_auc_score(y[i], p):.4f}")
r = np.load(ROOT/"reports/pred_random.npz"); show("paper split (same people)", r["idx"], r["p"])
F = [np.load(ROOT/f"reports/pred_{k}.npz") for k in range(5)]
print("per fold:", [round(float(((f['p']>.5)==y[f['idx']]).mean()), 3) for f in F])
i, p = np.concatenate([f["idx"] for f in F]), np.concatenate([f["p"] for f in F]); assert len(set(i)) == len(y)
show("unseen people (60, 5-fold)", i, p)
s = np.zeros(len(y)); s[i] = p; pp = np.unique(P); rng = np.random.default_rng(0)
acc = np.array([((s[P == q] > .5) == y[P == q]).mean() for q in pp]); boot = [rng.choice(acc, len(acc)).mean() for _ in range(5000)]
print("mean per person %.3f, 95%% interval %.3f-%.3f" % (acc.mean(), *np.percentile(boot, [2.5, 97.5])))
v = [(s[(P == q) & (y == c)].mean() > .5) == c for q in pp for c in (0, 1) if ((P == q) & (y == c)).any()]; print("whole video correct %.3f of %d" % (np.mean(v), len(v)))
