"""Unseen-person accuracy of landmark features, with and without a personal baseline."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from vision import ROOT
m = np.load(ROOT/"data/cache/meta.npz"); X, y, P, fr = m["feat"], m["y"], m["person"], m["frame"]
people = np.random.default_rng(0).permutation(np.unique(P))
cal = (y == 0) & (fr < 15)          # these alert frames act as calibration and are never scored
Xc = X.copy()
for p in people:
    if (cal & (P == p)).sum(): Xc[P == p] -= np.median(X[cal & (P == p)], 0)
for name, D in (("absolute", X), ("calibrated", Xc)):
    for cname, mk in (("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                      ("forest", lambda: RandomForestClassifier(200, min_samples_leaf=20, n_jobs=2, random_state=0))):
        s = np.zeros(len(y))
        for k in range(5):
            te = np.isin(P, people[k::5]); s[te] = mk().fit(D[~te & ~cal], y[~te & ~cal]).predict_proba(D[te])[:, 1]
        e = ~cal; v = [(s[e & (P == p) & (y == c)].mean() > .5) == c for p in people for c in (0, 1) if (e & (P == p) & (y == c)).any()]
        print(f"{name:10s} {cname}: frame acc {accuracy_score(y[e], s[e] > .5):.3f} AUC {roc_auc_score(y[e], s[e]):.3f} | whole-video acc {np.mean(v):.3f}")
