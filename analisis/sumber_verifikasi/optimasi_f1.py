import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUT = "output_evaluasi"

proba = {}
for name in ["final87", "xception", "xception_boost", "vgg16", "vgg16_boost", "inception"]:
    p = np.load(os.path.join(OUT, f"proba_val_{name}.npy"))
    proba[name] = p / p.sum(axis=1, keepdims=True)

y_true = np.load(os.path.join(OUT, "y_true.npy"))
n = len(y_true)

def metrics(y, prob):
    y_pred = np.argmax(prob, axis=1)
    return {
        "acc": accuracy_score(y, y_pred),
        "f1w": f1_score(y, y_pred, average="weighted", zero_division=0),
        "p": precision_score(y, y_pred, average="weighted", zero_division=0),
        "r": recall_score(y, y_pred, average="weighted", zero_division=0),
    }

print("=== 1. Rata-rata sederhana semua kombinasi subset ===")
names = list(proba.keys())
best = {"f1w": -1}
for mask in range(1, 1 << len(names)):
    sel = [names[i] for i in range(len(names)) if mask >> i & 1]
    avg = np.mean([proba[s] for s in sel], axis=0)
    m = metrics(y_true, avg)
    if m["f1w"] > best["f1w"]:
        best = {"f1w": m["f1w"], "sel": sel, "m": m}
print(f"Best subset: {best['sel']} -> Acc={best['m']['acc']*100:.2f}% "
      f"P={best['m']['p']*100:.2f}% R={best['m']['r']*100:.2f}% F1w={best['m']['f1w']*100:.2f}%")

print("\n=== 2. Optimasi bobot ensemble (random search, maximize F1w) ===")
sel = best["sel"]
P = np.stack([proba[s] for s in sel], axis=0)  # (k, n, 12)
rng = np.random.default_rng(42)
bestW = None
bestF1w = -1
bestM = None
for it in range(30000):
    w = rng.dirichlet(np.ones(len(sel)))
    avg = np.tensordot(w, P, axes=(0, 0))
    m = metrics(y_true, avg)
    if m["f1w"] > bestF1w:
        bestF1w = m["f1w"]
        bestW = w
        bestM = m
        if it % 5000 == 0:
            print(f"  iter {it}: F1w={m['f1w']*100:.2f}% w={np.round(w,3)}")
print(f"Best bobot {sel}: w={np.round(bestW,3)} -> Acc={bestM['acc']*100:.2f}% "
      f"P={bestM['p']*100:.2f}% R={bestM['r']*100:.2f}% F1w={bestM['f1w']*100:.2f}%")

print("\n=== 3. Optimasi bobot + threshold per kelas (maximize F1w) ===")
avg = np.tensordot(bestW, P, axes=(0, 0))
bestT = None
bestF1 = -1
bestMT = None
for it in range(30000):
    t = rng.uniform(0.05, 1.5, size=12)
    scaled = avg / t
    yp = np.argmax(scaled, axis=1)
    f1 = f1_score(y_true, yp, average="weighted", zero_division=0)
    if f1 > bestF1:
        bestF1 = f1
        bestT = t
        acc = accuracy_score(y_true, yp)
        p = precision_score(y_true, yp, average="weighted", zero_division=0)
        r = recall_score(y_true, yp, average="weighted", zero_division=0)
        bestMT = {"acc": acc, "p": p, "r": r, "f1w": f1}
print(f"Best thresholds: {np.round(bestT,2)} -> Acc={bestMT['acc']*100:.2f}% "
      f"P={bestMT['p']*100:.2f}% R={bestMT['r']*100:.2f}% F1w={bestMT['f1w']*100:.2f}%")

print("\n=== Baseline ensemble 2 Xception (final87+boost, rata-rata) ===")
m0 = metrics(y_true, np.mean([proba["final87"], proba["xception_boost"]], axis=0))
print(f"Acc={m0['acc']*100:.2f}% P={m0['p']*100:.2f}% R={m0['r']*100:.2f}% F1w={m0['f1w']*100:.2f}%")
