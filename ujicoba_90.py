import os
import itertools

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUT = "output_evaluasi"
y_true = np.load(os.path.join(OUT, "y_true.npy"))
NC = 12

probas = {}
for name in ["final87", "xception_boost", "vgg16_boost", "vgg16", "inception", "xception"]:
    p = os.path.join(OUT, f"proba_val_{name}.npy")
    if os.path.exists(p):
        probas[name] = np.load(p)
        print(f"{name}: shape={probas[name].shape}")

names = list(probas.keys())
print(f"\nModel tersedia: {names}\n")

def metrics(proba):
    y_pred = np.argmax(proba, axis=1)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return acc, prec, rec, f1

# 1) semua kombinasi 2 & 3 model, rata-rata + bobot proporsional F1 tunggal
best = None
for r in range(2, len(names) + 1):
    for combo in itertools.combinations(names, r):
        p = np.mean([probas[n] for n in combo], axis=0)
        m = metrics(p)
        # bobot berdasarkan akurasi tunggal
        w = np.average([probas[n] for n in combo], axis=0,
                       weights=[acc[0] for acc in [metrics(probas[n]) for n in combo]])
        mw = metrics(w)
        for tag, mm in [("avg", m), ("w", mw)]:
            if best is None or mm[3] > best[0][3]:
                best = (mm, combo, tag)

print("=== KOMBINASI TERBAIK (by F1 weighted) ===")
mm, combo, tag = best
print(f"{combo} ({tag}): Acc={mm[0]*100:.2f}% P={mm[1]*100:.2f}% R={mm[2]*100:.2f}% F1={mm[3]*100:.2f}%")

# 2) tuning threshold per kelas pada ensemble terbaik
prob = np.mean([probas[n] for n in combo], axis=0)
best_f1 = mm[3]
best_th = None
for alpha in [0.5, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1]:
    th = prob * alpha
    y_pred = np.argmax(th, axis=1)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_th = alpha
if best_th:
    print(f"Setelah scale proba x{best_th}: F1={best_f1*100:.2f}%")

# 3) cek: gabung final87+xception_boost+tambahan vgg16_boost
print("\n=== SEMUA KOMBINASI PENTING ===")
for combo in [["final87", "xception_boost"], ["final87", "xception_boost", "vgg16_boost"],
              ["final87", "xception_boost", "vgg16"], ["final87", "xception_boost", "inception"]]:
    p = np.mean([probas[n] for n in combo], axis=0)
    m = metrics(p)
    print(f"{combo}: Acc={m[0]*100:.2f}% P={m[1]*100:.2f}% R={m[2]*100:.2f}% F1={m[3]*100:.2f}%")

# 4) argmax dengan prior kelas (naikkan proba kelas minoritas tersulit)
print("\n=== PRIOR KELAS (bobot kelas tersulit GMB4/GMB7/GMB10) ===")
prob = np.mean([probas[n] for n in ["final87", "xception_boost"]], axis=0)
for mult in [1.0, 1.05, 1.1, 1.2]:
    pp = prob.copy()
    for c in [3, 6, 9]:  # GMB4, GMB7, GMB10
        pp[:, c] *= mult
    m = metrics(pp)
    print(f"mult {mult}: Acc={m[0]*100:.2f}% F1={m[3]*100:.2f}%")
