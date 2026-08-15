import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUT = "output_evaluasi"
MODELS = ["vgg16", "inception", "xception"]

probas = {}
for m in MODELS:
    p = os.path.join(OUT, f"proba_val_{m}.npy")
    if os.path.exists(p):
        probas[m] = np.load(p)

y_true = np.load(os.path.join(OUT, "y_true.npy"))

lines = []
def rep(name, y_pred, proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    lines.append(f"{name:<24} Acc={acc*100:6.2f}%  P={prec*100:6.2f}%  R={rec*100:6.2f}%  "
                 f"F1w={f1w*100:6.2f}%  F1m={f1m*100:6.2f}%")
    print(f"{name:<24} Acc={acc*100:6.2f}%  P={prec*100:6.2f}%  R={rec*100:6.2f}%  "
          f"F1w={f1w*100:6.2f}%  F1m={f1m*100:6.2f}%")

print("MODEL TUNGGAL:")
for m, pr in probas.items():
    rep(m.upper(), np.argmax(pr, axis=1))

print("\nENSEMBLE (rata-rata probabilitas):")
names = list(probas.keys())
if names:
    stack = np.mean([probas[m] for m in names], axis=0)
    rep("ENSEMBLE " + "+".join(n.upper() for n in names), np.argmax(stack, axis=1))
    if len(names) == 3:
        for drop in names:
            keep = [m for m in names if m != drop]
            sub = np.mean([probas[m] for m in keep], axis=0)
            rep("ENSEMBLE (tanpa " + drop.upper() + ")", np.argmax(sub, axis=1))

with open(os.path.join(OUT, "hasil_ensemble.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nTersimpan: output_evaluasi/hasil_ensemble.txt")
