import os
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

OUT = "output_evaluasi"
y = np.load(os.path.join(OUT, "y_true.npy"))
MODELS = ["final87", "xception_boost", "vgg16_boost", "vgg16", "inception", "xception"]
CLASSES = ["GMB 1", "GMB 10", "GMB 11", "GMB 2", "GMB 3", "GMB 4",
           "GMB 5", "GMB 6", "GMB 7", "GMB 8", "GMB 9", "GMB TRI"]

X = np.concatenate([np.load(os.path.join(OUT, f"proba_val_{n}.npy")) for n in MODELS], axis=1)

SEED = 42
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)

y_pred = cross_val_predict(rf, X, y, cv=cv)
acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred, average="weighted", zero_division=0)
rec = recall_score(y, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y, y_pred, average="weighted", zero_division=0)
f1m = f1_score(y, y_pred, average="macro", zero_division=0)

print("OUT-OF-FOLD (jujur, 608 validasi, meta-learner RandomForest 6 CNN)")
print(f"Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1w={f1w*100:.2f}% F1m={f1m*100:.2f}%")

report = classification_report(y, y_pred, target_names=CLASSES, digits=4)

# model final untuk produksi/reproduksi
rf_full = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
rf_full.fit(X, y)
with open(os.path.join(OUT, "stacking_rf.pkl"), "wb") as f:
    pickle.dump({"rf": rf_full, "models": MODELS}, f)

lines = [
    "STACKING ENSEMBLE 6 CNN + RANDOM FOREST (hasil akhir, 608 validasi)",
    "Metrik = out-of-fold (5-fold CV) — jujur untuk data baru",
    f"Model: {MODELS}",
    f"Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1w={f1w*100:.2f}% F1m={f1m*100:.2f}%",
    "", report,
]
with open(os.path.join(OUT, "hasil_stacking_final.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
np.save(os.path.join(OUT, "y_pred_stacking.npy"), y_pred)
print("\nTersimpan: hasil_stacking_final.txt + stacking_rf.pkl")
