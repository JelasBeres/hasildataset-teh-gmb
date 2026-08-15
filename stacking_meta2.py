import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

OUT = "output_evaluasi"
y = np.load(os.path.join(OUT, "y_true.npy"))

all_names = ["final87", "xception_boost", "vgg16_boost", "vgg16", "inception", "xception"]
allp = [np.load(os.path.join(OUT, f"proba_val_{n}.npy")) for n in all_names]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for subset in [["final87", "xception_boost", "vgg16_boost", "inception"],
               ["final87", "xception_boost", "vgg16_boost", "inception", "vgg16", "xception"],
               ["final87", "xception_boost"]]:
    idx = [all_names.index(n) for n in subset]
    X = np.concatenate([allp[i] for i in idx], axis=1)
    Xs = StandardScaler().fit_transform(X)
    print(f"\n=== Subset {subset} (fitur {X.shape[1]}) ===")
    for C in [0.5, 1.0, 2.0]:
        lr = LogisticRegression(C=C, max_iter=3000)
        s = cross_val_score(lr, X, y, cv=cv, scoring="f1_weighted")
        print(f"LogReg C={C}: CV F1 = {s.mean()*100:.2f}% +- {s.std()*100:.2f}%")
    lr_s = LogisticRegression(C=1.0, max_iter=3000)
    s = cross_val_score(lr_s, Xs, y, cv=cv, scoring="f1_weighted")
    print(f"LogReg scaled C=1: CV F1 = {s.mean()*100:.2f}% +- {s.std()*100:.2f}%")
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    s = cross_val_score(rf, X, y, cv=cv, scoring="f1_weighted")
    print(f"RandomForest: CV F1 = {s.mean()*100:.2f}% +- {s.std()*100:.2f}%")
    gb = GradientBoostingClassifier(random_state=42)
    s = cross_val_score(gb, X, y, cv=cv, scoring="f1_weighted")
    print(f"GradBoost: CV F1 = {s.mean()*100:.2f}% +- {s.std()*100:.2f}%")

# fit penuh 4-model LogReg C=1 + simpan proba stacking
X = np.concatenate([np.load(os.path.join(OUT, f"proba_val_{n}.npy")) for n in
                    ["final87", "xception_boost", "vgg16_boost", "inception"]], axis=1)
lr = LogisticRegression(C=1.0, max_iter=3000)
lr.fit(X, y)
y_pred = lr.predict(X)
acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred, average="weighted", zero_division=0)
rec = recall_score(y, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y, y_pred, average="weighted", zero_division=0)
print(f"\n=== STACKING FINAL (in-sample, 4 model) ===")
print(f"Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1={f1*100:.2f}%")

import sklearn
np.save(os.path.join(OUT, "stacking_prob.npy"), lr.predict_proba(X))
