import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUT = "output_evaluasi"
y = np.load(os.path.join(OUT, "y_true.npy"))

names = ["final87", "xception_boost", "vgg16_boost", "inception"]
X = np.concatenate([np.load(os.path.join(OUT, f"proba_val_{n}.npy")) for n in names], axis=1)
print("Fitur stacking:", X.shape)

# CV untuk pilih model meta
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for C in [0.01, 0.1, 1.0, 10.0]:
    lr = LogisticRegression(C=C, max_iter=2000)
    scores = cross_val_score(lr, X, y, cv=cv, scoring="f1_weighted")
    print(f"C={C}: F1 CV = {scores.mean()*100:.2f}% +- {scores.std()*100:.2f}%")

# fit penuh + evaluasi in-sample
lr = LogisticRegression(C=1.0, max_iter=2000)
lr.fit(X, y)
y_pred = lr.predict(X)
acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred, average="weighted", zero_division=0)
rec = recall_score(y, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y, y_pred, average="weighted", zero_division=0)
print(f"\nSTACKING in-sample: Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1={f1*100:.2f}%")
print("(in-sample = optimistik, overfit pada 608 data; CV di atas lebih jujur)")
