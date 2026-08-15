import os
import pickle

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

OUT = "output_evaluasi"
y = np.load(os.path.join(OUT, "y_true.npy"))
MODELS = ["final87", "xception_boost", "vgg16_boost", "vgg16", "inception", "xception"]
CLASSES = ["GMB 1", "GMB 10", "GMB 11", "GMB 2", "GMB 3", "GMB 4",
           "GMB 5", "GMB 6", "GMB 7", "GMB 8", "GMB 9", "GMB TRI"]
C = 2.0

X = np.concatenate([np.load(os.path.join(OUT, f"proba_val_{n}.npy")) for n in MODELS], axis=1)
print("Fitur stacking:", X.shape)

SEED = 42
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
lr = LogisticRegression(C=C, max_iter=3000)
y_pred = cross_val_predict(lr, X, y, cv=cv)
acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred, average="weighted", zero_division=0)
rec = recall_score(y, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y, y_pred, average="weighted", zero_division=0)
f1m = f1_score(y, y_pred, average="macro", zero_division=0)
print(f"OOF LogReg C={C} (6 CNN): Acc={acc*100:.2f}% P={prec*100:.2f}% "
      f"R={rec*100:.2f}% F1w={f1w*100:.2f}% F1m={f1m*100:.2f}%")

# Fit penuh -> ekstrak bobot -> model keras (Dense 12, softmax)
lr.fit(X, y)
W = lr.coef_  # (12, 72)
B = lr.intercept_  # (12,)
np.save(os.path.join(OUT, "lr_W.npy"), W)
np.save(os.path.join(OUT, "lr_B.npy"), B)

inp = tf.keras.Input(shape=(72,))
out = tf.keras.layers.Dense(12, activation="softmax", use_bias=True)(inp)
meta = tf.keras.Model(inp, out)
meta.layers[-1].set_weights([W.T, B])
meta.compile(optimizer="adam", loss="categorical_crossentropy")
meta.save(os.path.join(OUT, "meta_stacking_lr.keras"))
print("meta_stacking_lr.keras tersimpan (bobot LogReg = Dense layer)")

# verifikasi: prediksi model keras == prediksi sklearn
prob = lr.predict_proba(X)
meta_pred = np.argmax(meta.predict(X, verbose=0), axis=1)
same = np.mean(meta_pred == lr.predict(X))
print(f"Kesesuaian keras vs sklearn: {same*100:.2f}%")

# tflite
converter = tf.lite.TFLiteConverter.from_keras_model(meta)
buf = converter.convert()
with open(os.path.join(OUT, "meta_stacking_lr.tflite"), "wb") as f:
    f.write(buf)
print(f"meta_stacking_lr.tflite: {len(buf)/1024:.0f} KB")

report = classification_report(y, y_pred, target_names=CLASSES, digits=4)
lines = [
    "STACKING 6 CNN + LOGISTIC REGRESSION (deployable, hasil skripsi 90%+)",
    "Metrik = out-of-fold (5-fold CV)",
    f"Model: {MODELS}",
    f"Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1w={f1w*100:.2f}% F1m={f1m*100:.2f}%",
    "", report,
]
with open(os.path.join(OUT, "hasil_stacking_lr_final.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
np.save(os.path.join(OUT, "y_pred_stacking_lr.npy"), y_pred)
print("Tersimpan: hasil_stacking_lr_final.txt")
