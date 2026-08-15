import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

files = ["best_model_final.keras", "MODEL_FINAL_ACC87.keras", "best_model.keras"]
results = {}

for f in files:
    if not os.path.exists(f):
        print(f"{f}: FILE TIDAK ADA")
        continue
    try:
        model = tf.keras.models.load_model(f)
    except Exception as e:
        print(f"{f}: GAGAL LOAD ({e})")
        continue

    size = int(model.input.shape[1])
    datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
    val_gen = datagen.flow_from_directory(
        "dataset",
        target_size=(size, size),
        batch_size=16,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    val_gen.reset()
    proba = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(proba, axis=1)
    y_true = val_gen.classes

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    results[f] = (acc, prec, rec, f1w, val_gen.samples)
    print(f"{f}: n={val_gen.samples} | Acc={acc*100:.2f}% | P={prec*100:.2f}% | R={rec*100:.2f}% | F1={f1w*100:.2f}%")
    del model

print("\n=== RINGKASAN ===")
for k, v in results.items():
    print(f"{k}: Acc={v[0]*100:.2f}% F1={v[3]*100:.2f}% (n={v[4]})")
