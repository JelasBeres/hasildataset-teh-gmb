import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

tag = sys.argv[1]
size = int(sys.argv[2]) if len(sys.argv) > 2 else 299
path = sys.argv[3] if len(sys.argv) > 3 else "dataset_sampel"

model = tf.keras.models.load_model(f"output_evaluasi/best_{tag}.keras")
print("Model dimuat:", f"output_evaluasi/best_{tag}.keras")

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    path,
    target_size=(size, size),
    batch_size=16,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)
labels = sorted(val_gen.class_indices, key=val_gen.class_indices.get)
print("Labels:", labels)
print("Validasi:", val_gen.samples)

val_gen.reset()
proba = model.predict(val_gen, verbose=1)
y_true = val_gen.classes
y_pred = np.argmax(proba, axis=1)

n = len(labels)
cm = np.zeros((n, n), dtype=int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

precisions = np.zeros(n)
recalls = np.zeros(n)
f1s = np.zeros(n)
for i in range(n):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    precisions[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recalls[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1s[i] = 2 * precisions[i] * recalls[i] / (precisions[i] + recalls[i]) if (precisions[i] + recalls[i]) > 0 else 0.0

accuracy = cm.trace() / cm.sum()
supports = cm.sum(axis=1).astype(float)
weighted_p = (precisions * supports).sum() / supports.sum()
weighted_r = (recalls * supports).sum() / supports.sum()
weighted_f1 = (f1s * supports).sum() / supports.sum()

print("\n" + "=" * 50)
print(f"EVALUASI CHECKPOINT {tag.upper()}")
print(f"  Accuracy        : {accuracy*100:.2f}%")
print(f"  Precision (wgt) : {weighted_p*100:.2f}%")
print(f"  Recall (wgt)    : {weighted_r*100:.2f}%")
print(f"  F1-Score (wgt)  : {weighted_f1*100:.2f}%")
print("=" * 50)
