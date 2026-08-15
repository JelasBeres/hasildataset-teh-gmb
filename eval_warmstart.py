import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def focal_loss(gamma=2.0, alpha=0.5):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return focal_loss_fn


model = tf.keras.models.load_model(
    "output_evaluasi/best_warmstart.keras",
    custom_objects={"focal_loss_fn": focal_loss()},
)
print("best_warmstart.keras loaded OK")
print("Input:", model.input.shape)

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
proba = model.predict(val_gen, verbose=1)
y_pred = np.argmax(proba, axis=1)
y_true = val_gen.classes

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("\n" + "=" * 55)
print("best_warmstart.keras (2 epoch warm-start)")
print("=" * 55)
print(f"  Accuracy   : {acc*100:.2f}%")
print(f"  Precision  : {prec*100:.2f}%")
print(f"  Recall     : {rec*100:.2f}%")
print(f"  F1 weighted: {f1w*100:.2f}%")
print(f"  F1 macro   : {f1m*100:.2f}%")
print(f"  n = {val_gen.samples}")
print("=" * 55)

with open("output_evaluasi/hasil_evaluasi_warmstart.txt", "w", encoding="utf-8") as f:
    f.write("HASIL WARM-START (uji 2 epoch, dari MODEL_FINAL_ACC87)\n")
    f.write(f"  Accuracy   : {acc*100:.2f}%\n")
    f.write(f"  Precision  : {prec*100:.2f}%\n")
    f.write(f"  Recall     : {rec*100:.2f}%\n")
    f.write(f"  F1 weighted: {f1w*100:.2f}%\n")
    f.write(f"  F1 macro   : {f1m*100:.2f}%\n")
print("Tersimpan: output_evaluasi/hasil_evaluasi_warmstart.txt")
