import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support, classification_report,
)


def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return focal_loss_fn


MODEL_PATH = "MODEL_FINAL_ACC87.keras"
OUTPUT_DIR = "output_evaluasi"

model = tf.keras.models.load_model(MODEL_PATH, custom_objects={"focal_loss_fn": focal_loss()})
print(MODEL_PATH, "loaded OK")
print("Input:", model.input.shape)

if os.path.exists("model.tflite") and not os.path.exists("model_tflite_sebelumnya.tflite"):
    shutil.copyfile("model.tflite", "model_tflite_sebelumnya.tflite")
    print("model.tflite lama dicadangkan -> model_tflite_sebelumnya.tflite")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open("model.tflite", "wb") as f:
    f.write(tflite_model)
print(f"model.tflite baru dibuat ({len(tflite_model)/1024/1024:.1f} MB)")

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
class_names = list(val_gen.class_indices.keys())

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
print("MODEL FINAL (MODEL_FINAL_ACC87.keras)")
print("=" * 55)
print(f"  Accuracy   : {acc*100:.2f}%")
print(f"  Precision  : {prec*100:.2f}%")
print(f"  Recall     : {rec*100:.2f}%")
print(f"  F1 weighted: {f1w*100:.2f}%")
print(f"  F1 macro   : {f1m*100:.2f}%")
print(f"  n = {val_gen.samples}")
print("=" * 55)

per_cls = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(class_names))),
                                          zero_division=0)
lines = []
lines.append("HASIL FINAL MODEL_FINAL_ACC87.keras (608 validasi)")
lines.append(f"  Accuracy   : {acc*100:.2f}%")
lines.append(f"  Precision  : {prec*100:.2f}%")
lines.append(f"  Recall     : {rec*100:.2f}%")
lines.append(f"  F1 weighted: {f1w*100:.2f}%")
lines.append(f"  F1 macro   : {f1m*100:.2f}%")
lines.append("")
lines.append("METRIK PER KELAS:")
lines.append(f"{'Kelas':<12}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>10}")
for i, name in enumerate(class_names):
    lines.append(f"{name:<12}{per_cls[0][i]*100:>9.2f}%{per_cls[1][i]*100:>9.2f}%"
                 f"{per_cls[2][i]*100:>9.2f}%{int(per_cls[3][i]):>10}")

with open(os.path.join(OUTPUT_DIR, "hasil_evaluasi_final87.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Tersimpan: output_evaluasi/hasil_evaluasi_final87.txt")
