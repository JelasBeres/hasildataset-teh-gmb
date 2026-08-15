import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support,
)

IMG_SIZE = 299
OUTPUT_DIR = "output_evaluasi"

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    "dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=16,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)
class_names = list(val_gen.class_indices.keys())
y_true = val_gen.classes
val_files = [os.path.abspath(fp) for fp in val_gen.filepaths]
print(f"Set validasi keras: {len(val_files)} file (digunakan saat training)")


def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return focal_loss_fn


keras_model = tf.keras.models.load_model(
    "MODEL_FINAL_ACC87.keras", custom_objects={"focal_loss_fn": focal_loss()}
)

val_gen.reset()
y_proba_keras = keras_model.predict(val_gen, verbose=0)
y_pred_keras = np.argmax(y_proba_keras, axis=1)
acc_k = accuracy_score(y_true, y_pred_keras)
print(f"Keras model (referensi)  : Acc={acc_k*100:.2f}%")

interp = tf.lite.Interpreter(model_path="model.tflite")
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
print(f"TFLite input: {inp['shape']} {inp['dtype']} | output: {out['shape']} {out['dtype']}")

y_pred_tf = np.zeros(len(val_files), dtype=int)
y_proba_tf = np.zeros((len(val_files), len(class_names)), dtype=np.float32)
for i, fp in enumerate(val_files):
    img = Image.open(fp).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    if inp["dtype"] == np.uint8:
        arr = np.array(img, dtype=np.uint8)
    else:
        arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    interp.set_tensor(inp["index"], arr)
    interp.invoke()
    proba = interp.get_tensor(out["index"])[0]
    y_proba_tf[i] = proba
    y_pred_tf[i] = int(np.argmax(proba))

acc_t = accuracy_score(y_true, y_pred_tf)
prec_t = precision_score(y_true, y_pred_tf, average="weighted", zero_division=0)
rec_t = recall_score(y_true, y_pred_tf, average="weighted", zero_division=0)
f1w_t = f1_score(y_true, y_pred_tf, average="weighted", zero_division=0)
f1m_t = f1_score(y_true, y_pred_tf, average="macro", zero_division=0)

agree = np.mean(y_pred_keras == y_pred_tf)
print("\n" + "=" * 55)
print("MODEL.TFLITE pada set validasi keras yang SAMA")
print("=" * 55)
print(f"  Accuracy   : {acc_t*100:.2f}%")
print(f"  Precision  : {prec_t*100:.2f}%")
print(f"  Recall     : {rec_t*100:.2f}%")
print(f"  F1 weighted: {f1w_t*100:.2f}%")
print(f"  F1 macro   : {f1m_t*100:.2f}%")
print(f"  n = {len(val_files)}")
print(f"  Kesesuaian prediksi keras vs tflite: {agree*100:.1f}%")
print("=" * 55)

per_cls = precision_recall_fscore_support(y_true, y_pred_tf,
                                          labels=list(range(len(class_names))), zero_division=0)
lines = []
lines.append("HASIL MODEL.TFLITE pada set validasi SAMA dengan training (608)")
lines.append(f"  Accuracy   : {acc_t*100:.2f}%")
lines.append(f"  Precision  : {prec_t*100:.2f}%")
lines.append(f"  Recall     : {rec_t*100:.2f}%")
lines.append(f"  F1 weighted: {f1w_t*100:.2f}%")
lines.append(f"  F1 macro   : {f1m_t*100:.2f}%")
lines.append(f"  Kesamaan prediksi vs keras: {agree*100:.1f}%")
lines.append("")
lines.append(f"{'Kelas':<12}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>10}")
for i, name in enumerate(class_names):
    lines.append(f"{name:<12}{per_cls[0][i]*100:>9.2f}%{per_cls[1][i]*100:>9.2f}%"
                 f"{per_cls[2][i]*100:>9.2f}%{int(per_cls[3][i]):>10}")
with open(os.path.join(OUTPUT_DIR, "hasil_evaluasi_tflite_sama_split.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Tersimpan: output_evaluasi/hasil_evaluasi_tflite_sama_split.txt")
