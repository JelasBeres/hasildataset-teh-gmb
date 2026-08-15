import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
)

OUT = "output_evaluasi"
SIZES = {"vgg16": 224, "inception": 299, "xception": 299}


def focal_loss(gamma=2.0, alpha=0.25):
    def fl(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        at = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return K.mean(at * K.pow(1.0 - pt, gamma) * ce)
    return fl


datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    "dataset", target_size=(299, 299), batch_size=16,
    class_mode="categorical", subset="validation", shuffle=False,
)
y_true = val_gen.classes
val_files = [os.path.abspath(fp) for fp in val_gen.filepaths]

jobs = [
    ("VGG16", "output_evaluasi/best_vgg16_full.keras", 224, "model_vgg16.tflite"),
    ("GoogLeNet/InceptionV3", "output_evaluasi/best_inception_full.keras", 299, "model_inception.tflite"),
    ("Xception (komparasi)", "output_evaluasi/best_xception_full.keras", 299, "model_xception_komparasi.tflite"),
    ("Xception (terbaik)", "MODEL_FINAL_ACC87.keras", 299, "model.tflite"),
]

results = []
for name, src, size, tflite_path in jobs:
    print(f"\n=== {name} ({src}) -> {tflite_path} ===", flush=True)
    model = tf.keras.models.load_model(
        src, custom_objects={"fl": focal_loss(), "focal_loss_fn": focal_loss()}
    )
    # gunakan tflite yang sudah ada untuk model terbaik
    if os.path.exists(tflite_path):
        tfl_model = tflite_path
        print("Pakai tflite yang sudah ada:", tflite_path)
    else:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        buf = converter.convert()
        with open(tflite_path, "wb") as f:
            f.write(buf)
        tfl_model = tflite_path
        print(f"Konversi selesai ({len(buf)/1024/1024:.1f} MB)")

    interp = tf.lite.Interpreter(model_path=tfl_model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    y_pred = np.zeros(len(val_files), dtype=int)
    t_infer = time.time()
    for i, fp in enumerate(val_files):
        img = Image.open(fp).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
        if inp["dtype"] == np.uint8:
            arr = np.array(img, dtype=np.uint8)
        else:
            arr = np.array(img, dtype=np.float32) / 255.0
        interp.set_tensor(inp["index"], np.expand_dims(arr, 0))
        interp.invoke()
        y_pred[i] = int(np.argmax(interp.get_tensor(out["index"])[0]))
    infer_s = (time.time() - t_infer) / len(val_files) * 1000  # ms per gambar

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    fsize = os.path.getsize(tfl_model) / 1024 / 1024
    print(f"{name}: Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% "
          f"F1w={f1w*100:.2f}% | size={fsize:.1f}MB | infer={infer_s:.1f}ms/img")
    results.append({
        "name": name, "acc": acc, "prec": prec, "rec": rec, "f1": f1w,
        "size": fsize, "infer": infer_s, "input": f"{size}x{size}",
    })

lines = ["TABEL PERBANDINGAN MODEL TFLITE (ANDROID) - 608 validasi, resize NEAREST", ""]
lines.append(f"{'Model':<22}{'Input':>10}{'Acc':>9}{'Prec':>9}{'Recall':>9}{'F1':>9}{'Ukuran':>9}{'Infer/Img':>12}")
for r in results:
    lines.append(f"{r['name']:<22}{r['input']:>10}{r['acc']*100:>8.2f}%"
                 f"{r['prec']*100:>8.2f}%{r['rec']*100:>8.2f}%{r['f1']*100:>8.2f}%"
                 f"{r['size']:>8.1f}MB{r['infer']:>10.1f}ms")
with open(os.path.join(OUT, "hasil_tflite_komparasi.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
print("\nTersimpan: output_evaluasi/hasil_tflite_komparasi.txt")
