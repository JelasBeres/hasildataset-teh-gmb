import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score

IMG_SIZE = 299
OUTPUT_DIR = "output_evaluasi"


def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return focal_loss_fn


model = tf.keras.models.load_model(
    "MODEL_FINAL_ACC87.keras", custom_objects={"focal_loss_fn": focal_loss()}
)
print("Model dimuat OK")

variants = {}
variants["model_fp32.tflite"] = dict(opt=[])
variants["model_fp16.tflite"] = dict(opt=[tf.lite.Optimize.DEFAULT],
                                     fp16=[tf.lite.Optimize.DEFAULT, tf.lite.Optimize.DEFAULT])
for name, cfg in variants.items():
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if cfg["opt"]:
        converter.optimizations = cfg["opt"]
    if "fp16" in cfg:
        converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()
    with open(name, "wb") as f:
        f.write(tflite_model)
    print(f"{name}: {len(tflite_model)/1024/1024:.1f} MB")

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    "dataset", target_size=(IMG_SIZE, IMG_SIZE), batch_size=16,
    class_mode="categorical", subset="validation", shuffle=False,
)
y_true = val_gen.classes
val_files = [os.path.abspath(fp) for fp in val_gen.filepaths]

print("\nEvaluasi tiap varian pada 608 val (set yang sama):")
for name in variants:
    interp = tf.lite.Interpreter(model_path=name)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    y_pred = np.zeros(len(val_files), dtype=int)
    for i, fp in enumerate(val_files):
        img = Image.open(fp).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        if inp["dtype"] == np.uint8:
            arr = np.array(img, dtype=np.uint8)
        else:
            arr = np.array(img, dtype=np.float32) / 255.0
        interp.set_tensor(inp["index"], np.expand_dims(arr, 0))
        interp.invoke()
        y_pred[i] = int(np.argmax(interp.get_tensor(out["index"])[0]))
    acc = accuracy_score(y_true, y_pred)
    print(f"  {name:<22} Acc={acc*100:.2f}%")

print("\nSelesai. File fp32/fp16 tersimpan di folder root.")
