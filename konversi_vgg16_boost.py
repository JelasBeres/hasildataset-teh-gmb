import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUT = "output_evaluasi"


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

print("Muat & konversi best_vgg16_boost.keras -> model_vgg16_boost.tflite ...", flush=True)
model = tf.keras.models.load_model(
    os.path.join(OUT, "best_vgg16_boost.keras"),
    custom_objects={"fl": focal_loss(), "focal_loss_fn": focal_loss()},
)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
buf = converter.convert()
with open("model_vgg16_boost.tflite", "wb") as f:
    f.write(buf)
print(f"Konversi selesai ({len(buf)/1024/1024:.1f} MB)", flush=True)

size = 224
interp = tf.lite.Interpreter(model_path="model_vgg16_boost.tflite")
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
infer_s = (time.time() - t_infer) / len(val_files) * 1000

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
print(f"VGG16 BOOST tflite: Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% "
      f"F1w={f1w*100:.2f}% | size={os.path.getsize('model_vgg16_boost.tflite')/1024/1024:.1f}MB "
      f"| infer={infer_s:.1f}ms/img")
