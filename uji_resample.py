import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score

IMG_SIZE = 299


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

interp32 = tf.lite.Interpreter(model_path="model_fp32.tflite")
interp32.allocate_tensors()
inp32 = interp32.get_input_details()[0]
out32 = interp32.get_output_details()[0]

interp8 = tf.lite.Interpreter(model_path="model.tflite")
interp8.allocate_tensors()
inp8 = interp8.get_input_details()[0]
out8 = interp8.get_output_details()[0]

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    "dataset", target_size=(IMG_SIZE, IMG_SIZE), batch_size=16,
    class_mode="categorical", subset="validation", shuffle=False,
)
y_true = val_gen.classes
val_files = [os.path.abspath(fp) for fp in val_gen.filepaths]

resamples = {
    "NEAREST": Image.Resampling.NEAREST,
    "BILINEAR": Image.Resampling.BILINEAR,
    "BICUBIC": Image.Resampling.BICUBIC,
}

for rname, rval in resamples.items():
    batch = np.zeros((len(val_files), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for i, fp in enumerate(val_files):
        img = Image.open(fp).convert("RGB").resize((IMG_SIZE, IMG_SIZE), resample=rval)
        batch[i] = np.array(img, dtype=np.float32) / 255.0
    yk = np.argmax(keras_model.predict(batch, verbose=0), axis=1)
    y32 = np.zeros(len(val_files), dtype=int)
    y8 = np.zeros(len(val_files), dtype=int)
    for i in range(len(val_files)):
        x = batch[i:i + 1]
        interp32.set_tensor(inp32["index"], x); interp32.invoke()
        y32[i] = int(np.argmax(interp32.get_tensor(out32["index"])[0]))
        interp8.set_tensor(inp8["index"], x); interp8.invoke()
        y8[i] = int(np.argmax(interp8.get_tensor(out8["index"])[0]))
    print(f"{rname:<10} keras={accuracy_score(y_true,yk)*100:6.2f}%  "
          f"tflite_fp32={accuracy_score(y_true,y32)*100:6.2f}%  "
          f"tflite_int8={accuracy_score(y_true,y8)*100:6.2f}%")
