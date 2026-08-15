import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator

OUT = "output_evaluasi"


def focal_loss(gamma=2.0, alpha=0.25):
    def fl(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        at = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return K.mean(at * K.pow(1.0 - pt, gamma) * ce)
    return fl


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# (nama, path, input_size)
MODELS = [
    ("final87", "MODEL_FINAL_ACC87.keras", 299),
    ("xception_boost", os.path.join(OUT, "best_xception_boost.keras"), 299),
    ("vgg16_boost", os.path.join(OUT, "best_vgg16_boost.keras"), 224),
    ("vgg16", os.path.join(OUT, "best_vgg16_full.keras"), 224),
    ("inception", os.path.join(OUT, "best_inception_full.keras"), 299),
    ("xception", os.path.join(OUT, "best_xception_full.keras"), 299),
]

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
tr = datagen.flow_from_directory("dataset", target_size=(299, 299), batch_size=16,
                                 class_mode="categorical", subset="training", shuffle=False)
va = datagen.flow_from_directory("dataset", target_size=(299, 299), batch_size=16,
                                 class_mode="categorical", subset="validation", shuffle=False)

train_files = [os.path.abspath(fp) for fp in tr.filepaths]
val_files = [os.path.abspath(fp) for fp in va.filepaths]
print("train:", len(train_files), "val:", len(val_files))


def predict_files(files, size):
    imgs = []
    for fp in files:
        img = Image.open(fp).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
        imgs.append(np.array(img, dtype=np.float32) / 255.0)
    return np.stack(imgs)


teacher_train = np.zeros((len(train_files), 12), dtype=np.float32)
teacher_val = np.zeros((len(val_files), 12), dtype=np.float32)

for name, path, size in MODELS:
    log(f"Memuat {name} ({path}) input {size}")
    m = tf.keras.models.load_model(path, custom_objects={"fl": focal_loss(), "focal_loss_fn": focal_loss()})
    log(f"  predict train ({len(train_files)} gambar)...")
    p = m.predict(predict_files(train_files, size), batch_size=16, verbose=0)
    teacher_train += p
    log(f"  predict val ({len(val_files)} gambar)...")
    p = m.predict(predict_files(val_files, size), batch_size=16, verbose=0)
    teacher_val += p
    del m
    tf.keras.backend.clear_session()

teacher_train /= len(MODELS)
teacher_val /= len(MODELS)

np.save(os.path.join(OUT, "teacher_train.npy"), teacher_train)
np.save(os.path.join(OUT, "teacher_val.npy"), teacher_val)
np.save(os.path.join(OUT, "y_train.npy"), tr.classes)
print("\nTersimpan: teacher_train.npy, teacher_val.npy, y_train.npy")
print("Contoh teacher val row 0:", np.round(teacher_val[0], 3))
