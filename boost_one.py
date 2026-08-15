import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["vgg16", "inception", "xception"], required=True)
parser.add_argument("--epochs", type=int, default=25)
parser.add_argument("--lr", type=float, default=3e-5)
parser.add_argument("--patience", type=int, default=8)
args = parser.parse_args()

TAG = args.model
SIZE = {"vgg16": 224, "inception": 299, "xception": 299}[TAG]
OUT = "output_evaluasi"
LOG = os.path.join(OUT, f"log_boost_{TAG}.txt")
dst = os.path.join(OUT, f"best_{TAG}_boost.keras")
proba_path = os.path.join(OUT, f"proba_val_{TAG}_boost.npy")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def focal_loss(gamma=2.0, alpha=0.25):
    def fl(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        at = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return K.mean(at * K.pow(1.0 - pt, gamma) * ce)
    return fl


class LogEpoch(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        log(f"{TAG} ep{epoch+1}: loss={logs.get('loss'):.4f} acc={logs.get('accuracy'):.4f} "
            f"val_loss={logs.get('val_loss'):.4f} val_acc={logs.get('val_accuracy'):.4f}")


tf.keras.utils.set_random_seed(42)

if os.path.exists(dst):
    src = dst
    mode = "RESUME dari checkpoint boost"
else:
    src = os.path.join(OUT, f"best_{TAG}_full.keras")
    mode = "mulai dari best_full"
log(f"=== BOOST {TAG.upper()} ({mode}) lr={args.lr} max_epochs={args.epochs} ===")

model = tf.keras.models.load_model(
    src, custom_objects={"fl": focal_loss(), "focal_loss_fn": focal_loss()}
)
model.trainable = True
for layer in model.layers:
    layer.trainable = True
model.compile(optimizer=Adam(args.lr), loss=focal_loss(), metrics=["accuracy"])

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0, rotation_range=15, zoom_range=0.1,
    horizontal_flip=True, fill_mode="nearest", validation_split=0.2,
)
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    "dataset", target_size=(SIZE, SIZE), batch_size=16,
    class_mode="categorical", subset="training", shuffle=True,
)
val_gen = val_datagen.flow_from_directory(
    "dataset", target_size=(SIZE, SIZE), batch_size=16,
    class_mode="categorical", subset="validation", shuffle=False,
)

cb = [
    ModelCheckpoint(dst, monitor="val_accuracy", mode="max", save_best_only=True, verbose=0),
    ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=4, min_lr=1e-8, verbose=0),
    EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True, verbose=0),
    LogEpoch(),
]

t0 = time.time()
model.fit(train_gen, validation_data=val_gen, epochs=args.epochs,
          callbacks=cb, verbose=0)
log(f"BOOST {TAG} selesai dalam {(time.time()-t0)/60:.1f} mnt")

model.load_weights(dst)
val_gen.reset()
proba = model.predict(val_gen, verbose=0)
np.save(proba_path, proba)
np.save(os.path.join(OUT, "y_true.npy"), val_gen.classes)
y_pred = np.argmax(proba, axis=1)
y_true = val_gen.classes
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
log(f"FINAL {TAG.upper()} BOOST: Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1w={f1w*100:.2f}%")
