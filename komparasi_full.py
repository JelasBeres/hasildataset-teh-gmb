import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.applications import InceptionV3, VGG16, Xception
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["vgg16", "inception", "xception"], required=True)
parser.add_argument("--epochs1", type=int, default=8, help="epoch head training (base freeze)")
parser.add_argument("--epochs2", type=int, default=10, help="epoch fine-tune")
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--finetune", type=int, default=50, help="layer terakhir yang di-unfreeze")
args = parser.parse_args()

TAG = args.model
if TAG == "vgg16":
    IMG_SIZE = 224
else:
    IMG_SIZE = 299
N_CLASSES = 12
GAMMA, ALPHA = 2.0, 0.25
OUT_DIR = "output_evaluasi"
os.makedirs(OUT_DIR, exist_ok=True)
LOG = os.path.join(OUT_DIR, f"log_train_{TAG}.txt")
PROBA_PATH = os.path.join(OUT_DIR, f"proba_val_{TAG}.npy")

tf.keras.utils.set_random_seed(42)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def focal_loss(gamma=GAMMA, alpha=ALPHA):
    def fl(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        at = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return K.mean(at * K.pow(1.0 - pt, gamma) * ce)
    return fl


log(f"=== TRAIN {TAG.upper()} | size={IMG_SIZE} batch={args.batch} "
    f"epochs1={args.epochs1} epochs2={args.epochs2} finetune={args.finetune} ===")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=15, zoom_range=0.1, horizontal_flip=True,
    fill_mode="nearest", validation_split=0.2,
)
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    "dataset", target_size=(IMG_SIZE, IMG_SIZE), batch_size=args.batch,
    class_mode="categorical", subset="training", shuffle=True,
)
val_gen = val_datagen.flow_from_directory(
    "dataset", target_size=(IMG_SIZE, IMG_SIZE), batch_size=args.batch,
    class_mode="categorical", subset="validation", shuffle=False,
)
labels = sorted(train_gen.class_indices, key=train_gen.class_indices.get)
N_CLASSES = len(labels)
log(f"Train={train_gen.samples} Val={val_gen.samples} Kelas={N_CLASSES}")
log(f"Labels: {labels}")

if TAG == "vgg16":
    base = VGG16(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
elif TAG == "inception":
    base = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
else:
    base = Xception(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.5)(x)
out = layers.Dense(N_CLASSES, activation="softmax")(x)
model = models.Model(base.input, out)
model.compile(optimizer=Adam(1e-3), loss=focal_loss(), metrics=["accuracy"])

best1 = os.path.join(OUT_DIR, f"best_{TAG}_head.keras")
best2 = os.path.join(OUT_DIR, f"best_{TAG}_full.keras")


class LogEpoch(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        log(f"  S1 epoch {epoch+1}: loss={logs.get('loss'):.4f} "
            f"acc={logs.get('accuracy'):.4f} val_loss={logs.get('val_loss'):.4f} "
            f"val_acc={logs.get('val_accuracy'):.4f}")


t0 = time.time()
log("STAGE 1: head training (base freeze, lr 1e-3)")
cb1 = [
    ModelCheckpoint(best1, monitor="val_accuracy", mode="max", save_best_only=True, verbose=0),
    ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=3, min_lr=1e-6, verbose=0),
    EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=0),
    LogEpoch(),
]
model.fit(train_gen, validation_data=val_gen, epochs=args.epochs1,
          callbacks=cb1, verbose=0)
log(f"STAGE 1 selesai dalam {(time.time()-t0)/60:.1f} mnt, best -> {best1}")

t1 = time.time()
log("STAGE 2: fine-tune (unfreeze layer terakhir, lr 1e-5)")
base.trainable = True
for layer in base.layers[:-args.finetune]:
    layer.trainable = False
model.compile(optimizer=Adam(1e-5), loss=focal_loss(), metrics=["accuracy"])
cb2 = [
    ModelCheckpoint(best2, monitor="val_accuracy", mode="max", save_best_only=True, verbose=0),
    ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=3, min_lr=1e-8, verbose=0),
    EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=0),
    LogEpoch(),
]
model.fit(train_gen, validation_data=val_gen, epochs=args.epochs2,
          callbacks=cb2, verbose=0)
log(f"STAGE 2 selesai dalam {(time.time()-t1)/60:.1f} mnt, best -> {best2}")
log(f"TOTAL {(time.time()-t0)/60:.1f} mnt")

model.load_weights(best2)
val_gen.reset()
proba = model.predict(val_gen, verbose=0)
np.save(PROBA_PATH, proba)
np.save(os.path.join(OUT_DIR, "y_true.npy"), val_gen.classes)
log(f"Probalitas validasi disimpan -> {PROBA_PATH}")

y_pred = np.argmax(proba, axis=1)
y_true = val_gen.classes
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)

result_path = os.path.join(OUT_DIR, f"hasil_evaluasi_full_{TAG}.txt")
per = precision_recall_fscore_support(y_true, y_pred,
                                      labels=list(range(N_CLASSES)), zero_division=0)
lines = [f"EVALUASI FULL {TAG.upper()} ({val_gen.samples} validasi)",
         f"  Accuracy   : {acc*100:.2f}%", f"  Precision  : {prec*100:.2f}%",
         f"  Recall     : {rec*100:.2f}%", f"  F1 weighted: {f1w*100:.2f}%",
         f"  F1 macro   : {f1m*100:.2f}%", "",
         f"{'Kelas':<12}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>10}"]
for i, name in enumerate(labels):
    lines.append(f"{name:<12}{per[0][i]*100:>9.2f}%{per[1][i]*100:>9.2f}%"
                 f"{per[2][i]*100:>9.2f}%{int(per[3][i]):>10}")
with open(result_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
log("=" * 55)
log(f"FINAL {TAG.upper()}: Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% "
    f"F1w={f1w*100:.2f}% F1m={f1m*100:.2f}%")
log(f"Hasil: {result_path}")
