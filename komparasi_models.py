import argparse
import os
import time

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.applications import InceptionV3, VGG16, Xception
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["vgg16", "inception", "xception"], required=True)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--finetune", type=int, default=0)
parser.add_argument("--size", type=int, default=299)
parser.add_argument("--focal", action="store_true")
parser.add_argument("--path", type=str, default="dataset")
args = parser.parse_args()

IMG_SIZE = args.size
N_CLASSES = 12
VALIDATION_SPLIT = 0.2
GAMMA = 2.0
ALPHA = 0.25

TAG = args.model


def focal_loss(gamma=GAMMA, alpha=ALPHA):
    def fl(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        at = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return K.mean(at * K.pow(1.0 - pt, gamma) * ce)
    return fl


print("=" * 60)
print(f"TRAINING {TAG.upper()} - DAUN GMB (12 KELAS)")
print("GPU tersedia:", tf.config.list_physical_devices("GPU"))
print("=" * 60)

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=VALIDATION_SPLIT)

train_gen = datagen.flow_from_directory(
    args.path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=args.batch,
    class_mode="categorical",
    subset="training",
    shuffle=True,
)

val_gen = datagen.flow_from_directory(
    args.path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=args.batch,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)

N_CLASSES = len(train_gen.class_indices)
labels = sorted(train_gen.class_indices, key=train_gen.class_indices.get)
print("Labels:", labels)
print("Training:", train_gen.samples, "| Validasi:", val_gen.samples)

if args.model == "vgg16":
    base = VGG16(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
elif args.model == "inception":
    base = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
else:
    base = Xception(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

base.trainable = False

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.5)(x)
out = layers.Dense(N_CLASSES, activation="softmax")(x)
model = models.Model(base.input, out)

if args.finetune > 0:
    base.trainable = True
    for layer in base.layers[:-args.finetune]:
        layer.trainable = False

model.compile(
    optimizer=Adam(args.lr),
    loss=focal_loss() if args.focal else "categorical_crossentropy",
    metrics=["accuracy"],
)
print(model.summary())

os.makedirs("output_evaluasi", exist_ok=True)
weights_path = f"output_evaluasi/best_{TAG}.keras"
callbacks = [
    ModelCheckpoint(weights_path, monitor="val_accuracy", save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1),
]

t0 = time.time()
print(f"\nMulai training {TAG.upper()} ({args.epochs} epoch)...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=args.epochs,
    callbacks=callbacks,
    verbose=1,
)
print(f"Training selesai dalam {(time.time() - t0) / 60:.1f} menit")

model.load_weights(weights_path)

val_gen.reset()
proba = model.predict(val_gen, verbose=1)
y_true = val_gen.classes
y_pred = np.argmax(proba, axis=1)

n = len(labels)
cm = np.zeros((n, n), dtype=int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

precisions = np.zeros(n)
recalls = np.zeros(n)
f1s = np.zeros(n)
for i in range(n):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    precisions[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recalls[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1s[i] = 2 * precisions[i] * recalls[i] / (precisions[i] + recalls[i]) if (precisions[i] + recalls[i]) > 0 else 0.0

accuracy = cm.trace() / cm.sum()
supports = cm.sum(axis=1).astype(float)
weighted_p = (precisions * supports).sum() / supports.sum()
weighted_r = (recalls * supports).sum() / supports.sum()
weighted_f1 = (f1s * supports).sum() / supports.sum()
macro_f1 = f1s.mean()

result_path = f"output_evaluasi/hasil_evaluasi_{TAG}.txt"
with open(result_path, "w", encoding="utf-8") as f:
    f.write("=" * 55 + "\n")
    f.write(f"  EVALUASI {TAG.upper()} ({val_gen.samples} validasi)\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"  Accuracy        : {accuracy:.4f}  ({accuracy*100:.2f}%)\n")
    f.write(f"  Precision (wgt) : {weighted_p:.4f}  ({weighted_p*100:.2f}%)\n")
    f.write(f"  Recall (wgt)    : {weighted_r:.4f}  ({weighted_r*100:.2f}%)\n")
    f.write(f"  F1-Score (wgt)  : {weighted_f1:.4f}  ({weighted_f1*100:.2f}%)\n")
    f.write(f"  F1-Score (macro): {macro_f1:.4f}  ({macro_f1*100:.2f}%)\n\n")
    f.write(f"{'Kelas':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}\n")
    f.write("-" * 50 + "\n")
    for i in range(n):
        f.write(f"{labels[i][:12]:<12} {precisions[i]:>10.4f} {recalls[i]:>8.4f} {f1s[i]:>8.4f} {int(supports[i]):>8}\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'AVG WEIGHTED':<12} {weighted_p:>10.4f} {weighted_r:>8.4f} {weighted_f1:>8.4f}\n")

print("\n" + "=" * 60)
print(f"ACCURACY : {accuracy*100:.2f}%")
print(f"PRECISION: {weighted_p*100:.2f}%")
print(f"RECALL   : {weighted_r*100:.2f}%")
print(f"F1-SCORE : {weighted_f1*100:.2f}%")
print(f"Hasil    : {result_path}")
print("=" * 60)

short = [lbl.split(" - ")[0] if " - " in lbl else lbl[:8] for lbl in labels]
plt.figure(figsize=(14, 10))
im = plt.imshow(cm, cmap="Blues")
for i in range(n):
    for j in range(n):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 fontsize=8, color="white" if cm[i, j] > cm.max() * 0.5 else "black")
plt.xticks(range(n), short, rotation=45, ha="right")
plt.yticks(range(n), short)
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.title(f"Confusion Matrix {TAG.upper()} (Accuracy {accuracy*100:.2f}%)")
plt.colorbar(im, fraction=0.046)
plt.tight_layout()
plt.savefig(f"output_evaluasi/cm_{TAG}.png", dpi=150, bbox_inches="tight")
plt.close()

x = np.arange(n)
w = 0.25
plt.figure(figsize=(16, 6))
plt.bar(x - w, precisions, w, label="Precision", color="steelblue", alpha=0.9)
plt.bar(x, recalls, w, label="Recall", color="salmon", alpha=0.9)
plt.bar(x + w, f1s, w, label="F1-Score", color="mediumseagreen", alpha=0.9)
plt.xticks(x, short, rotation=45, ha="right")
plt.ylabel("Score")
plt.title(f"Precision, Recall, F1 per Kelas ({TAG.upper()}) - F1 {weighted_f1*100:.2f}%")
plt.legend()
plt.ylim(0, 1.15)
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"output_evaluasi/metrik_{TAG}.png", dpi=150, bbox_inches="tight")
plt.close()

print("Grafik tersimpan: output_evaluasi/cm_" + TAG + ".png, output_evaluasi/metrik_" + TAG + ".png")
