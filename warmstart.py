import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=25)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--patience", type=int, default=6)
parser.add_argument("--batch", type=int, default=16)
args = parser.parse_args()

IMG_SIZE = 299
DATASET_PATH = "dataset"
OUTPUT_DIR = "output_evaluasi"
os.makedirs(OUTPUT_DIR, exist_ok=True)

tf.keras.utils.set_random_seed(42)


def focal_loss(gamma=2.0, alpha=0.5):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return focal_loss_fn


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=False,
    shear_range=0.1,
    brightness_range=[0.85, 1.15],
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode='nearest',
    validation_split=0.2
)

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=args.batch,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=args.batch,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

labels = list(train_data.class_indices.keys())
print("Labels:", labels)

class_indices = train_data.class_indices
class_weight = {i: 1.0 for i in range(train_data.num_classes)}
problem_classes = {
    'GMB 2': 2.0, 'GMB 4': 3.0, 'GMB 6': 1.8, 'GMB 9': 2.8, 'GMB 10': 3.2,
}
for class_name, idx in class_indices.items():
    for prob, weight in problem_classes.items():
        if class_name.startswith(prob + ' ') or class_name.startswith(prob + '-'):
            class_weight[idx] = weight
print("Class weights:", class_weight)

print("\nMemuat MODEL_FINAL_ACC87.keras (warm start)...")
model = tf.keras.models.load_model(
    "MODEL_FINAL_ACC87.keras",
    custom_objects={"focal_loss_fn": focal_loss()},
)
print("Model dimuat OK.")

model.compile(
    optimizer=Adam(learning_rate=args.lr),
    loss=focal_loss(gamma=2.0, alpha=0.5),
    metrics=["accuracy"],
)

best_path = os.path.join(OUTPUT_DIR, "best_warmstart.keras")
callbacks = [
    ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1),
    ReduceLROnPlateau(monitor="val_accuracy", factor=0.5, patience=3, min_lr=1e-8, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True, verbose=1),
]

print(f"\nWarm-start training ({args.epochs} epoch, lr={args.lr})...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=args.epochs,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)

model.load_weights(best_path)
print("Bobot terbaik dimuat dari:", best_path)

val_data.reset()
y_pred_proba = model.predict(val_data, verbose=1)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = val_data.classes

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("\n" + "=" * 55)
print("HASIL WARM-START MODEL")
print("=" * 55)
print(f"  Accuracy   : {acc*100:.2f}%")
print(f"  Precision  : {prec*100:.2f}%")
print(f"  Recall     : {rec*100:.2f}%")
print(f"  F1 weighted: {f1w*100:.2f}%")
print(f"  F1 macro   : {f1m*100:.2f}%")
print(f"  n = {val_data.samples}")
print("=" * 55)

with open(os.path.join(OUTPUT_DIR, "hasil_evaluasi_warmstart.txt"), "w", encoding="utf-8") as f:
    f.write("HASIL WARM-START (dari MODEL_FINAL_ACC87)\n")
    f.write(f"  Accuracy   : {acc*100:.2f}%\n")
    f.write(f"  Precision  : {prec*100:.2f}%\n")
    f.write(f"  Recall     : {rec*100:.2f}%\n")
    f.write(f"  F1 weighted: {f1w*100:.2f}%\n")
    f.write(f"  F1 macro   : {f1m*100:.2f}%\n")
print("Hasil tersimpan: output_evaluasi/hasil_evaluasi_warmstart.txt")
