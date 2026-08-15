import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import Xception
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =========================
# BUAT FOLDER OUTPUT
# =========================
OUTPUT_DIR = "output_evaluasi"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# PATH DATASET
# =========================
DATASET_PATH = "dataset"

# =========================
# IMAGE CONFIG
# =========================
IMG_SIZE   = 299
BATCH_SIZE = 16
EPOCHS     = 80

# =========================
# DATA AUGMENTATION
# DIPERBAIKI: augmentasi dibuat lebih aman
# =========================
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

# =========================
# TRAINING DATA
# =========================
train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# =========================
# VALIDATION DATA
# =========================
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# =========================
# SAVE LABELS
# =========================
labels = list(train_data.class_indices.keys())

with open(os.path.join(OUTPUT_DIR, "labels.txt"), "w") as f:
    for label in labels:
        f.write(label + "\n")

with open("labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")

print("Labels:", labels)

# =========================
# CLASS WEIGHTS
# DIFOKUSKAN KE KELAS F1-SCORE RENDAH:
# GMB 2, GMB 4, GMB 6, GMB 9, GMB 10
# =========================
class_indices = train_data.class_indices
print("Class indices:", class_indices)

num_classes  = train_data.num_classes
class_weight = {i: 1.0 for i in range(num_classes)}

problem_classes = {
    'GMB 2' : 2.0,
    'GMB 4' : 3.0,
    'GMB 6' : 1.8,
    'GMB 9' : 2.8,
    'GMB 10': 3.2,
}

for class_name, idx in class_indices.items():
    for prob, weight in problem_classes.items():
        if class_name.startswith(prob + ' ') or class_name.startswith(prob + '-'):
            class_weight[idx] = weight
            print(f"  ⚡ Class weight {weight} → {class_name} (idx {idx})")

print("Class weights:", class_weight)

# =========================
# FOCAL LOSS
# =========================
def focal_loss(gamma=2.0, alpha=0.5):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(loss, axis=1))
    return focal_loss_fn

# =========================
# LOAD XCEPTION MODEL
# =========================
base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = True

# DIPERBAIKI: layer yang dilatih ditambah dari 50 menjadi 100 layer terakhir
for layer in base_model.layers[:-100]:
    layer.trainable = False

# =========================
# CUSTOM HEAD
# =========================
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(1e-4))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(x)

predictions = Dense(
    train_data.num_classes,
    activation='softmax'
)(x)

model = Model(inputs=base_model.input, outputs=predictions)

# =========================
# COMPILE MODEL
# DIPERBAIKI: learning rate lebih kecil agar stabil
# =========================
model.compile(
    optimizer=Adam(learning_rate=0.00005),
    loss=focal_loss(gamma=2.0, alpha=0.5),
    metrics=['accuracy']
)

# =========================
# CALLBACKS
# DIPERBAIKI: EarlyStopping dipakai lagi
# checkpoint pakai val_loss supaya model terbaik lebih stabil
# =========================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

# =========================
# TRAIN MODEL
# =========================
print("\n⏳ Training dimulai...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=[early_stop, reduce_lr, checkpoint]
)

# =========================
# LOAD BOBOT TERBAIK
# =========================
print("\n⏳ Loading bobot terbaik dari best_model.keras...")
model.load_weights("best_model.keras")
print("✅ Bobot terbaik berhasil di-load!")

# =========================
# SAVE MODEL H5
# =========================
model.save("model.h5")
print("✅ model.h5 disimpan!")

# =========================
# CONVERT TO TFLITE
# =========================
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Model TFLite berhasil dibuat!")

# =================================================
# EVALUASI MODEL
# =================================================
print("\n" + "="*55)
print("         EVALUASI MODEL")
print("="*55)

val_data.reset()
y_pred_proba = model.predict(val_data, verbose=1)
y_pred       = np.argmax(y_pred_proba, axis=1)
y_true       = val_data.classes

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_true, y_pred, average='weighted', zero_division=0)

print(f"\n  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  Precision : {precision:.4f}  ({precision*100:.2f}%)")
print(f"  Recall    : {recall:.4f}  ({recall*100:.2f}%)")
print(f"  F1 Score  : {f1:.4f}  ({f1*100:.2f}%)")

print("\n" + "="*55)
print("   CLASSIFICATION REPORT PER KELAS")
print("="*55)

report_str = classification_report(
    y_true,
    y_pred,
    target_names=labels,
    zero_division=0
)

print(report_str)

with open(os.path.join(OUTPUT_DIR, "hasil_evaluasi.txt"), "w") as f:
    f.write("="*55 + "\n")
    f.write("         HASIL EVALUASI MODEL\n")
    f.write("="*55 + "\n\n")
    f.write(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)\n")
    f.write(f"  Precision : {precision:.4f}  ({precision*100:.2f}%)\n")
    f.write(f"  Recall    : {recall:.4f}  ({recall*100:.2f}%)\n")
    f.write(f"  F1 Score  : {f1:.4f}  ({f1*100:.2f}%)\n\n")
    f.write("="*55 + "\n")
    f.write("   CLASSIFICATION REPORT PER KELAS\n")
    f.write("="*55 + "\n\n")
    f.write(report_str)

print(f"\n✅ hasil_evaluasi.txt disimpan")

# =========================
# SHORT LABEL UNTUK GRAFIK
# =========================
short_labels = [f"GMB {i+1}" for i in range(len(labels) - 1)] + ["GMB TRI"]

# =========================
# PLOT 1 — CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(14, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=short_labels,
    yticklabels=short_labels,
    linewidths=0.5
)
plt.title('Confusion Matrix', fontsize=15, fontweight='bold', pad=15)
plt.ylabel('Aktual', fontsize=12)
plt.xlabel('Prediksi', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '1_confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()

print("✅ Confusion matrix disimpan")

# =========================
# PLOT 2 — ACCURACY & LOSS
# =========================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Training History', fontsize=15, fontweight='bold')

axes[0].plot(history.history['accuracy'], label='Train', color='steelblue', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validasi', color='tomato', linewidth=2)
axes[0].set_title('Accuracy per Epoch', fontweight='bold')
axes[0].set_ylabel('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Train', color='steelblue', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validasi', color='tomato', linewidth=2)
axes[1].set_title('Loss per Epoch', fontweight='bold')
axes[1].set_ylabel('Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '2_accuracy_loss.png'), dpi=150, bbox_inches='tight')
plt.close()

print("✅ Grafik accuracy & loss disimpan")

# =========================
# PLOT 3 — PRECISION, RECALL, F1 PER KELAS
# =========================
report_dict = classification_report(
    y_true,
    y_pred,
    target_names=short_labels,
    output_dict=True,
    zero_division=0
)

precisions = [report_dict[l]['precision'] for l in short_labels]
recalls    = [report_dict[l]['recall'] for l in short_labels]
f1_scores  = [report_dict[l]['f1-score'] for l in short_labels]

x = np.arange(len(short_labels))
width = 0.25

fig, ax = plt.subplots(figsize=(16, 6))
ax.bar(x - width, precisions, width, label='Precision', color='steelblue', alpha=0.85)
ax.bar(x, recalls, width, label='Recall', color='salmon', alpha=0.85)
ax.bar(x + width, f1_scores, width, label='F1-Score', color='mediumseagreen', alpha=0.85)

ax.set_title('Precision, Recall, F1-Score per Kelas', fontsize=14, fontweight='bold')
ax.set_ylabel('Score')
ax.set_xticks(x)
ax.set_xticklabels(short_labels, rotation=45, ha='right')
ax.legend()
ax.set_ylim(0, 1.15)
ax.grid(True, alpha=0.3, axis='y')

for i in range(len(short_labels)):
    ax.text(i - width, precisions[i] + 0.02, f"{precisions[i]:.2f}", ha='center', fontsize=7)
    ax.text(i, recalls[i] + 0.02, f"{recalls[i]:.2f}", ha='center', fontsize=7)
    ax.text(i + width, f1_scores[i] + 0.02, f"{f1_scores[i]:.2f}", ha='center', fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '3_precision_recall_f1.png'), dpi=150, bbox_inches='tight')
plt.close()

print("✅ Grafik precision/recall/f1 disimpan")

# =========================
# PLOT 4 — RINGKASAN METRIK
# =========================
metrics_names  = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
metrics_values = [accuracy, precision, recall, f1]
colors         = ['steelblue', 'salmon', 'mediumseagreen', 'mediumpurple']

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(metrics_names, metrics_values, color=colors, alpha=0.85, width=0.5)

for bar, val in zip(bars, metrics_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.01,
        f"{val*100:.2f}%",
        ha='center',
        va='bottom',
        fontsize=12,
        fontweight='bold'
    )

ax.set_title('Ringkasan Metrik Model', fontsize=14, fontweight='bold')
ax.set_ylabel('Score')
ax.set_ylim(0, 1.15)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4_ringkasan_metrik.png'), dpi=150, bbox_inches='tight')
plt.close()

print("✅ Grafik ringkasan metrik disimpan")

print("\n" + "="*55)
print("  SEMUA OUTPUT TERSIMPAN DI FOLDER:")
print(f"  📁 {OUTPUT_DIR}/")
print("     📄 labels.txt")
print("     📄 hasil_evaluasi.txt")
print("     🖼️  1_confusion_matrix.png")
print("     🖼️  2_accuracy_loss.png")
print("     🖼️  3_precision_recall_f1.png")
print("     🖼️  4_ringkasan_metrik.png")
print("     🤖 model.h5")
print("     📱 model.tflite")
print("="*55)