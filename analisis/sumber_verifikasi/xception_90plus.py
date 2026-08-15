import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ConvNeXtSmall, EfficientNetV2M, Xception
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Input, Concatenate
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping
from tensorflow.keras.regularizers import l2

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# 1. PARAMETER MODEL & CONFIGURATION
# ============================================================
IMG_SIZE = 299
BATCH_SIZE = 16
DATASET_PATH = "dataset"
OUTPUT_DIR = "output_evaluasi"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set random seed untuk hasil konsisten
tf.keras.utils.set_random_seed(42)

# ============================================================
# 2. ADVANCED DATA AUGMENTATION (Anti-Overfitting)
# ============================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,       # Daun aman di-flip secara vertikal
    brightness_range=[0.85, 1.15],
    fill_mode='reflect',
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

labels = list(train_data.class_indices.keys())
num_classes = train_data.num_classes

with open("labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")

print(f"Loaded {num_classes} classes: {labels}")

# ============================================================
# 3. COMPUTING BALANCED CLASS WEIGHTS
# ============================================================
class_weights_vals = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weight_dict = dict(enumerate(class_weights_vals))
print("Computed Class Weights:", class_weight_dict)

# ============================================================
# 4. CUSTOM FOCAL LOSS WITH LABEL SMOOTHING (SOTA Loss)
# ============================================================
def focal_loss_with_smoothing(gamma=2.0, alpha=0.25, label_smoothing=0.1):
    def loss_fn(y_true, y_pred):
        smooth_y_true = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        
        cross_entropy = -smooth_y_true * tf.math.log(y_pred)
        weight = alpha * smooth_y_true * tf.math.pow(1.0 - y_pred, gamma)
        
        loss = weight * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(loss, axis=1))
    return loss_fn

# ============================================================
# 5. ARSITEKTUR XCEPTION OPTIMIZED FOR 90%+ TARGET
# ============================================================
base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(512, activation='swish', kernel_regularizer=l2(1e-3))(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='swish', kernel_regularizer=l2(1e-3))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=outputs)

# ============================================================
# 6. TAHAP 1: FEATURE EXTRACTION (WARMUP HEAD ONLY)
# ============================================================
print("\n[TAHAP 1/3] Melatih Classifier Head (Base Model Frozen)...")

model.compile(
    optimizer=AdamW(learning_rate=1e-3, weight_decay=1e-4),
    loss=focal_loss_with_smoothing(gamma=2.0, alpha=0.25, label_smoothing=0.1),
    metrics=['accuracy']
)

callbacks_p1 = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]

history_p1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    class_weight=class_weight_dict,
    callbacks=callbacks_p1
)

# ============================================================
# 7. TAHAP 2: FINE-TUNING DEEP LAYERS (UNFREEZE 40 LAYERS)
# ============================================================
print("\n[TAHAP 2/3] Fine-Tuning 40 Layer Teratas...")

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=AdamW(learning_rate=3e-5, weight_decay=1e-4),
    loss=focal_loss_with_smoothing(gamma=2.0, alpha=0.25, label_smoothing=0.1),
    metrics=['accuracy']
)

callbacks_p2 = [
    ModelCheckpoint("best_model_90plus.keras", monitor='val_loss', save_best_only=True, mode='min', verbose=1),
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1)
]

history_p2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=40,
    class_weight=class_weight_dict,
    callbacks=callbacks_p2
)

# ============================================================
# 8. TAHAP 3: FULL FINE-TUNING SANGAT HALUS
# ============================================================
print("\n[TAHAP 3/3] Ultra Fine-Tuning Seluruh Model (LR = 1e-6)...")

for layer in base_model.layers:
    layer.trainable = True

model.compile(
    optimizer=AdamW(learning_rate=1e-6, weight_decay=1e-4),
    loss=focal_loss_with_smoothing(gamma=2.0, alpha=0.25, label_smoothing=0.05),
    metrics=['accuracy']
)

callbacks_p3 = [
    ModelCheckpoint("best_model_90plus.keras", monitor='val_loss', save_best_only=True, mode='min', verbose=1),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-8, verbose=1)
]

history_p3 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    class_weight=class_weight_dict,
    callbacks=callbacks_p3
)

# ============================================================
# 9. EVALUASI LENGKAP MODEL AKHIR
# ============================================================
model.load_weights("best_model_90plus.keras")
print("\nLoaded best model from 'best_model_90plus.keras'")

val_data.reset()
y_pred_proba = model.predict(val_data, verbose=1)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = val_data.classes

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0)
f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0)

print("\n" + "=" * 65)
print("HASIL EVALUASI OPTIMAL MODEL")
print("=" * 65)
print(f"Accuracy           : {acc:.4f} ({acc*100:.2f}%)")
print(f"Precision          : {prec:.4f} ({prec*100:.2f}%)")
print(f"Recall             : {rec:.4f} ({rec*100:.2f}%)")
print(f"F1-Score (Weighted): {f1_w:.4f} ({f1_w*100:.2f}%)")
print(f"F1-Score (Macro)   : {f1_m:.4f} ({f1_m*100:.2f}%)")
print("=" * 65)

print("\nDetail Laporan Per-Kelas:")
print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(14,10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (F1 Weighted: {f1_w*100:.2f}%)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_90plus.png"), dpi=150)

# ============================================================
# 10. EXPORT MODEL KE TFLITE
# ============================================================
print("\nExporting best model to model.tflite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("SELESAI! File 'model.tflite' diperbarui.")