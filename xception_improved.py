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
# 1. PARAMETER MODEL & DATASET
# ============================================================
IMG_SIZE = 299
BATCH_SIZE = 16
DATASET_PATH = "dataset"
OUTPUT_DIR = "output_evaluasi"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. DATA AUGMENTATION & GENERATOR
# ============================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=False,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    fill_mode='nearest',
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

print("Daftar Kelas:", labels)

# ============================================================
# 3. COMPUTE CLASS WEIGHTS OTOMATIS
# ============================================================
class_weights_vals = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weight_dict = dict(enumerate(class_weights_vals))
print("Computed Class Weights:", class_weight_dict)

# ============================================================
# 4. MEMBANGUN ARSITEKTUR XCEPTION
# ============================================================
base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Tahap 1: Freeze seluruh Base Model
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(1e-3))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Custom Focal Loss
def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(loss, axis=1))
    return focal_loss_fn

# ============================================================
# 5. TAHAP 1: FEATURE EXTRACTION (TRAIN HEAD ONLY)
# ============================================================
print("\n🔥 [TAHAP 1] Melatih Head Classifier (Base Model Frozen)...")

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

callbacks_phase1 = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
]

history_phase1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase1
)

# ============================================================
# 6. TAHAP 2: FINE-TUNING (UNFREEZE TOP LAYERS HALUS)
# ============================================================
print("\n🔥 [TAHAP 2] Fine-Tuning Halus (Unfreeze 30 Layer Teratas)...")

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),  # LR kecil agar tidak melupakan fitur dasar
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

callbacks_phase2 = [
    ModelCheckpoint("best_model_optimized.keras", monitor='val_loss', save_best_only=True, mode='min', verbose=1),
    EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1)
]

history_phase2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=35,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase2
)

# ============================================================
# 7. EVALUASI MODEL TERBAIK
# ============================================================
model.load_weights("best_model_optimized.keras")
print("\n✅ Loaded best model from best_model_optimized.keras")

val_data.reset()
y_pred_proba = model.predict(val_data, verbose=1)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = val_data.classes

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0)
f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0)

print("\n" + "=" * 60)
print("HASIL EVALUASI MODEL OPTIMIZED")
print("=" * 60)
print(f"Accuracy           : {acc:.4f} ({acc*100:.2f}%)")
print(f"Precision          : {prec:.4f} ({prec*100:.2f}%)")
print(f"Recall             : {rec:.4f} ({rec*100:.2f}%)")
print(f"F1-Score (Weighted): {f1_w:.4f} ({f1_w*100:.2f}%)")
print(f"F1-Score (Macro)   : {f1_m:.4f} ({f1_m*100:.2f}%)")
print("=" * 60)

print("\nDetail Laporan Per-Kelas:")
print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))

# ============================================================
# 8. KONVERSI KE TFLITE
# ============================================================
print("\n📦 Mengonversi Model ke model.tflite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("🎉 Selesai! model.tflite berhasil diperbarui dengan performa lebih tinggi dan anti overfitting.")
