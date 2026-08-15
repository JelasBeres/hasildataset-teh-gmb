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
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

IMG_SIZE = 299
BATCH_SIZE = 16
EPOCHS = 80
DATASET_PATH = "dataset"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=False,
    shear_range=0.15,
    brightness_range=[0.8, 1.2],
    width_shift_range=0.15,
    height_shift_range=0.15,
    fill_mode='nearest',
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

labels = list(train_data.class_indices.keys())

with open("labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")

print(labels)

class_indices = train_data.class_indices

num_classes  = train_data.num_classes
class_weight = {i: 1.0 for i in range(num_classes)}

problem_classes = {
    'GMB 2' : 1.4,
    'GMB 4' : 1.5,
    'GMB 9' : 1.4,
    'GMB 10': 1.6,
}

for class_name, idx in class_indices.items():
    for prob, weight in problem_classes.items():
        if class_name.startswith(prob + ' ') or class_name.startswith(prob + '-'):
            class_weight[idx] = weight

print(class_weight)

def focal_loss(gamma=2.0, alpha=0.25):

    def focal_loss_fn(y_true, y_pred):

        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0)

        cross_entropy = -y_true * tf.math.log(y_pred)

        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)

        loss = weight * cross_entropy

        return tf.reduce_mean(tf.reduce_sum(loss, axis=1))

    return focal_loss_fn

base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = True

for layer in base_model.layers[:-50]:
    layer.trainable = False

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = BatchNormalization()(x)

x = Dropout(0.5)(x)

x = Dense(
    256,
    activation='relu',
    kernel_regularizer=l2(1e-4)
)(x)

x = BatchNormalization()(x)

x = Dropout(0.3)(x)

x = Dense(
    128,
    activation='relu',
    kernel_regularizer=l2(1e-4)
)(x)

predictions = Dense(
    train_data.num_classes,
    activation='softmax'
)(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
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

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=[reduce_lr, checkpoint]
)

model.load_weights("best_model.keras")

print("✅ Best model loaded!")

val_data.reset()

y_pred_proba = model.predict(val_data, verbose=1)

y_pred = np.argmax(y_pred_proba, axis=1)

y_true = val_data.classes

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average='weighted',
    zero_division=0
)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print(classification_report(
    y_true,
    y_pred,
    target_names=labels,
    zero_division=0
))

OUTPUT_DIR = "output_evaluasi"

os.makedirs(OUTPUT_DIR, exist_ok=True)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(14,10))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "1_confusion_matrix.png"),
    dpi=150,
    bbox_inches='tight'
)

plt.show()

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=labels,
    output_dict=True,
    zero_division=0
)

short_labels = [f"GMB {i+1}" for i in range(len(labels)-1)] + ["GMB TRI"]

precisions = [report_dict[l]['precision'] for l in labels]
recalls    = [report_dict[l]['recall'] for l in labels]
f1_scores  = [report_dict[l]['f1-score'] for l in labels]

x = np.arange(len(short_labels))

width = 0.25

fig, ax = plt.subplots(figsize=(16,6))

ax.bar(x - width, precisions, width, label='Precision')

ax.bar(x, recalls, width, label='Recall')

ax.bar(x + width, f1_scores, width, label='F1-Score')

ax.set_title('Precision, Recall, F1-Score per Kelas')

ax.set_ylabel('Score')

ax.set_xticks(x)

ax.set_xticklabels(short_labels, rotation=45, ha='right')

ax.legend()

ax.set_ylim(0, 1.15)

ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "3_precision_recall_f1.png"),
    dpi=150,
    bbox_inches='tight'
)

plt.show()