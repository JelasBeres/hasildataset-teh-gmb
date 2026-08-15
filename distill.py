import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--alpha", type=float, default=0.7)
parser.add_argument("--T", type=float, default=3.0)
parser.add_argument("--patience", type=int, default=10)
args = parser.parse_args()

OUT = "output_evaluasi"
SIZE = 299
LOG = os.path.join(OUT, "log_distill.txt")
dst = os.path.join(OUT, "best_student_distill.keras")
SOFT_TR = np.load(os.path.join(OUT, "teacher_train.npy"))
SOFT_VA = np.load(os.path.join(OUT, "teacher_val.npy"))
Y_TR = np.load(os.path.join(OUT, "y_train.npy"))

from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
va = datagen.flow_from_directory("dataset", target_size=(SIZE, SIZE), batch_size=16,
                                 class_mode="categorical", subset="validation", shuffle=False)
val_files = [os.path.abspath(fp) for fp in va.filepaths]
val_classes = va.classes


def predict_files(files):
    imgs = []
    for fp in files:
        img = Image.open(fp).convert("RGB").resize((SIZE, SIZE), Image.Resampling.NEAREST)
        imgs.append(np.array(img, dtype=np.float32) / 255.0)
    return np.stack(imgs)


class DistillSeq(tf.keras.utils.Sequence):
    def __init__(self, files, soft, y_hard, batch=16, shuffle=True, augment=False):
        self.files = files
        self.soft = soft
        self.y_hard = y_hard
        self.batch = batch
        self.shuffle = shuffle
        self.augment = augment
        self.idx = np.arange(len(files))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.files) / self.batch))

    def __getitem__(self, i):
        ids = self.idx[i * self.batch:(i + 1) * self.batch]
        x = np.zeros((len(ids), SIZE, SIZE, 3), dtype=np.float32)
        target = np.zeros((len(ids), 24), dtype=np.float32)
        for j, k in enumerate(ids):
            img = Image.open(self.files[k]).convert("RGB")
            img = img.resize((SIZE, SIZE), Image.Resampling.NEAREST)
            a = np.array(img, dtype=np.float32) / 255.0
            if self.augment and np.random.rand() < 0.5:
                a = a[:, ::-1, :]
            x[j] = a
            target[j, :12] = self.soft[k]
            target[j, 12:] = 0
            target[j, 12 + self.y_hard[k]] = 1.0
        return x, target

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.idx)


def distill_loss(y_true, y_pred):
    soft = y_true[:, :12]
    hard = y_true[:, 12:]
    sp = K.softmax(y_pred / args.T)
    st = K.softmax(soft / args.T)
    kl = K.sum(st * (K.log(st + K.epsilon()) - K.log(sp + K.epsilon())), axis=1)
    ce = -K.sum(hard * K.log(K.clip(y_pred, K.epsilon(), 1.0)), axis=1)
    return args.alpha * (args.T ** 2) * kl + (1.0 - args.alpha) * ce


def hard_acc(y_true, y_pred):
    return K.cast(K.equal(K.argmax(y_pred, axis=-1),
                          K.argmax(y_true[:, 12:], axis=-1)), K.floatx())


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class LogEpoch(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        log(f"distill ep{epoch+1}: loss={logs.get('loss'):.4f} acc={logs.get('hard_acc'):.4f} "
            f"val_loss={logs.get('val_loss'):.4f} val_acc={logs.get('val_hard_acc'):.4f}")


tf.keras.utils.set_random_seed(42)

if os.path.exists(dst):
    src = dst
    mode = "RESUME dari checkpoint distill"
else:
    src = "MODEL_FINAL_ACC87.keras"
    mode = "mulai dari MODEL_FINAL_ACC87"
log(f"=== DISTILL student Xception ({mode}) alpha={args.alpha} T={args.T} lr={args.lr} max_ep={args.epochs} ===")

model = tf.keras.models.load_model(
    src, custom_objects={"distill_loss": distill_loss, "hard_acc": hard_acc}
)
model.trainable = True
for layer in model.layers:
    layer.trainable = True
model.compile(optimizer=Adam(args.lr), loss=distill_loss, metrics=[hard_acc])

train_files = [os.path.abspath(fp) for fp in
               datagen.flow_from_directory("dataset", target_size=(SIZE, SIZE), batch_size=16,
                                           class_mode="categorical", subset="training", shuffle=False).filepaths]
tr_seq = DistillSeq(train_files, SOFT_TR, Y_TR, shuffle=True, augment=True)
va_seq = DistillSeq(val_files, SOFT_VA, val_classes, shuffle=False, augment=False)

cb = [
    ModelCheckpoint(dst, monitor="val_hard_acc", mode="max", save_best_only=True, verbose=0),
    ReduceLROnPlateau(monitor="val_hard_acc", mode="max", factor=0.5, patience=5, min_lr=1e-8, verbose=0),
    EarlyStopping(monitor="val_hard_acc", mode="max", patience=args.patience, restore_best_weights=True, verbose=0),
    LogEpoch(),
]

t0 = time.time()
model.fit(tr_seq, validation_data=va_seq, epochs=args.epochs, callbacks=cb, verbose=0)
log(f"DISTILL selesai dalam {(time.time()-t0)/60:.1f} mnt")

model.load_weights(dst)
y_pred = np.argmax(model.predict(predict_files(val_files), batch_size=16, verbose=0), axis=1)
acc = accuracy_score(val_classes, y_pred)
prec = precision_score(val_classes, y_pred, average="weighted", zero_division=0)
rec = recall_score(val_classes, y_pred, average="weighted", zero_division=0)
f1w = f1_score(val_classes, y_pred, average="weighted", zero_division=0)
log(f"FINAL STUDENT DISTILL: Acc={acc*100:.2f}% P={prec*100:.2f}% R={rec*100:.2f}% F1w={f1w*100:.2f}%")
