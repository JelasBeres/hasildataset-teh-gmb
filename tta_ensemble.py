import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import backend as K
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support,
)

OUT = "output_evaluasi"
IMG_SIZE = 299


def focal_loss(gamma=2.0, alpha=0.25):
    def fl(y_true, y_pred):
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = -y_true * K.log(y_pred)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        at = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return K.mean(at * K.pow(1.0 - pt, gamma) * ce)
    return fl


def make_variants(img):
    im = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
    base = np.array(im, dtype=np.float32) / 255.0
    hflip = base[:, ::-1, :].copy()
    rot1 = np.array(im.rotate(3, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    rot2 = np.array(im.rotate(-3, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return [base, hflip, rot1, rot2]


datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    "dataset", target_size=(IMG_SIZE, IMG_SIZE), batch_size=16,
    class_mode="categorical", subset="validation", shuffle=False,
)
class_names = list(val_gen.class_indices.keys())
y_true = val_gen.classes
val_files = [os.path.abspath(fp) for fp in val_gen.filepaths]
print(f"Val files: {len(val_files)}")

models = {
    "final87": tf.keras.models.load_model(
        "MODEL_FINAL_ACC87.keras", custom_objects={"focal_loss_fn": focal_loss()}),
    "xboost": tf.keras.models.load_model(
        os.path.join(OUT, "best_xception_boost.keras"),
        custom_objects={"fl": focal_loss(), "focal_loss_fn": focal_loss()}),
}

# set_true: proba model tanpa TTA
plain = {k: np.zeros((len(val_files), 12), dtype=np.float32) for k in models}
tta = {k: np.zeros((len(val_files), 12), dtype=np.float32) for k in models}

t0 = time.time()
for i, fp in enumerate(val_files):
    img = Image.open(fp)
    variants = make_variants(img)
    for k, m in models.items():
        for v in variants:
            x = np.expand_dims(v, 0)
            p = m.predict(x, verbose=0)[0]
            tta[k][i] += p / len(variants)
    x0 = np.expand_dims(variants[0], 0)
    for k, m in models.items():
        plain[k][i] = m.predict(x0, verbose=0)[0]
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(val_files)} ({(time.time()-t0)/60:.1f} mnt)")

np.save(os.path.join(OUT, "proba_tta_final87.npy"), tta["final87"])
np.save(os.path.join(OUT, "proba_tta_xboost.npy"), tta["xboost"])


def rep(name, preds):
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, average="weighted", zero_division=0)
    rec = recall_score(y_true, preds, average="weighted", zero_division=0)
    f1w = f1_score(y_true, preds, average="weighted", zero_division=0)
    print(f"{name:<34} Acc={acc*100:6.2f}%  P={prec*100:6.2f}%  R={rec*100:6.2f}%  F1w={f1w*100:6.2f}%")
    return acc, prec, rec, f1w


print("\nTANPA TTA:")
for k in models:
    rep(f"  {k}", np.argmax(plain[k], axis=1))
ens = np.mean([plain[k] for k in models], axis=0)
rep("  ENSEMBLE F87+XBOOST", np.argmax(ens, axis=1))

print("\nDENGAN TTA (4 varian/gambar):")
for k in models:
    rep(f"  {k} +TTA", np.argmax(tta[k], axis=1))
ens_tta = np.mean([tta[k] for k in models], axis=0)
rep("  ENSEMBLE F87+XBOOST +TTA", np.argmax(ens_tta, axis=1))

final_preds = np.argmax(ens_tta, axis=1)
per = precision_recall_fscore_support(y_true, final_preds,
                                      labels=list(range(12)), zero_division=0)
lines = ["HASIL ENSEMBLE F87+XBOOST + TTA (608 validasi)"]
acc, prec, rec, f1w = rep("  FINAL", final_preds)
lines += [f"  Accuracy   : {acc*100:.2f}%", f"  Precision  : {prec*100:.2f}%",
          f"  Recall     : {rec*100:.2f}%", f"  F1 weighted: {f1w*100:.2f}%"]
with open(os.path.join(OUT, "hasil_ensemble_tta.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Tersimpan: output_evaluasi/hasil_ensemble_tta.txt")
