# ============================================================
# EVALUASI MODEL.TFLITE
# Menghitung Accuracy, Precision, Recall, F1-Score
# pada data validasi (split 80/20, SAMA dengan pipeline lama)
# ============================================================

import os
import time
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")
MODEL_PATH = os.path.join(BASE_DIR, "model.tflite")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_evaluasi")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 299
VALIDATION_SPLIT = 0.2

print("=" * 65)
print("EVALUASI MODEL.TFLITE")
print("=" * 65)

# ============================================================
# 1. LABELS
# ============================================================
labels = []
with open(LABELS_PATH, "r") as f:
    labels = [ln.strip() for ln in f.readlines() if ln.strip()]

label_to_idx = {name: i for i, name in enumerate(labels)}
print(f"Labels ({len(labels)}): {labels}")

# ============================================================
# 2. BUAT SET VALIDASI (sama seperti ImageDataGenerator)
#    validation_split=0.2 -> 20% FILE PERTAMA (urutan sorted) per kelas
# ============================================================
print("\nMembangun set validasi (20% pertama per kelas)...")

val_files = []   # path absolut
val_true = []    # indeks kelas

classes = sorted(d for d in os.listdir(DATASET_PATH)
                 if os.path.isdir(os.path.join(DATASET_PATH, d)))

for class_name in classes:
    class_dir = os.path.join(DATASET_PATH, class_name)
    idx = label_to_idx.get(class_name)
    if idx is None:
        print(f"  ! Kelas {class_name!r} tidak ada di labels.txt, dilewati.")
        continue

    all_files = []
    for root, _, fnames in os.walk(class_dir):
        for fn in sorted(fnames):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                all_files.append(os.path.join(root, fn))

    num_val = int(VALIDATION_SPLIT * len(all_files))
    selected = all_files[:num_val]
    val_files.extend(selected)
    val_true.extend([idx] * len(selected))
    print(f"  {class_name[:18]:<20} total={len(all_files):<4} validasi={num_val}")

val_true = np.array(val_true)
print(f"Total gambar validasi: {len(val_files)}")

# ============================================================
# 3. LOAD TFLITE
# ============================================================
print("\nMemuat model.tflite...")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

print(f"Input : {inp['shape']} {inp['dtype']}")
print(f"Output: {out['shape']} {out['dtype']}")

# ============================================================
# 4. PREDIKSI SEMUA GAMBAR VALIDASI
# ============================================================
print("\nMenjalankan prediksi... (sekitar 2-3 menit)")
t_start = time.time()

y_pred = np.zeros(len(val_files), dtype=int)
y_proba = np.zeros((len(val_files), len(labels)), dtype=np.float32)

for i, fp in enumerate(val_files):
    img = Image.open(fp).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)

    if inp["dtype"] == np.uint8:
        arr = np.array(img, dtype=np.uint8)
    else:
        arr = np.array(img, dtype=np.float32) / 255.0

    arr = np.expand_dims(arr, axis=0)
    interpreter.set_tensor(inp["index"], arr)
    interpreter.invoke()
    proba = interpreter.get_tensor(out["index"])[0]

    y_proba[i] = proba
    y_pred[i] = int(np.argmax(proba))

    if (i + 1) % 100 == 0:
        elapsed = time.time() - t_start
        print(f"  {i+1}/{len(val_files)} ({elapsed:.0f}s)")

t_total = time.time() - t_start
print(f"Prediksi selesai dalam {t_total/60:.1f} menit")

# ============================================================
# 5. METRIK MANUAL (tanpa sklearn, biar terlihat rumusnya)
# ============================================================
print("\n" + "=" * 65)
print("PERHITUNGAN METRIK (dari Confusion Matrix)")
print("=" * 65)

n = len(labels)
cm = np.zeros((n, n), dtype=int)
for t, p in zip(val_true, y_pred):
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
    f1s[i] = 2 * precisions[i] * recalls[i] / (precisions[i] + recalls[i]) \
        if (precisions[i] + recalls[i]) > 0 else 0.0

accuracy = (cm.trace() / cm.sum()) if cm.sum() > 0 else 0.0

supports = cm.sum(axis=1).astype(float)
weighted_p = (precisions * supports).sum() / supports.sum()
weighted_r = (recalls * supports).sum() / supports.sum()
weighted_f1 = (f1s * supports).sum() / supports.sum()
macro_p = precisions.mean()
macro_r = recalls.mean()
macro_f1 = f1s.mean()

print(f"\n  Accuracy        : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  Precision (wgt) : {weighted_p:.4f}  ({weighted_p*100:.2f}%)")
print(f"  Recall (wgt)    : {weighted_r:.4f}  ({weighted_r*100:.2f}%)")
print(f"  F1-Score (wgt)  : {weighted_f1:.4f}  ({weighted_f1*100:.2f}%)")
print(f"  F1-Score (macro): {macro_f1:.4f}  ({macro_f1*100:.2f}%)")

# ============================================================
# 6. LAPORAN PER KELAS
# ============================================================
print("\n" + "=" * 65)
print("LAPORAN PER KELAS")
print("=" * 65)
print(f"{'Kelas':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
print("-" * 50)
for i in range(n):
    print(f"{labels[i][:12]:<12} {precisions[i]:>10.4f} {recalls[i]:>8.4f} "
          f"{f1s[i]:>8.4f} {int(supports[i]):>8}")
print("-" * 50)
print(f"{'AVG WEIGHTED':<12} {weighted_p:>10.4f} {weighted_r:>8.4f} {weighted_f1:>8.4f} {int(supports.sum()):>8}")
print(f"{'AVG MACRO':<12} {macro_p:>10.4f} {macro_r:>8.4f} {macro_f1:>8.4f}")

# ============================================================
# 7. SIMPAN HASIL
# ============================================================
result_path = os.path.join(OUTPUT_DIR, "hasil_evaluasi_tflite.txt")
with open(result_path, "w", encoding="utf-8") as f:
    f.write("=" * 55 + "\n")
    f.write("         EVALUASI MODEL.TFLITE\n")
    f.write(f"   ({len(val_files)} gambar validasi)\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"  Accuracy        : {accuracy:.4f}  ({accuracy*100:.2f}%)\n")
    f.write(f"  Precision (wgt) : {weighted_p:.4f}  ({weighted_p*100:.2f}%)\n")
    f.write(f"  Recall (wgt)    : {weighted_r:.4f}  ({weighted_r*100:.2f}%)\n")
    f.write(f"  F1-Score (wgt)  : {weighted_f1:.4f}  ({weighted_f1*100:.2f}%)\n")
    f.write(f"  F1-Score (macro): {macro_f1:.4f}  ({macro_f1*100:.2f}%)\n\n")
    f.write("=" * 55 + "\n")
    f.write("   LAPORAN PER KELAS\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"{'Kelas':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}\n")
    f.write("-" * 50 + "\n")
    for i in range(n):
        f.write(f"{labels[i][:12]:<12} {precisions[i]:>10.4f} {recalls[i]:>8.4f} "
                f"{f1s[i]:>8.4f} {int(supports[i]):>8}\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'AVG WEIGHTED':<12} {weighted_p:>10.4f} {weighted_r:>8.4f} {weighted_f1:>8.4f}\n")
    f.write(f"{'AVG MACRO':<12} {macro_p:>10.4f} {macro_r:>8.4f} {macro_f1:>8.4f}\n")

print(f"\nHasil tersimpan: {result_path}")

# ============================================================
# 8. GRAFIK
# ============================================================
short = [f"GMB {i+1}" if i < n-1 else "GMB TRI" for i in range(n)]

# Confusion Matrix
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
plt.title(f"Confusion Matrix TFLite (Accuracy {accuracy*100:.2f}%)")
plt.colorbar(im, fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "tflite_confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()

# Bar chart per kelas
x = np.arange(n)
w = 0.25
plt.figure(figsize=(16, 6))
plt.bar(x - w, precisions, w, label="Precision", color="steelblue", alpha=0.9)
plt.bar(x, recalls, w, label="Recall", color="salmon", alpha=0.9)
plt.bar(x + w, f1s, w, label="F1-Score", color="mediumseagreen", alpha=0.9)
plt.xticks(x, short, rotation=45, ha="right")
plt.ylabel("Score")
plt.title(f"Precision, Recall, F1-Score per Kelas (TFLite) - F1 {weighted_f1*100:.2f}%")
plt.legend()
plt.ylim(0, 1.15)
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "tflite_metrik_per_kelas.png"), dpi=150, bbox_inches="tight")
plt.close()

print("Grafik tersimpan:")
print("  - output_evaluasi/tflite_confusion_matrix.png")
print("  - output_evaluasi/tflite_metrik_per_kelas.png")

print("\n" + "=" * 65)
print("CATATAN: Learning Rate TIDAK tersimpan di model.tflite.")
print("LR adalah hyperparameter training (bukan bagian model).")
print("Nilai LR ada di script training Anda (mis. xception_90plus.py:")
print("Tahap 1: 1e-3 | Tahap 2: 3e-5 | Tahap 3: 1e-6).")
print("=" * 65)
