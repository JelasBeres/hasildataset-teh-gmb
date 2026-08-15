# ============================================================
# STEP 17
# TRANSFER LEARNING DAN FINE-TUNING
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 17")
print("TRANSFER LEARNING DAN FINE-TUNING")
print("=" * 80)

print("""
Ini adalah langkah TERAKHIR dari pembelajaran kita.

Pertanyaan besarnya:

  Mengapa Xception bisa mengenal daun dengan cepat,
  padahal kita hanya punya ratusan gambar?

Jawabannya:

  TRANSFER LEARNING

Model TIDAK belajar dari nol.
Model MENERUSKAN pengetahuan yang sudah ada.
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# TRANSFER LEARNING
# ============================================================

print("=" * 80)
print("APA ITU TRANSFER LEARNING?")
print("=" * 80)

print("""
Xception sudah dilatih di dataset IMAGENET:

  1.4 juta gambar, 1000 kategori
  (kucing, anjing, mobil, makanan, ...)

Selama pelatihan itu, Xception belajar:

  - Mengenali TEPI
  - Mengenali TEKSTUR
  - Mengenali POLA
  - Mengenali bentuk-bentuk dasar

Pengetahuan ini SANGAT berguna untuk daun!
(daun juga punya tepi, tekstur, dan pola)

Jadi kita tidak perlu mengulang dari nol.

Kita pakai bobot 'imagenet' yang sudah jadi.
""")

input("\nTekan ENTER memahami FREEZE & TRAINABLE...")

# ============================================================
# FREEZE
# ============================================================

print("=" * 80)
print("FREEZE DAN TRAINABLE")
print("=" * 80)

print("""
Layer yang di-FREEZE = bobotnya TIDAK berubah saat training.

Bayangkan Xception punya ~133 layer.

  base_model.trainable = False
  -> SEMUA layer dikunci (bobot ImageNet dipertahankan)

  base_model.trainable = True
  for layer in base_model.layers[:-30]:
      layer.trainable = False
  -> 30 layer TERATAS dibuka, sisanya dikunci

Mengapa tidak dibuka semua sekaligus?

1. Layer awal mengenali fitur UMUM (tepi, tekstur).
   Fitur ini sama untuk gambar apa pun.
   Tidak perlu diubah.

2. Layer akhir lebih spesifik.
   Inilah yang disesuaikan dengan daun.
""")

input("\nTekan ENTER melihat STRATEGI 3 TAHAP...")

# ============================================================
# 3 TAHAP
# ============================================================

print("=" * 80)
print("STRATEGI 3 TAHAP (xception_90plus.py)")
print("=" * 80)

print("""
Script terbaik Anda (xception_90plus.py)
memakai 3 tahap bertahap:

+---------------------+-------------------------------------+
| TAHAP               | APA YANG DILATIH                     |
+---------------------+-------------------------------------+
| TAHAP 1             | HEAD saja (base model BEKU)          |
| lr = 1e-3           | Dense layer disesuaikan dulu         |
| 15 epoch            | ke 12 kelas daun                     |
+---------------------+-------------------------------------+
| TAHAP 2             | Head + 40 layer teratas di-unfreeze  |
| lr = 3e-5           | Fine-tune dengan langkah kecil       |
| 40 epoch            | (lr jauh lebih kecil)                |
+---------------------+-------------------------------------+
| TAHAP 3             | SEMUA layer dibuka                   |
| lr = 1e-6           | Ultra fine-tune yang sangat halus    |
| 15 epoch            | (lr paling kecil)                    |
+---------------------+-------------------------------------+
""")

print("""
LOGIKA DI BALIKNYA:

1. Tahap 1:
   Head (random) dilatih dulu dengan bobot beku.
   Model belajar "membaca" fitur ImageNet.

2. Tahap 2:
   Sebagian base dibuka.
   LR kecil agar tidak merusak pengetahuan lama.

3. Tahap 3:
   Semua dibuka, LR sangat kecil.
   Penyesuaian paling halus.

Pola learning rate:

  Tahap 1 : 1e-3  (paling besar - belajar cepat)
  Tahap 2 : 3e-5  (kecil - penyesuaian)
  Tahap 3 : 1e-6  (sangat kecil - polesan)
""")

input("\nTekan ENTER melihat semua resep anti-overfit...")

# ============================================================
# RESEP LENGKAP
# ============================================================

print("=" * 80)
print("RESEP LENGKAP PROYEK ANDA")
print("=" * 80)

print("""
Semua yang sudah kita pelajari, digabung:

1. DATA
   - flow_from_directory(dataset)
   - target_size=(299, 299)
   - batch_size=16
   - validation_split=0.2

2. AUGMENTASI
   rotation, zoom, flip, shear, brightness
   -> model melihat variasi tiap epoch

3. MODEL
   Xception(weights='imagenet', include_top=False)
   + GAP + BatchNorm + Dropout + Dense 256/128 + Softmax 12

4. LOSS
   Focal Loss (gamma=2.0, alpha=0.25)
   + label smoothing (di xception_90plus)

5. OPTIMIZER
   AdamW + learning rate bertahap (1e-3 -> 3e-5 -> 1e-6)
   + ReduceLROnPlateau

6. CLASS WEIGHT
   Kelas yang jarang muncul berbobot lebih besar

7. CALLBACK
   EarlyStopping + ModelCheckpoint (best_model)

8. EVALUASI
   Accuracy, Precision, Recall, F1-Score
   Confusion Matrix + 4 grafik ke output_evaluasi/
""")

input("\nTekan ENTER melihat LANGKAH SETELAH TRAINING...")

# ============================================================
# SETELAH TRAINING
# ============================================================

print("=" * 80)
print("LANGKAH SETELAH TRAINING")
print("=" * 80)

print("""
Setelah model terbaik didapat:

1. SAVE MODEL
   model.save("model.h5")

2. KONVERSI KE TFLITE
   TFLiteConverter -> model.tflite
   (model kecil untuk HP / aplikasi)

3. SIMPAN LABELS
   labels.txt (12 nama kelas)

4. PREDIKSI
   test_image.py
   - Muat model.tflite
   - Resize gambar 299x299, normalisasi
   - Dapat 12 probabilitas
   - Tampilkan kelas + confidence
""")

input("\nTekan ENTER melihat FLOWCHART KESELURUHAN...")

# ============================================================
# FLOWCHART
# ============================================================

print("=" * 80)
print("FLOWCHART KESELURUHAN PROYEK")
print("=" * 80)

print("""
  +-------------------------------------------------------+
  |                 PROYEK KLASIFIKASI DAUN                |
  |                        (Xception)                      |
  +-------------------------------------------------------+
  |                                                        |
  |  [1] Dataset gambar daun (12 kelas)                    |
  |       |                                                |
  |       v                                                |
  |  [2] Data Augmentation + split 80/20                   |
  |       |                                                |
  |       v                                                |
  |  [3] Xception (weights imagenet, include_top=False)    |
  |       |                                                |
  |       v                                                |
  |  [4] Head custom: GAP -> Dense -> Softmax(12)          |
  |       |                                                |
  |       v                                                |
  |  [5] Training 3 tahap (transfer learning)              |
  |       Focal Loss + AdamW + Class Weight                |
  |       EarlyStopping + ReduceLR + Checkpoint            |
  |       |                                                |
  |       v                                                |
  |  [6] Ambil bobot terbaik (best_model.keras)            |
  |       |                                                |
  |       +----------------+-----------------+             |
  |       v                v                 v             |
  |  [7] Evaluasi      [8] model.h5      [9] model.tflite  |
  |       |                                     |          |
  |       v                                     v          |
  |  [10] Confusion Matrix,               [11] test_image.py
  |       Precision, Recall, F1                prediksi    |
  |       -> output_evaluasi/                              |
  +-------------------------------------------------------+
""")

input("\nTekan ENTER melihat PENUTUP...")

# ============================================================
# PENUTUP
# ============================================================

print("=" * 80)
print("KESIMPULAN AKHIR - SEMUA YANG KAMU PELAJARI")
print("=" * 80)

print("""
STEP 01 - GAMBAR      : apa itu gambar, RGB, pixel
STEP 02 - NUMPY       : gambar adalah array angka
STEP 03 - NORMALISASI : pixel dibagi 255 -> 0..1
STEP 04 - TENSOR      : tambah dimensi batch (1,299,299,3)
STEP 05 - PATCH       : CNN ambil potongan kecil gambar
STEP 05 - KERNEL      : matriks kecil pencari pola
STEP 06 - KONVOLUSI   : patch x kernel -> feature map
STEP 07 - STRIDE/PAD  : geser & bingkai -> ukuran feature map
STEP 08 - AKTIVASI    : ReLU membuang nilai negatif
STEP 09 - POOLING     : mengecilkan, GAP di akhir
STEP 10 - DENSE       : flatten -> neuron -> logits
STEP 11 - SOFTMAX     : logits -> probabilitas
STEP 12 - LOSS        : mengukur kesalahan (focal loss)
STEP 13 - OPTIMIZER   : learning rate & Adam(W)
STEP 14 - EPOCH/BATCH : overfitting & pencegahannya
STEP 15 - EVALUASI    : confusion matrix, F1-score
STEP 16 - XCEPTION    : depthwise separable conv
STEP 17 - TRANSFER    : transfer learning & fine-tuning

Dari "gambar" sampai "F1-score dan learning rate",
kamu sudah memahami seluruh perjalanan proyek ini.

Selamat belajar dan terus eksperimen! 🎯
""")

print("=" * 80)
print("STEP 17 SELESAI")
print("SELESAI - SEMUA STEP TUTORIAL")
print("=" * 80)
