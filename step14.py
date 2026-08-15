# ============================================================
# STEP 14
# EPOCH, BATCH SIZE, DAN OVERFITTING
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 14")
print("EPOCH, BATCH SIZE, DAN OVERFITTING")
print("=" * 80)

print("""
Kita sudah belajar bagaimana model memperbaiki diri
per LANGKAH (optimizer + learning rate).

Sekarang kita pelajari skala yang lebih besar:

1. BATCH  -> berapa gambar diproses per langkah
2. EPOCH  -> satu putaran penuh seluruh data training
3. OVERFITTING -> model hafal, bukan belajar
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# BATCH DAN EPOCH
# ============================================================

print("=" * 80)
print("BATCH DAN EPOCH")
print("=" * 80)

total_gambar = 800
batch_size = 16

steps_per_epoch = int(np.ceil(total_gambar / batch_size))

print(f"Contoh proyek Anda (kira-kira):")
print(f"  Total gambar training : {total_gambar}")
print(f"  Batch size            : {batch_size}")
print(f"  Langkah per epoch     : {total_gambar} / {batch_size} = {steps_per_epoch}")
print(f"  Epoch (max)           : 50 - 80")

print("""
PENJELASAN:

1. BATCH
   Model TIDAK memproses 800 gambar sekaligus
   (memori komputer tidak cukup).

   Model memproses 16 gambar -> update bobot
   -> 16 gambar lagi -> update bobot -> ...

2. EPOCH
   Setelah 50 langkah (800 gambar selesai),
   itu disebut SATU EPOCH.

   Proses diulang sampai epoch terakhir.

3. GAMBARAN:
   Epoch 1: [16][16][16]... (50 langkah)
   Epoch 2: [16][16][16]... (50 langkah)
   ...
   Epoch 80: selesai
""")

input("\nTekan ENTER memahami OVERFITTING...")

# ============================================================
# OVERFITTING
# ============================================================

print("=" * 80)
print("APA ITU OVERFITTING?")
print("=" * 80)

print("""
OVERFITTING = model HAFAL data training,
tapi GAGAL pada data baru (validasi).

Gejalanya:

  Accuracy TRAIN  : 99% (hafal)
  Accuracy VALID  : 70% (gagal generalisasi)

Semakin lama training,
loss train terus turun,
tapi loss validasi malah NAIK.

Model "menghafal suara" sampai akhirnya
salah pada ujian sesungguhnya.
""")

input("\nTekan ENTER melihat simulasi kurva overfitting...")

# ============================================================
# SIMULASI KURVA
# ============================================================

epochs = np.arange(1, 41)

train_acc = 0.50 + 0.50 * (1 - np.exp(-epochs / 6))

penalty = np.maximum(0, epochs - 15) * 0.011
val_acc = train_acc - 0.03 - penalty
val_acc = np.clip(val_acc, 0, 1)

train_loss = 2.0 * np.exp(-epochs / 8) + 0.02
val_loss = train_loss + 0.15 * np.maximum(0, epochs - 12)**2 / 200

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, label="Train Accuracy", color='steelblue', linewidth=2)
plt.plot(epochs, val_acc, label="Validasi Accuracy", color='tomato', linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("GEJALA OVERFITTING: Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, label="Train Loss", color='steelblue', linewidth=2)
plt.plot(epochs, val_loss, label="Validasi Loss", color='tomato', linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GEJALA OVERFITTING: Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("""
Perhatikan kurva di atas!

1. Accuracy:
   Train naik terus -> 99%
   Validasi naik, lalu TURUN setelah epoch ~15

2. Loss:
   Train turun terus
   Validasi turun, lalu NAIK setelah epoch ~12

Titik di mana validasi mulai memburuk
adalah awal OVERFITTING.
Model berhenti di titik itu.
""")

input("\nTekan ENTER melihat UNDERFITTING...")

# ============================================================
# UNDERFITTING
# ============================================================

print("=" * 80)
print("UNDERFITTING")
print("=" * 80)

print("""
Kebalikan dari overfitting:

UNDERFITTING = model TIDAK cukup belajar.

Gejalanya:

  Accuracy TRAIN : 55% (masih rendah)
  Accuracy VALID : 50% (juga rendah)

Penyebab:

- Terlalu sedikit epoch
- Learning rate terlalu kecil
- Model terlalu sederhana
- Data terlalu sedikit / tidak seimbang
""")

input("\nTekan ENTER melihat ANTI OVERFITTING...")

# ============================================================
# ANTI OVERFITTING
# ============================================================

print("=" * 80)
print("CARA MENCEGAH OVERFITTING (DIPAKAI DI PROYEK ANDA)")
print("=" * 80)

print("""
1. VALIDATION SPLIT (validation_split=0.2)
   20% data dicadangkan untuk validasi.
   Model tidak pernah melihatnya saat training.

2. DATA AUGMENTATION
   Gambar diputar, digeser, di-zoom, di-flip,
   diubah kecerahan tiap epoch.
   => Model melihat variasi, bukan gambar sama.
   => Lebih tahan (tidak hafal).

3. DROPOUT
   Sebagian neuron diacak dinonaktifkan per langkah.
   Model tidak boleh bergantung pada neuron tertentu.

4. L2 REGULARIZATION (kernel_regularizer=l2)
   Bobot besar dihukum.
   Bobot menjadi kecil dan sederhana.

5. EARLY STOPPING
   Berhenti otomatis saat validasi mulai memburuk.
   patience=10-15 epoch.
   restore_best_weights=True mengembalikan bobot terbaik.

6. REDUCE LR ON PLATEAU
   LR diperkecil saat model macet.

7. CLASS WEIGHT
   Kelas yang jarang muncul diberi bobot lebih besar.
""")

input("\nTekan ENTER melihat class weight...")

# ============================================================
# CLASS WEIGHT
# ============================================================

print("=" * 80)
print("CLASS WEIGHT - MENANGANI DATA TIDAK SEIMBANG")
print("=" * 80)

print("""
Misalkan:

  Kelas GMB 1 : 150 gambar
  Kelas GMB 9 : 20 gambar

Model cenderung "mudah" menebak kelas yang banyak.

CLASS WEIGHT memberi bobot pada LOSS:

  Kelas GMB 9 diberi bobot 2.8
  Artinya error pada GMB 9 dihitung 2.8x lipat.

Script Anda:

  evaluasi.py -> manual:
    GMB 2: 2.0, GMB 4: 3.0, GMB 9: 2.8, GMB 10: 3.2

  xception_improved.py / xception_90plus.py -> otomatis:
    compute_class_weight(class_weight='balanced')
""")

input("\nTekan ENTER melihat hubungan dengan script Anda...")

# ============================================================
# HUBUNGAN SCRIPT
# ============================================================

print("=" * 80)
print("SEMUA KONSEP DI SCRIPT ANDA")
print("=" * 80)

print("""
train.py & evaluasi.py:

  flow_from_directory(dataset, batch_size=16)

  -> EPOCHS = 50 (train.py) / 80 (evaluasi.py)

  -> EarlyStopping(monitor='val_accuracy',
                   patience=10, restore_best_weights=True)

  -> ReduceLROnPlateau(factor=0.3, patience=5)

xception_90plus.py:

  3 tahap, masing-masing dengan epoch sendiri,
  dan EarlyStopping di setiap tahap.
""")

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 14")
print("=" * 80)

print("""
1. BATCH  : jumlah gambar per langkah update bobot.
   EPOCH  : satu putaran penuh seluruh data training.

2. OVERFITTING : hafal training, gagal di validasi.
   Ciri: val loss naik setelah turun.

3. UNDERFITTING : belum cukup belajar.
   Ciri: accuracy train dan validasi sama-sama rendah.

4. Pencegah overfitting:
   validasi split, augmentasi, dropout, L2,
   early stopping, reduce LR, class weight.

5. Target training yang ideal:
   loss train TURUN, loss validasi TURUN,
   keduanya berhenti di titik yang baik.

Pada Step berikutnya kita belajar bagaimana
mengukur hasil akhir: EVALUASI MODEL
(Confusion Matrix, Precision, Recall, F1-Score).
""")

print("STEP 14 SELESAI")
