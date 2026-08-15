# ============================================================
# STEP 15
# EVALUASI MODEL - CONFUSION MATRIX, PRECISION, RECALL, F1
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 15")
print("EVALUASI MODEL")
print("CONFUSION MATRIX, PRECISION, RECALL, F1-SCORE")
print("=" * 80)

print("""
Setelah training selesai, kita perlu menjawab:

  SEBERAPA BAGUS model sebenarnya?

Accuracy saja TIDAK cukup.

Misal 90% gambar adalah GMB 1.
Model menebak semua "GMB 1" -> accuracy 90%!
Tapi model TIDAK bisa membedakan kelas lain.

Karena itu kita pakai metrik yang lebih lengkap:

- Confusion Matrix
- Precision
- Recall
- F1-Score
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# CONTOH KECIL
# ============================================================

print("=" * 80)
print("CONTOH KECIL: 2 KELAS, 20 GAMBAR")
print("=" * 80)

# Kelas A (indeks 0) dan Kelas B (indeks 1)
# 10 gambar A, 10 gambar B
y_true = np.array([0]*10 + [1]*10)

# Prediksi model:
# 7 A benar, 3 A salah jadi B
# 2 B salah jadi A, 8 B benar
y_pred = np.array([0,0,0,0,0,0,0,1,1,1, 0,0,1,1,1,1,1,1,1,1])

print("Label asli :", y_true)
print("Prediksi   :", y_pred)

print("""
Artinya:

  Aktual A : 10 gambar -> 7 benar, 3 salah
  Aktual B : 10 gambar -> 8 benar, 2 salah
""")

input("\nTekan ENTER menyusun confusion matrix...")

# ============================================================
# CONFUSION MATRIX
# ============================================================

print("=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

# Hitung komponen
TP_A = int(np.sum((y_true == 0) & (y_pred == 0)))   # A benar
FN_A = int(np.sum((y_true == 0) & (y_pred == 1)))   # A salah jadi B
FP_A = int(np.sum((y_true == 1) & (y_pred == 0)))   # B salah jadi A
TN_A = int(np.sum((y_true == 1) & (y_pred == 1)))   # B benar

cm = np.array([[TP_A, FN_A], [FP_A, TN_A]])

print("Confusion Matrix:")
print("(baris = aktual, kolom = prediksi)")
print()
print(f"{'':>12} {'Prediksi A':>12} {'Prediksi B':>12}")
print("-" * 38)
print(f"{'Aktual A':>12} {TP_A:>12} {FN_A:>12}")
print(f"{'Aktual B':>12} {FP_A:>12} {TN_A:>12}")
print("-" * 38)

print("""
Definisi untuk kelas A:

  TP (True Positive)  = A benar ditebak A
  FN (False Negative) = A salah ditebak B
  FP (False Positive) = B salah ditebak A
  TN (True Negative)  = B benar ditebak B
""")

input("\nTekan ENTER menghitung PRECISION & RECALL...")

# ============================================================
# PRECISION RECALL
# ============================================================

print("=" * 80)
print("PRECISION DAN RECALL")
print("=" * 80)

prec_A = TP_A / (TP_A + FP_A)
rec_A  = TP_A / (TP_A + FN_A)

prec_B = TN_A / (TN_A + FN_A)
rec_B  = TN_A / (TN_A + FP_A)

print("Kelas A:")
print(f"  Precision = TP/(TP+FP) = {TP_A}/{TP_A+FP_A} = {prec_A:.4f}")
print(f"  Recall    = TP/(TP+FN) = {TP_A}/{TP_A+FN_A} = {rec_A:.4f}")
print()
print("Kelas B:")
print(f"  Precision = TN/(TN+FN) = {TN_A}/{TN_A+FN_A} = {prec_B:.4f}")
print(f"  Recall    = TN/(TN+FP) = {TN_A}/{TN_A+FP_A} = {rec_B:.4f}")

print("""
INTUISI:

PRECISION = dari semua yang ditebak A, berapa yang benar?

  Jika model sering salah menuduh -> precision rendah.

RECALL = dari semua A yang asli, berapa yang tertangkap?

  Jika banyak A yang terlewat -> recall rendah.
""")

input("\nTekan ENTER menghitung F1-SCORE...")

# ============================================================
# F1
# ============================================================

print("=" * 80)
print("F1-SCORE")
print("=" * 80)

print("""
F1 menggabungkan precision dan recall menjadi SATU angka.

Rumus:

  F1 = 2 * (Precision * Recall) / (Precision + Recall)

F1 tinggi hanya jika precision DAN recall
keduanya tinggi.
""")

f1_A = 2 * (prec_A * rec_A) / (prec_A + rec_A)
f1_B = 2 * (prec_B * rec_B) / (prec_B + rec_B)

print("Kelas A:")
print(f"  F1 = 2 * ({prec_A:.4f} * {rec_A:.4f}) / ({prec_A:.4f} + {rec_A:.4f})")
print(f"     = {f1_A:.4f}")
print()
print("Kelas B:")
print(f"  F1 = 2 * ({prec_B:.4f} * {rec_B:.4f}) / ({prec_B:.4f} + {rec_B:.4f})")
print(f"     = {f1_B:.4f}")

input("\nTekan ENTER menghitung rata-rata...")

# ============================================================
# MACRO VS WEIGHTED
# ============================================================

print("=" * 80)
print("MACRO vs WEIGHTED AVERAGE")
print("=" * 80)

acc = (TP_A + TN_A) / 20

macro_prec = (prec_A + prec_B) / 2
macro_rec  = (rec_A + rec_B) / 2
macro_f1   = (f1_A + f1_B) / 2

# Weighted: rata-rata dengan bobot jumlah sampel per kelas
weighted_prec = (10 * prec_A + 10 * prec_B) / 20
weighted_rec  = (10 * rec_A + 10 * rec_B) / 20
weighted_f1   = (10 * f1_A + 10 * f1_B) / 20

print(f"Accuracy           : {acc:.4f}")
print()
print(f"MACRO (tiap kelas dihitung sama):")
print(f"  Precision = {macro_prec:.4f}")
print(f"  Recall    = {macro_rec:.4f}")
print(f"  F1-Score  = {macro_f1:.4f}")
print()
print(f"WEIGHTED (dibobot jumlah sampel):")
print(f"  Precision = {weighted_prec:.4f}")
print(f"  Recall    = {weighted_rec:.4f}")
print(f"  F1-Score  = {weighted_f1:.4f}")

print("""
Script Anda memakai average='weighted':

  precision_score(y_true, y_pred, average='weighted')
  recall_score(...)
  f1_score(...)

xception_90plus.py juga menghitung macro:

  F1-Score (Macro) dan F1-Score (Weighted)

Keduanya valid; weighted lebih cocok jika
jumlah sampel per kelas tidak seimbang.
""")

input("\nTekan ENTER melihat visualisasi confusion matrix...")

plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues", aspect="auto")
plt.colorbar()

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]),
                 ha="center", va="center",
                 fontsize=20, color="white" if cm[i, j] > 3 else "black")

plt.xticks([0, 1], ["Prediksi A", "Prediksi B"])
plt.yticks([0, 1], ["Aktual A", "Aktual B"])
plt.title("Confusion Matrix Contoh", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

input("\nTekan ENTER melihat evaluasi di proyek Anda...")

# ============================================================
# EVALUASI DI PROYEK
# ============================================================

print("=" * 80)
print("EVALUASI DI PROYEK ANDA")
print("=" * 80)

print("""
Script train.py / evaluasi.py menyimpan:

  output_evaluasi/
    1_confusion_matrix.png    -> matriks 12x12
    2_accuracy_loss.png       -> kurva train vs validasi
    3_precision_recall_f1.png -> per kelas (12 kelas)
    4_ringkasan_metrik.png    -> 4 metrik utama
    hasil_evaluasi.txt        -> laporan per kelas
    labels.txt                -> nama 12 kelas

Kelas Anda (12):

  GMB 1 ... GMB 10, lalu GMB TRI
  (dan beberapa folder backup hasil percobaan)
""")

try:
    import os
    path_txt = os.path.join("output_evaluasi", "hasil_evaluasi.txt")
    if os.path.exists(path_txt):
        print(f"\nMembaca hasil evaluasi terakhir: {path_txt}")
        print("=" * 55)
        with open(path_txt, "r") as f:
            print(f.read())
    else:
        print("\n(Belum ada file hasil_evaluasi.txt di folder ini.)")
except Exception as e:
    print("\n(Gagal membaca file evaluasi:", e, ")")

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 15")
print("=" * 80)

print("""
1. CONFUSION MATRIX menampilkan benar/salah per kelas.

2. PRECISION = ketepatan tebakan.
   RECALL    = kelengkapan penangkapan.

3. F1-SCORE = gabungan precision & recall.
   F1 = 2*P*R / (P+R)

4. Rata-rata:
   - MACRO   : semua kelas dihitung sama
   - WEIGHTED: dibobot jumlah sampel kelas

5. F1-Score adalah metrik utama proyek Anda
   untuk mengukur model Xception.

Pada Step berikutnya kita masuk ke JANTUNG
proyek Anda: ARSITEKTUR XCEPTION.
""")

print("STEP 15 SELESAI")
