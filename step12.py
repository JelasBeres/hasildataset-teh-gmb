# ============================================================
# STEP 12
# LOSS FUNCTION - MENGUKUR KESALAHAN MODEL
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 12")
print("LOSS FUNCTION - MENGUKUR KESALAHAN MODEL")
print("=" * 80)

print("""
Setelah model memprediksi (softmax),
kita perlu mengukur:

SEBERAPA SALAH prediksi dibanding label asli?

Alat pengukurnya disebut:

LOSS FUNCTION (FUNGSI KERUGIAN)

Semakin kecil loss -> model semakin BAGUS.
Semakin besar loss -> model semakin SALAH.

Loss adalah TARGET yang coba DITURUNKAN
selama training (melalui optimizer).
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# CONTOH
# ============================================================

print("=" * 80)
print("CONTOH KECIL: 3 KELAS")
print("=" * 80)

print("""
Misalkan label asli gambar adalah KELAS 0.

Label asli (one-hot encoding):

  [1, 0, 0]

(1 di posisi kelas yang benar, 0 di tempat lain)
""")

y_true = np.array([1.0, 0.0, 0.0])

# Kasus A: prediksi bagus
pred_good = np.array([0.90, 0.07, 0.03])

# Kasus B: prediksi sedang
pred_mid = np.array([0.60, 0.30, 0.10])

# Kasus C: prediksi buruk (sangat yakin tapi SALAH)
pred_bad = np.array([0.01, 0.97, 0.02])

print("Prediksi A (bagus) :", pred_good)
print("Prediksi B (sedang):", pred_mid)
print("Prediksi C (buruk) :", pred_bad)

input("\nTekan ENTER menghitung loss...")

# ============================================================
# CATEGORICAL CROSSENTROPY
# ============================================================

print("=" * 80)
print("CATEGORICAL CROSSENTROPY")
print("=" * 80)

print("""
Rumus:

  Loss = - sum( y_true_i * log(y_pred_i) )

Karena y_true hanya 1 di kelas yang benar,
rumusnya sederhana menjadi:

  Loss = - log( probabilitas kelas yang benar )
""")

def categorical_crossentropy(y_true, y_pred, eps=1e-12):
    return -np.sum(y_true * np.log(y_pred + eps))

loss_good = categorical_crossentropy(y_true, pred_good)
loss_mid  = categorical_crossentropy(y_true, pred_mid)
loss_bad  = categorical_crossentropy(y_true, pred_bad)

print("-" * 60)
print("Kasus A (prob benar 0.90):")
print(f"  Loss = -log(0.90) = {loss_good:.4f}")
print()
print("Kasus B (prob benar 0.60):")
print(f"  Loss = -log(0.60) = {loss_mid:.4f}")
print()
print("Kasus C (prob benar 0.01):")
print(f"  Loss = -log(0.01) = {loss_bad:.4f}")
print("-" * 60)

print("""
Interpretasi:

  Loss 0.1054  -> model sangat yakin dan BENAR
  Loss 0.5108  -> model kurang yakin
  Loss 4.6052  -> model sangat yakin tapi SALAH
                  (hukuman paling berat!)

Fungsi log memberi HUKUMAN BESAR
ketika model sangat yakin tapi ternyata salah.
""")

input("\nTekan ENTER melihat grafik loss vs probabilitas...")

p_vals = np.linspace(0.01, 1.0, 200)
loss_vals = -np.log(p_vals)

plt.figure(figsize=(8, 5))
plt.plot(p_vals, loss_vals, linewidth=2, color='crimson')
plt.xlabel("Probabilitas kelas yang benar")
plt.ylabel("Loss (-log(p))")
plt.title("Semakin Yakin & Benar -> Semakin Kecil Loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

input("\nTekan ENTER memahami FOCAL LOSS...")

# ============================================================
# FOCAL LOSS
# ============================================================

print("=" * 80)
print("FOCAL LOSS - DIPAKAI DI PROYEK ANDA")
print("=" * 80)

print("""
Masalah CROSSENTROPY:

Jika dataset tidak seimbang (banyak gambar GMB 1,
sedikit gambar GMB 9), model jadi MALAS belajar
kelas yang jarang muncul.

FOCAL LOSS memberi BOBOOT ekstra pada
contoh yang SULIT (probabilitas rendah).

Rumus:

  FocalLoss = - (1 - p)^gamma * log(p)

Faktor (1-p)^gamma:

  p = 0.99 (mudah, sudah benar)
      (1-0.99)^2 = 0.0001  -> loss hampir NOL

  p = 0.50 (sulit)
      (1-0.50)^2 = 0.25    -> loss masih dipertahankan
""")

gamma = 2.0

print("Perbandingan CrossEntropy vs Focal Loss (gamma=2):")
print("-" * 70)
print(f"{'p (benar)':>10} {'CE':>10} {'Focal':>10} {'Fokus':>20}")
print("-" * 70)

for p in [0.99, 0.90, 0.70, 0.50, 0.30, 0.10]:
    ce = -np.log(p)
    fl = -(1 - p)**gamma * np.log(p)
    keterangan = "contoh mudah" if p > 0.8 else ("contoh sedang" if p > 0.5 else "contoh SULIT")
    print(f"{p:>10.2f} {ce:>10.4f} {fl:>10.4f} {keterangan:>20}")

print("-" * 70)

print("""
Perhatikan!

Pada p = 0.10 (contoh sulit):
  CE   = 2.3026
  Focal = 1.8630  (masih besar)

Pada p = 0.99 (contoh mudah):
  CE   = 0.0101
  Focal = 0.000001  (hampir nol)

Focal Loss membuat model TIDAK "puas diri"
dengan contoh yang sudah mudah,
dan tetap fokus pada contoh yang sulit.
""")

input("\nTekan ENTER melihat grafik focal loss...")

plt.figure(figsize=(8, 5))

ce_curve = -np.log(p_vals)
fl_curve_g1 = -(1 - p_vals)**1 * np.log(p_vals)
fl_curve_g2 = -(1 - p_vals)**2 * np.log(p_vals)

plt.plot(p_vals, ce_curve, label="CrossEntropy (gamma=0)", linewidth=2)
plt.plot(p_vals, fl_curve_g1, label="Focal Loss (gamma=1)", linewidth=2)
plt.plot(p_vals, fl_curve_g2, label="Focal Loss (gamma=2)", linewidth=2)
plt.xlabel("Probabilitas kelas yang benar")
plt.ylabel("Loss")
plt.title("Focal Loss Menurunkan Bobot Contoh Mudah")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 12")
print("=" * 80)

print("""
1. LOSS mengukur kesalahan prediksi.

2. Categorical Crossentropy:
   Loss = -log(probabilitas kelas yang benar)

3. Loss BESAR jika model yakin tapi SALAH.

4. Focal Loss menambahkan faktor (1-p)^gamma
   untuk fokus pada contoh SULIT.

5. Script proyek Anda memakai focal loss:

   xception.py, evaluasi.py, xception_improved.py
   gamma = 2.0, alpha = 0.25 (atau 0.5)

6. Loss ini yang akan DITURUNKAN oleh optimizer
   (STEP 13: Optimizer & Learning Rate).
""")

print("STEP 12 SELESAI")
