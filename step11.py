# ============================================================
# STEP 11
# SOFTMAX - MENGUBAH SKOR MENJADI PROBABILITAS
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 11")
print("SOFTMAX - MENGUBAH SKOR MENJADI PROBABILITAS")
print("=" * 80)

print("""
Pada STEP 10, layer Dense terakhir menghasilkan LOGITS.

Logits adalah skor mentah.

Contoh (3 kelas):

  [2.0, 1.0, 0.1]

Masalah:

1. Logits bisa NEGATIF.
2. Skor belum menunjukkan "berapa persen yakin".

SOLUSI: SOFTMAX

Softmax mengubah logits menjadi PROBABILITAS:
- Semua nilai 0 sampai 1
- Jumlahnya PASTI 1 (100%)
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# RUMUS SOFTMAX
# ============================================================

print("=" * 80)
print("RUMUS SOFTMAX")
print("=" * 80)

print("""
  exp(z_i)
  ------------
  jumlah dari exp(z_j) untuk semua kelas j

Artinya:

1. Hitung e^z untuk setiap kelas.
2. Jumlahkan semuanya.
3. Bagi setiap e^z dengan jumlah tersebut.
""")

logits = np.array([2.0, 1.0, 0.1])

print("Logits (skor mentah):")
print(logits)

input("\nTekan ENTER menghitung langkah demi langkah...")

# ============================================================
# LANGKAH DEMI LANGKAH
# ============================================================

print("=" * 80)
print("LANGKAH 1: HITUNG e^z")
print("=" * 80)

exp_vals = np.exp(logits)

for z, e in zip(logits, exp_vals):
    print(f"  e^{z} = {e:.6f}")

print(f"\n  Jumlah = {exp_vals.sum():.6f}")

input("\nTekan ENTER melihat LANGKAH 2...")

print("=" * 80)
print("LANGKAH 2: BAGI DENGAN JUMLAH")
print("=" * 80)

probs = exp_vals / exp_vals.sum()

for i, (z, e, p) in enumerate(zip(logits, exp_vals, probs)):
    print(f"  Kelas {i}: e^{z} / {exp_vals.sum():.4f} = {p:.6f} = {p*100:.2f}%")

print(f"\n  Jumlah probabilitas = {probs.sum():.6f}  (harus 1.000000)")

print("""
Interpretasi:

  Kelas 0 : 65.90%   <-- probabilitas TERTINGGI
  Kelas 1 : 24.24%
  Kelas 2 :  9.86%

Model paling yakin dengan KELAS 0.
Prediksi = argmax = Kelas 0.
""")

input("\nTekan ENTER melihat KENAPA pakai exp...")

# ============================================================
# KENAPA EXP
# ============================================================

print("=" * 80)
print("KENAPA PAKAI exp?")
print("=" * 80)

print("""
1. exp mengubah nilai negatif menjadi POSITIF.

   e^-2 = 0.135 (tetap positif)

2. exp memperbesar perbedaan.

   Logits [2.0, 1.0, 0.1] hampir sama.
   Setelah exp: [7.39, 2.72, 1.11]
   Perbedaannya menjadi jauh lebih jelas.

3. Sifat matematis exp memudahkan pelatihan.
""")

input("\nTekan ENTER melihat masalah stabilitas...")

# ============================================================
# STABILITAS NUMERIK
# ============================================================

print("=" * 80)
print("MASALAH STABILITAS NUMERIK")
print("=" * 80)

print("""
Bagaimana jika logits sangat besar?

  z = [1000, 999, 998]

  e^1000 = ANGKA SANGAT BESAR (overflow)
  Python akan ERROR.

SOLUSI: kurangi logits dengan nilai maksimumnya.

  z - max(z) = [0, -1, -2]

  e^0 = 1, e^-1 = 0.368, e^-2 = 0.135

Hasil probabilitasnya TETAP SAMA,
tapi tidak terjadi overflow.
""")

big_logits = np.array([1000.0, 999.0, 998.0])
z_stable = big_logits - np.max(big_logits)
exp_stable = np.exp(z_stable)
p_stable = exp_stable / exp_stable.sum()

print("Logits asli    :", big_logits.astype(int))
print("Logits - max   :", z_stable.astype(int))
print("exp            :", np.round(exp_stable, 6))
print("Probabilitas   :", np.round(p_stable, 6))
print("Jumlah         :", p_stable.sum())

print("""
Rumus stabil yang dipakai di kode nyata:

  exp(z - max(z)) / sum(exp(z - max(z)))
""")

input("\nTekan ENTER mensimulasikan 12 kelas...")

# ============================================================
# SIMULASI 12 KELAS
# ============================================================

print("=" * 80)
print("SIMULASI SOFTMAX 12 KELAS (SEPERTI PROYEK ANDA)")
print("=" * 80)

np.random.seed(7)
logits_12 = np.random.randn(12)

logits_12 = logits_12 - np.max(logits_12)
exp_12 = np.exp(logits_12)
probs_12 = exp_12 / exp_12.sum()

labels_12 = [f"GMB {i+1}" for i in range(11)] + ["GMB TRI"]

print(f"{'Kelas':<10} {'Logits':>10} {'Probabilitas':>14}")
print("-" * 40)
for i, (lg, p) in enumerate(zip(logits_12, probs_12)):
    print(f"{labels_12[i]:<10} {lg:>10.4f} {p*100:>13.2f}%")

pred = int(np.argmax(probs_12))

print("-" * 40)
print(f"Prediksi : {labels_12[pred]} (probabilitas {probs_12[pred]*100:.2f}%)")
print(f"Jumlah   : {probs_12.sum():.6f}")

print("""
Inilah yang terjadi di model Xception Anda!

Layer output:

  Dense(12, activation='softmax')

menghasilkan 12 probabilitas yang jumlahnya 1.
Prediksi akhir diambil dari nilai terbesar (argmax).
""")

input("\nTekan ENTER melihat visualisasi...")

plt.figure(figsize=(10, 5))

x_pos = np.arange(12)
bars = plt.bar(x_pos, probs_12, color=['mediumseagreen' if i == pred else 'steelblue' for i in range(12)])
plt.xticks(x_pos, labels_12, rotation=45, ha='right')
plt.ylabel("Probabilitas")
plt.title("Output Softmax (12 Kelas)")
plt.ylim(0, 0.5)

for bar, p in zip(bars, probs_12):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{p*100:.1f}%", ha='center', fontsize=8)

plt.tight_layout()
plt.show()

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 11")
print("=" * 80)

print("""
1. Softmax mengubah logits menjadi probabilitas.

2. Rumus:
   p_i = e^z_i / sum(e^z_j)

3. Properti penting:
   - Semua nilai antara 0 dan 1
   - Jumlah total = 1

4. Untuk stabilitas, kurangi max terlebih dahulu.

5. Prediksi = argmax (probabilitas terbesar).

6. Inilah output model yang Anda lihat di
   test_image.py:

   [GMB 1] : 0.05%
   [GMB 2] : 92.30%  <-- PREDIKSI
   ...

Pada Step berikutnya kita belajar bagaimana
mengukur KESALAHAN prediksi: LOSS FUNCTION.
""")

print("STEP 11 SELESAI")
