# ============================================================
# STEP 10
# FLATTEN DAN DENSE LAYER (FULLY CONNECTED)
# ============================================================

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PATH GAMBAR
# ============================================================

IMAGE_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\20260113_153057.jpg"

IMG_SIZE = 224

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 10")
print("FLATTEN DAN DENSE LAYER")
print("=" * 80)

print("""
Setelah melalui banyak blok:

  Konvolusi -> ReLU -> Pooling
  Konvolusi -> ReLU -> Pooling
  ...

Kita mendapat feature map 2D per channel.

Contoh: 7x7 x 2048

Masalah:

Dense Layer (neuron) hanya menerima VEKTOR 1D.

Jadi kita harus:

1. FLATTEN -> meratakan matriks 2D menjadi 1D
2. DENSE  -> menghubungkan semua angka ke neuron
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# FLATTEN
# ============================================================

print("=" * 80)
print("FLATTEN - MERATAKAN MATRIKS")
print("=" * 80)

fm = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
])

print("Feature map kecil 3x3:")
print(fm)

print("\nSetelah flatten:")
flat = fm.flatten()
print(flat)
print("Shape :", flat.shape)

print("""
Flatten hanya "memotong dan merentangkan"
matriks menjadi satu baris panjang.

Tidak ada perhitungan matematika.
Hanya perubahan bentuk (shape).
""")

input("\nTekan ENTER memahami DENSE LAYER...")

# ============================================================
# DENSE LAYER
# ============================================================

print("=" * 80)
print("APA ITU DENSE LAYER?")
print("=" * 80)

print("""
Dense Layer = lapisan neuron yang TERHUBUNG KE SEMUA
input sebelumnya.

Setiap neuron menghitung:

  z = (w1*x1 + w2*x2 + ... + wn*xn) + b

Lalu aktivasi:

  output = ReLU(z)

di mana:

  x  = input (misal hasil flatten)
  w  = BOBOT (belajar selama training)
  b  = BIAS (angka tambahan)
""")

input("\nTekan ENTER menghitung contoh manual...")

# ============================================================
# CONTOH MANUAL DENSE
# ============================================================

print("=" * 80)
print("CONTOH MANUAL DENSE LAYER")
print("=" * 80)

print("""
Contoh sederhana:

  Input x = [0.5, 1.5, 2.0]   (3 fitur)
  2 neuron di layer berikutnya
""")

x = np.array([0.5, 1.5, 2.0])

W = np.array([
    [1.0, 2.0, 3.0],    # bobot neuron 1
    [-1.0, 0.5, 2.0],   # bobot neuron 2
])

b = np.array([0.1, -0.2])

print("Bobot W (2 neuron x 3 input):")
print(W)
print("\nBias b:", b)

print("\n" + "-" * 60)
print("Perhitungan Neuron 1:")
print("z1 = 1.0*0.5 + 2.0*1.5 + 3.0*2.0 + 0.1")
print("   = 0.5 + 3.0 + 6.0 + 0.1")
z1 = np.dot(W[0], x) + b[0]
print(f"   = {z1}")

print("\nPerhitungan Neuron 2:")
print("z2 = -1.0*0.5 + 0.5*1.5 + 2.0*2.0 - 0.2")
print("   = -0.5 + 0.75 + 4.0 - 0.2")
z2 = np.dot(W[1], x) + b[1]
print(f"   = {z2}")
print("-" * 60)

z = np.array([z1, z2])

print("\nSetelah aktivasi ReLU:")
relu_z = np.maximum(z, 0)
print(relu_z)

print("""
Output layer:

  Neuron 1 : aktif (nilai besar) -> "fitur terdeteksi"
  Neuron 2 : 0 (nilai negatif dibuang)

Setiap Dense layer mencari KOMBINASI fitur
yang berguna untuk keputusan akhir.
""")

input("\nTekan ENTER melakukan simulasi lengkap...")

# ============================================================
# SIMULASI LENGKAP: GAMBAR -> PREDIKSI
# ============================================================

print("=" * 80)
print("SIMULASI LENGKAP: GAMBAR -> FITUR -> PREDIKSI")
print("=" * 80)

image = Image.open(IMAGE_PATH).convert("L")
image = image.resize((IMG_SIZE, IMG_SIZE))
gray_array = np.array(image)

def max_pool(image_2d, size=2):
    h, w = image_2d.shape
    out_h, out_w = h // size, w // size
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            blok = image_2d[i*size:(i+1)*size, j*size:(j+1)*size]
            out[i, j] = np.max(blok)
    return out

# Simulasikan pengecilan berulang: 224 -> 112 -> 56 -> 28 -> 14 -> 7
feature_map_kecil = gray_array.astype(np.float32)
print("Ukuran feature map di setiap lapisan:")
for step_n in range(4):
    feature_map_kecil = max_pool(feature_map_kecil, 2)
    print(f"  Pooling ke-{step_n+1} -> {feature_map_kecil.shape[0]}x{feature_map_kecil.shape[1]}")

print("\nContoh feature map 7x7 setelah pooling:")
print(feature_map_kecil.astype(int))

input("\nTekan ENTER melakukan flatten...")

flat_vec = feature_map_kecil.flatten()

print("=" * 80)
print("FLATTEN HASIL SIMULASI")
print("=" * 80)

print(f"Shape sebelum flatten : {feature_map_kecil.shape}")
print(f"Shape setelah flatten : {flat_vec.shape}")
print(f"Jumlah angka          : {flat_vec.size}")
print(f"Nilai max             : {flat_vec.max():.1f}")
print(f"Nilai min             : {flat_vec.min():.1f}")

print("""
Ingat!

Pada Xception yang sesungguhnya, feature map
berukuran 10x10x2048.

Setelah GAP menjadi 2048 angka,
lalu masuk ke Dense layer.

Di sini kita pakai flatten sederhana
agar konsepnya terlihat jelas.
""")

input("\nTekan ENTER mensimulasikan Dense ke 3 kelas...")

# ============================================================
# DENSE SIMULASI KE 3 KELAS
# ============================================================

print("=" * 80)
print("DENSE LAYER SIMULASI -> 3 KELAS")
print("=" * 80)

# Ambil sebagian vektor sebagai input (biar cepat)
x_input = (flat_vec[:20] - flat_vec[:20].mean()) / (flat_vec[:20].std() + 1e-8)
x_input = x_input.astype(np.float32)

np.random.seed(42)
W_sim = np.random.randn(3, x_input.size).astype(np.float32) * 0.1
b_sim = np.random.randn(3).astype(np.float32) * 0.1

z_sim = np.dot(W_sim, x_input) + b_sim

print("Simulasi 3 neuron (3 kelas), input 20 angka:")
print(f"  z (logits) = {np.round(z_sim, 3)}")
print(f"  Setelah ReLU = {np.round(np.maximum(z_sim, 0), 3)}")

print("""
Penjelasan:

- Setiap neuron mewakili SATU kelas (mis. GMB 1, GMB 2, ...)
- Logits adalah SKOR mentah sebelum probabilitas
- Nilai terbesar menunjukkan dugaan kelas
- (Softmax mengubah skor ini menjadi probabilitas - STEP 11)

Pada Xception asli, head Anda:

  GlobalAveragePooling2D()
  Dense(256, relu)
  Dense(128, relu)
  Dense(num_classes, softmax)
""")

input("\nTekan ENTER melihat visualisasi jaringan...")

plt.figure(figsize=(10, 6))

# Diagram jaringan sederhana
input_y = np.linspace(0, 1, 20)
hidden_y = np.linspace(0, 1, 6)
out_y = np.linspace(0, 1, 3)

for iy in input_y:
    for hy in hidden_y:
        plt.plot([0, 1], [iy, hy], color='steelblue', alpha=0.25, lw=0.7)
for hy in hidden_y:
    for oy in out_y:
        plt.plot([1, 2], [hy, oy], color='salmon', alpha=0.25, lw=0.7)

plt.scatter(np.zeros_like(input_y), input_y, s=80, color='steelblue', zorder=3, label='Input (flatten)')
plt.scatter(np.ones_like(hidden_y), hidden_y, s=80, color='salmon', zorder=3, label='Dense (neuron)')
plt.scatter(np.full_like(out_y, 2), out_y, s=80, color='mediumseagreen', zorder=3, label='Output (kelas)')

plt.title("Diagram Fully Connected (Dense) Layer", fontsize=13, fontweight='bold')
plt.xlim(-0.3, 2.3)
plt.xticks([0, 1, 2], ['Flatten', 'Dense Hidden', 'Output (Softmax)'])
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3)
plt.axis('off')
plt.tight_layout()
plt.show()

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 10")
print("=" * 80)

print("""
1. FLATTEN meratakan matriks 2D menjadi vektor 1D.

2. DENSE LAYER:
   z = W . x + b
   output = ReLU(z)

3. Bobot W dan bias b adalah yang DIPELAJARI
   selama training.

4. Setiap Dense layer mencari kombinasi fitur
   untuk keputusan akhir.

5. Output Dense (logits) akan diubah menjadi
   probabilitas oleh SOFTMAX (STEP 11).

Pada Step berikutnya: SOFTMAX dan PROBABILITAS.
Ini adalah output terakhir model Anda.
""")

print("STEP 10 SELESAI")
