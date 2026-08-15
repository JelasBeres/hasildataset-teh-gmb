# ============================================================
# STEP 09
# POOLING - MENGECILKAN FEATURE MAP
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
print("STEP 09")
print("POOLING - MENGECILKAN FEATURE MAP")
print("=" * 80)

print("""
Blok CNN yang sesungguhnya:

  Konvolusi -> Aktivasi -> POOLING

Setelah konvolusi dan ReLU,
feature map masih berukuran besar.

Contoh: 224x224

Pooling mengecilkan feature map tanpa
membuang informasi yang paling penting.

Jenis pooling yang umum:

1. MAX POOLING   -> ambil nilai TERBESAR
2. AVERAGE POOLING -> ambil nilai RATA-RATA
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# CONTOH MATRIKS
# ============================================================

print("=" * 80)
print("CONTOH KECIL: MATRIKS 4x4")
print("=" * 80)

mat = np.array([
    [1, 3, 2, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
], dtype=np.float32)

print("Matriks 4x4:")
print(mat.astype(int))

print("""
Cara kerja pooling 2x2 stride 2:

1. Bagi matriks menjadi blok 2x2 yang TIDAK bertumpuk.
2. Setiap blok diwakili oleh SATU angka.
3. Hasilnya: matriks 2x2 (ukuran setengah).
""")

input("\nTekan ENTER melihat MAX POOLING...")

# ============================================================
# MAX POOLING MANUAL
# ============================================================

print("=" * 80)
print("MAX POOLING 2x2")
print("=" * 80)

print("""
Blok pertama (pojok kiri-atas):

  | 1  3 |
  | 5  6 |

Nilai terbesar = 6
""")

blocks = [
    ((0, 0), mat[0:2, 0:2]),
    ((0, 2), mat[0:2, 2:4]),
    ((2, 0), mat[2:4, 0:2]),
    ((2, 2), mat[2:4, 2:4]),
]

for (y, x), blok in blocks:
    nilai_max = np.max(blok)
    print(f"Blok di posisi ({y},{x}):")
    print(blok.astype(int))
    print(f"  -> MAX = {nilai_max}")
    print()

max_pool_manual = np.array([
    [np.max(mat[0:2, 0:2]), np.max(mat[0:2, 2:4])],
    [np.max(mat[2:4, 0:2]), np.max(mat[2:4, 2:4])],
])

print("Hasil MAX POOLING 2x2:")
print(max_pool_manual.astype(int))

print("""
Perhatikan:

- Ukuran turun dari 4x4 menjadi 2x2.
- Nilai terbesar di setiap blok dipertahankan.
- Inilah yang disebut MAX POOLING.
""")

input("\nTekan ENTER melihat AVERAGE POOLING...")

# ============================================================
# AVERAGE POOLING MANUAL
# ============================================================

print("=" * 80)
print("AVERAGE POOLING 2x2")
print("=" * 80)

print("""
Cara: jumlahkan semua nilai di blok, lalu bagi 4.

Blok pertama:

  (1 + 3 + 5 + 6) / 4 = 15 / 4 = 3.75
""")

avg_pool_manual = np.array([
    [np.mean(mat[0:2, 0:2]), np.mean(mat[0:2, 2:4])],
    [np.mean(mat[2:4, 0:2]), np.mean(mat[2:4, 2:4])],
])

print("Hasil AVERAGE POOLING 2x2:")
print(avg_pool_manual)

print("""
Perbedaan:

  MAX POOLING     -> menonjolkan fitur paling kuat
                     (umum dipakai di CNN)

  AVERAGE POOLING -> menghaluskan, merata-ratakan
                     (dipakai untuk GAP di akhir model)
""")

input("\nTekan ENTER menerapkan pooling ke gambar...")

# ============================================================
# TERAPKAN KE GAMBAR
# ============================================================

print("=" * 80)
print("TERAPKAN MAX POOLING KE GAMBAR")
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

def avg_pool(image_2d, size=2):
    h, w = image_2d.shape
    out_h, out_w = h // size, w // size
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            blok = image_2d[i*size:(i+1)*size, j*size:(j+1)*size]
            out[i, j] = np.mean(blok)
    return out

print("Ukuran gambar asli   :", gray_array.shape)

max_p1 = max_pool(gray_array, 2)
max_p2 = max_pool(gray_array, 4)

print("Setelah MAX POOL 2x2 :", max_p1.shape)
print("Setelah MAX POOL 4x4 :", max_p2.shape)

print("""
Setiap kali pooling, ukuran dibagi 2:

  224 -> 112 -> 56 -> 28 -> 14 -> 7

Ini membuat komputasi jauh lebih ringan,
tapi fitur penting tetap dipertahankan.
""")

input("\nTekan ENTER melihat visualisasi...")

plt.figure(figsize=(16, 4))

plt.subplot(1, 4, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original 224x224")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(max_p1, cmap="gray")
plt.title("MaxPool 2x2 -> 112x112")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(max_p2, cmap="gray")
plt.title("MaxPool 4x4 -> 56x56")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(avg_pool(gray_array, 2), cmap="gray")
plt.title("AvgPool 2x2 -> 112x112")
plt.axis("off")

plt.tight_layout()
plt.show()

# ============================================================
# GAP - GLOBAL AVERAGE POOLING
# ============================================================

print("=" * 80)
print("GAP - GLOBAL AVERAGE POOLING")
print("=" * 80)

print("""
Selain max/avg pooling biasa, ada satu lagi:

GLOBAL AVERAGE POOLING (GAP)

GAP merata-ratakan SELURUH feature map
menjadi SATU angka per channel.

Contoh pada Xception:

  Feature map akhir: 10x10x2048
  (2048 = jumlah channel/kernel)

  Setelah GAP: 1x1x2048 -> 2048 angka

GAP dipakai di Xception head Anda:

  GlobalAveragePooling2D()

Keuntungan GAP:

- Tanpa parameter tambahan
- Menggantikan Flatten (lebih hemat)
- Setiap angka mewakili "keberadaan" satu fitur
""")

input("\nTekan ENTER melihat contoh GAP...")

# ============================================================
# CONTOH GAP
# ============================================================

print("=" * 80)
print("CONTOH GAP PADA MATRIKS")
print("=" * 80)

map_kecil = np.array([
    [5, 8, 2, 1],
    [3, 9, 4, 6],
    [7, 2, 8, 5],
    [1, 6, 3, 7],
], dtype=np.float32)

print("Feature map kecil 4x4 (SATU channel):")
print(map_kecil.astype(int))
print(f"\nNilai rata-rata = {np.mean(map_kecil):.4f}")
print(f"Nilai maksimum  = {np.max(map_kecil):.1f}")
print(f"Nilai minimum   = {np.min(map_kecil):.1f}")

print("""
GAP = rata-rata seluruh nilai = satu angka.

Bayangkan Xception punya 2048 channel seperti ini.
Setelah GAP, kita mendapat vektor 2048 angka.
Vektor inilah yang menjadi input untuk Dense Layer.
""")

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 09")
print("=" * 80)

print("""
1. Pooling mengecilkan feature map (biasanya /2).

2. MAX POOLING  -> ambil nilai terbesar
   AVERAGE POOLING -> ambil rata-rata

3. Pooling membuat model:
   - Lebih cepat dan hemat memori
   - Lebih TAHAN terhadap pergeseran kecil objek

4. GAP (Global Average Pooling) meratakan seluruh
   feature map menjadi satu angka per channel.
   Ini dipakai di akhir Xception.

5. Blok CNN yang sesungguhnya:

   Konvolusi -> Aktivasi -> Pooling
   (diulang berkali-kali dengan jumlah channel naik)

Pada Step berikutnya kita belajar bagaimana
feature map diubah menjadi PREDIKSI:
FLATTEN dan DENSE LAYER.
""")

print("STEP 09 SELESAI")
