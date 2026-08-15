# ============================================================
# STEP 07
# STRIDE DAN PADDING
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
print("STEP 07")
print("STRIDE DAN PADDING")
print("=" * 80)

print("""
Pada STEP 06 kita belajar konvolusi dengan:

- Geser kernel 1 pixel setiap langkah (stride = 1)
- Tidak menambah nol di tepi gambar

Sekarang kita pelajari dua hal penting:

1. STRIDE  -> seberapa jauh kernel digeser setiap langkah

2. PADDING -> jumlah lapisan NOL yang ditambahkan
              di tepi gambar

Kedua hal ini menentukan UKURAN feature map.
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# CONTOH KECIL
# ============================================================

print("=" * 80)
print("CONTOH KECIL: GAMBAR 5x5 DENGAN TEPI VERTIKAL")
print("=" * 80)

print("""
Agar mudah, kita buat gambar kecil 5x5.
Gambar ini dibagi dua:

  Kiri  = hitam (0)
  Kanan = putih (255)

Artinya di tengah gambar ada TEPI VERTIKAL yang jelas.
""")

small_img = np.array([
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
    [0, 0, 0, 255, 255],
], dtype=np.float32)

print("Gambar 5x5:")
print(small_img.astype(int))

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=np.float32)

print("\nKernel Vertical Edge 3x3:")
print(kernel.astype(int))

input("\nTekan ENTER melihat KONVOLUSI dengan STRIDE 1...")

# ============================================================
# FUNGSI KONVOLUSI (DENGAN STRIDE & PADDING)
# ============================================================

def convolve2d(image_2d, kernel, stride=1, padding=0):
    h, w = image_2d.shape
    kh, kw = kernel.shape

    if padding > 0:
        image_pad = np.pad(image_2d, padding, mode='constant')
    else:
        image_pad = image_2d

    out_h = (h - kh + 2 * padding) // stride + 1
    out_w = (w - kw + 2 * padding) // stride + 1

    out = np.zeros((out_h, out_w), dtype=np.float32)

    for i in range(out_h):
        for j in range(out_w):
            y = i * stride
            x = j * stride
            patch = image_pad[y:y + kh, x:x + kw]
            out[i, j] = np.sum(patch * kernel)

    return out

# ============================================================
# STRIDE 1
# ============================================================

print("=" * 80)
print("STRIDE 1 (geser 1 pixel setiap langkah)")
print("=" * 80)

print("""
Rumus ukuran output:

  out = (UkuranGambar - UkuranKernel + 2*Padding) / Stride + 1

Untuk gambar 5x5, kernel 3x3, stride 1, padding 0:

  out = (5 - 3 + 0) / 1 + 1 = 3

Berarti feature map berukuran 3x3.
""")

fm_s1 = convolve2d(small_img, kernel, stride=1, padding=0)

print("Feature Map (stride=1, padding=0):")
print(fm_s1.astype(int))

print("""
Perhatikan baris kedua (yang paling berguna):

  -765  -> patch yang mengandung tepi vertikal
  -765  -> hasil NEGATIF karena sisi kanan lebih terang

  0     -> daerah yang datar (kiri-kiri, tidak ada tepi)
""")

input("\nTekan ENTER melihat detail SATU perhitungan...")

# ============================================================
# DETAIL SATU PERHITUNGAN
# ============================================================

print("=" * 80)
print("DETAIL SATU PERHITUNGAN KONVOLUSI")
print("=" * 80)

print("""
Kita hitung patch yang dimulai di posisi (0,1):

  baris 0-2, kolom 1-3
""")

patch_detail = small_img[0:3, 1:4]

print("Patch 3x3:")
print(patch_detail.astype(int))

print("\nPerkalian dengan kernel (baris per baris):")
print("-" * 60)

for i in range(3):
    hasil_baris = patch_detail[i] * kernel[i]
    for j in range(3):
        p = patch_detail[i, j]
        k = kernel[i, j]
        print(f"  {p:>3} x {k:>3} = {p*k:>6}   ", end="")
    print(f" | jumlah baris = {hasil_baris.sum():>6}")

print("-" * 60)

total_detail = np.sum(patch_detail * kernel)
print(f"\n  TOTAL = {total_detail}")

print("""
Interpretasi:

Patch ini mengandung peralihan hitam (0) ke putih (255).

Karena sisi KANAN lebih terang,
hasilnya NEGATIF besar (-765).

Ini adalah TANDA bahwa ada tepi vertikal di titik itu.
""")

input("\nTekan ENTER melihat STRIDE 2...")

# ============================================================
# STRIDE 2
# ============================================================

print("=" * 80)
print("STRIDE 2 (geser 2 pixel setiap langkah)")
print("=" * 80)

print("""
Rumus ukuran output:

  out = (5 - 3 + 0) / 2 + 1 = 2

Berarti feature map berukuran 2x2.

Dengan stride 2, kernel MELEWATI setengah dari posisi.
Hasilnya lebih kecil, tapi perhitungannya lebih cepat.
""")

fm_s2 = convolve2d(small_img, kernel, stride=2, padding=0)

print("Feature Map (stride=2, padding=0):")
print(fm_s2.astype(int))

print("""
Perbandingan ukuran:

  stride 1 -> 3x3 (9 nilai)
  stride 2 -> 2x2 (4 nilai)

STRIDE 2 = gambar mengecil 2x lipat.

Ini berguna untuk menghemat memori dan komputasi.
""")

input("\nTekan ENTER melihat PADDING...")

# ============================================================
# PADDING
# ============================================================

print("=" * 80)
print("PADDING (lapisan nol di tepi gambar)")
print("=" * 80)

print("""
MASALAH tanpa padding:

  Setiap konvolusi membuat gambar MENYUSUT.

  5x5 -> 3x3 -> 1x1 ... dan akhirnya HABIS!

  Selain itu, pixel di TEPI hanya dihitung 1 kali,
  sedangkan pixel di tengah dihitung berkali-kali.
  Artinya informasi tepi gambar TERBURANGI.

SOLUSI:

  Tambahkan lapisan NOL di sekeliling gambar.

  Ini disebut PADDING.

  Dengan padding 1, gambar 5x5 menjadi 7x7.
  Setelah konvolusi 3x3 stride 1:
  (7 - 3 + 0) / 1 + 1 = 5

  Ukuran output SAMA dengan gambar asli (5x5).
  Ini disebut 'SAME' padding.
""")

print("Gambar 5x5 setelah padding 1 (nol di sekelilingnya):")
print(np.pad(small_img, 1, mode='constant').astype(int))

fm_pad = convolve2d(small_img, kernel, stride=1, padding=1)

print("\nFeature Map (stride=1, padding=1):")
print(fm_pad.astype(int))

print("""
Ukuran tetap 5x5 = ukuran gambar asli.

Nilai nol pada padding membuat nilai di tepi
menjadi lebih kecil (tidak sekuat nilai asli),
tapi ukuran gambar tidak menyusut.
""")

input("\nTekan ENTER mencoba di GAMBAR ASLI...")

# ============================================================
# GAMBAR ASLI
# ============================================================

image = Image.open(IMAGE_PATH).convert("L")
image = image.resize((IMG_SIZE, IMG_SIZE))
gray_array = np.array(image)

print("=" * 80)
print("KONVOLUSI PADA GAMBAR ASLI")
print("=" * 80)

print("\nMenghitung feature map stride 1 (padding 1)...")
fm_p1 = convolve2d(gray_array, kernel, stride=1, padding=1)
print("Ukuran :", fm_p1.shape)

print("Menghitung feature map stride 2 (padding 0)...")
fm_p2 = convolve2d(gray_array, kernel, stride=2, padding=0)
print("Ukuran :", fm_p2.shape)

print("Menghitung feature map stride 3 (padding 0)...")
fm_p3 = convolve2d(gray_array, kernel, stride=3, padding=0)
print("Ukuran :", fm_p3.shape)

print("""
Perhatikan ukurannya:

  stride 1 -> 224x224 (sama dengan gambar)
  stride 2 -> 112x112 (setengahnya)
  stride 3 ->  75x75  (sepertiganya)

Semakin besar stride, semakin kecil feature map,
semakin cepat komputasinya, tapi semakin kasar detailnya.
""")

input("\nTekan ENTER melihat visualisasi...")

plt.figure(figsize=(16, 4))

plt.subplot(1, 4, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(fm_p1, cmap="gray")
plt.title("Stride 1, Pad 1\n(224x224)")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(fm_p2, cmap="gray")
plt.title("Stride 2, Pad 0\n(112x112)")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(fm_p3, cmap="gray")
plt.title("Stride 3, Pad 0\n(75x75)")
plt.axis("off")

plt.tight_layout()
plt.show()

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 07")
print("=" * 80)

print("""
1. STRIDE  = seberapa jauh kernel digeser.
   Stride 1 -> ukuran hampir sama
   Stride 2 -> ukuran setengah

2. PADDING = lapisan nol di tepi gambar.
   Berguna agar ukuran gambar tidak cepat menyusut.

3. Rumus ukuran output:

   out = (Ukuran - Kernel + 2*Padding) / Stride + 1

4. Pada CNN asli:
   - Xception memakai berbagai stride (1, 2) dan padding.
   - Setiap penurunan ukuran berarti gambar DIKECILKAN
     dan fitur menjadi lebih ABSTRAK.

Pada Step berikutnya kita belajar AKTIVASI (ReLU).
Aktivasi mengubah angka feature map menjadi lebih berguna.
""")

print("STEP 07 SELESAI")
