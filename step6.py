# ============================================================
# STEP 06
# KONVOLUSI - PERKALIAN PATCH x KERNEL
# (Bagian Paling PENTING dari CNN)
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
print("STEP 06")
print("KONVOLUSI - PERKALIAN PATCH x KERNEL")
print("=" * 80)

print("""
Ingat kembali materi sebelumnya:

1. STEP 05A  -> CNN TIDAK melihat seluruh gambar.
                CNN mengambil POTONGAN kecil gambar.
                Potongan itu disebut PATCH.

2. STEP 05B  -> Setiap PATCH diproses menggunakan KERNEL.
                Kernel adalah matriks angka kecil (contoh 3x3).

Sekarang pertanyaannya:

APA YANG TERJADI SAAT PATCH BERTEMU KERNEL?

Jawabannya ada satu kata:

KONVOLUSI
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((IMG_SIZE, IMG_SIZE))

image_array = np.array(image)

print("=" * 80)
print("GAMBAR SIAP")
print("=" * 80)

print("\nShape gambar :", image_array.shape)
print("(Height, Width, Channel)")
print("(224, 224, 3)")

print("""
Masalah:

Gambar kita punya 3 channel (RGB).

Jika kita konvolusi dengan kernel 3x3,
maka patch yang diambil berukuran 3x3x3.

Itu agak sulit dilihat untuk pemula.

SOLUSI:

Kita ubah gambar menjadi GRAYSCALE (1 channel).

Sehingga patch cukup berukuran 3x3.

PENTING:

CNN asli tetap memproses 3 channel sekaligus.
Nanti di Xception, kernel berukuran 3x3x3 (atau lebih).

Tapi untuk BELAJAR, kita pakai 1 channel dulu.
""")

input("\nTekan ENTER mengubah gambar menjadi grayscale...")

# ============================================================
# GRAYSCALE
# ============================================================

gray = image.convert("L")
gray_array = np.array(gray)

print("=" * 80)
print("UBAH KE GRAYSCALE")
print("=" * 80)

print("\nRumus grayscale (PIL):")
print("Gray = 0.299*R + 0.587*G + 0.114*B")
print("(Bobot didasarkan pada sensitivitas mata manusia)")

print("\nShape grayscale :", gray_array.shape)
print("(Height, Width)")
print("(224, 224)")

print("\nChannel sekarang TINGGAL 1, bukan 3.")
print("Setiap pixel hanya punya SATU angka (0 = hitam, 255 = putih).")

input("\nTekan ENTER melihat contoh pixel...")

# ============================================================
# CONTOH PIXEL
# ============================================================

print("=" * 80)
print("CONTOH PIXEL GRAYSCALE")
print("=" * 80)

print("\nPixel di koordinat (0,0):", gray_array[0,0])
print("Pixel di koordinat (50,50):", gray_array[50,50])
print("Pixel di koordinat (100,100):", gray_array[100,100])
print("Pixel di koordinat (150,150):", gray_array[150,150])

print("""
Setiap angka di atas adalah TINGKAT KETERANGAN pixel.

Semakin besar angkanya, semakin terang pixel itu.

Semakin kecil angkanya, semakin gelap pixel itu.
""")

input("\nTekan ENTER mengambil PATCH 3x3...")

# ============================================================
# AMBIL PATCH
# ============================================================

print("=" * 80)
print("AMBIL PATCH 3x3")
print("=" * 80)

# Ambil patch 3x3 di tengah gambar
start_y = IMG_SIZE // 2 - 1
start_x = IMG_SIZE // 2 - 1

patch = gray_array[start_y:start_y+3, start_x:start_x+3]

print("\nKode yang digunakan:")
print("patch = gray_array[111:114, 111:114]")
print("(baris 111 s/d 113, kolom 111 s/d 113)")

print("\nIsi Patch 3x3:")
print(patch)

print("""
Perhatikan!

Patch ini hanyalah 9 angka kecil.

Angka-angka ini adalah TINGKAT KETERANGAN
dari 3 baris x 3 kolom pixel di tengah gambar.
""")

input("\nTekan ENTER melihat KERNEL...")

# ============================================================
# KERNEL
# ============================================================

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=np.float32)

print("=" * 80)
print("KERNEL 3x3")
print("=" * 80)

print(kernel)

print("""
Ini adalah VERTICAL EDGE KERNEL.

Fungsinya: mencari TEPI VERTIKAL di dalam gambar.

Ingat kembali arti angka pada STEP 05B:

 1  -> pixel dijumlahkan (diberi bobot positif)
 0  -> pixel diabaikan
-1  -> pixel dikurangi (diberi bobot negatif)
""")

input("\nTekan ENTER melakukan KONVOLUSI...")

# ============================================================
# KONVOLUSI MANUAL
# ============================================================

print("=" * 80)
print("KONVOLUSI MANUAL")
print("=" * 80)

print("""
LANGKAH KONVOLUSI:

1. Tempelkan kernel di atas patch.
2. Kalikan setiap angka patch dengan angka kernel yang sejajar.
3. Jumlahkan semua hasil perkalian.
4. Angka hasil jumlah itulah SATU nilai feature map.
""")

print("\nPatch (kita tulis ulang):")
print(patch)

print("\nKernel:")
print(kernel)

# Tampilkan langkah perkalian satu per satu
print("\nPERHITUNGAN SATU PER SATU:")
print("-" * 50)

for i in range(3):
    for j in range(3):
        p = patch[i, j]
        k = kernel[i, j]
        print(f"  Posisi ({i},{j}) : {p:>3} x {k:>3} = {p*k:>6}")

print("-" * 50)

result = np.sum(patch * kernel)

print(f"\n  JUMLAH SEMUA HASIL = {result}")

print("""
Interpretasi hasil:

1. Jika hasil POSITIF (+)
   -> Pixel sisi kiri lebih terang dari sisi kanan.
   -> Ada TEPI VERTIKAL di titik ini.

2. Jika hasil NEGATIF (-)
   -> Pixel sisi kanan lebih terang dari sisi kiri.
   -> Ada TEPI VERTIKAL (arah terbalik).

3. Jika hasil MENDASARI NOL (0)
   -> Tidak ada perbedaan terang-gelap.
   -> Daerah itu DATAR (tidak ada tepi).
""")

input("\nTekan ENTER melihat rumus umum konvolusi...")

# ============================================================
# RUMUS UMUM
# ============================================================

print("=" * 80)
print("RUMUS UMUM KONVOLUSI")
print("=" * 80)

print("""
Untuk patch P dan kernel K berukuran 3x3:

                2   2
                -   -
               \\   \\
       output =  >   >   P(i,j) x K(i,j)
               /   /
                -   -
               i=0  j=0

Artinya:

Setiap angka patch dikalikan angka kernel yang sejajar,
lalu SEMUANYA dijumlahkan.

Nama operasi ini:

ELEMENT-WISE MULTIPLICATION, lalu SUM

Atau singkatnya:

MULTIPLY AND SUM
""")

input("\nTekan ENTER melakukan konvolusi di SELURUH gambar...")

# ============================================================
# KONVOLUSI SELURUH GAMBAR
# ============================================================

print("=" * 80)
print("KONVOLUSI SELURUH GAMBAR")
print("=" * 80)

print("""
Cara kerja CNN:

1. Letakkan kernel di pojok kiri-atas gambar.

2. Ambil patch 3x3.

3. Hitung (multiply and sum) -> dapat 1 angka.

4. Geser kernel 1 pixel ke kanan (stride = 1).

5. Ulangi sampai seluruh gambar terlewati.

6. Semua hasil disusun menjadi matriks baru.

Matriks baru itu dinamakan:

FEATURE MAP
""")

input("\nTekan ENTER menampilkan perhitungan 5 titik pertama...")

# ============================================================
# HITUNG BEBERAPA TITIK MANUAL
# ============================================================

print("=" * 80)
print("5 TITIK PERTAMA FEATURE MAP")
print("=" * 80)

print("""
Kita hitung konvolusi di 5 posisi pertama.
Posisi (y, x) = posisi pojok kiri-atas patch.
""")

positions = [
    (0, 0, "pojok kiri-atas"),
    (0, 1, "geser 1 pixel ke kanan"),
    (0, 2, "geser 2 pixel ke kanan"),
    (1, 0, "pindah ke baris kedua"),
    (50, 100, "dekat tengah gambar"),
]

for y, x, keterangan in positions:
    patch_kecil = gray_array[y:y+3, x:x+3]
    nilai = np.sum(patch_kecil * kernel)
    print(f"  Posisi ({y},{x}) [{keterangan:<25}] -> konvolusi = {nilai:>8.2f}")

print("""
Perhatikan!

Setiap posisi menghasilkan angka yang BERBEDA.

Angka yang besar berarti di posisi itu
terdapat perbedaan terang-gelap yang kuat (TEPI).
""")

input("\nTekan ENTER menghitung feature map lengkap...")

# ============================================================
# FUNGSI KONVOLUSI MANUAL
# ============================================================

def convolve2d_manual(image_2d, kernel):
    h, w = image_2d.shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    out = np.zeros((h, w), dtype=np.float32)

    for i in range(pad_h, h - pad_h):
        for j in range(pad_w, w - pad_w):
            patch_kecil = image_2d[i-pad_h:i+pad_h+1, j-pad_w:j+pad_w+1]
            out[i, j] = np.sum(patch_kecil * kernel)

    return out

print("=" * 80)
print("MENGHITUNG FEATURE MAP LENGKAP")
print("=" * 80)

print("""
Kita pakai fungsi konvolusi manual:

- Stride = 1 (geser 1 pixel setiap langkah)
- Padding = 1 (tambahkan 1 lapis nol di tepi)

Hasilnya: matriks berukuran SAMA dengan gambar (224x224).
""")

print("Menghitung... (butuh beberapa detik)")

feature_map = convolve2d_manual(gray_array, kernel)

print("Selesai!")

print("\nShape feature map :", feature_map.shape)

print("\nBeberapa nilai feature map (ambil dari tengah):")
print(feature_map[100:115, 100:115])

print("""
Perhatikan!

Feature map berisi angka NEGATIF dan POSITIF.

- Nilai besar positif  -> tepi terang-ke-gelap
- Nilai besar negatif  -> tepi gelap-ke-terang
- Nilai mendekati 0    -> daerah datar (tidak ada tepi)
""")

input("\nTekan ENTER melihat visualisasi...")

# ============================================================
# VISUALISASI
# ============================================================

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original (Grayscale)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(feature_map, cmap="gray")
plt.title("Feature Map\n(Vertical Edge)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(np.abs(feature_map), cmap="hot")
plt.title("Feature Map (Abs)\n(Tepi Terlihat Terang)")
plt.axis("off")

plt.tight_layout()
plt.show()

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 06")
print("=" * 80)

print("""
1. Konvolusi = perkalian patch x kernel, lalu dijumlahkan.

2. Rumusnya:
   output = SUM( P(i,j) x K(i,j) ) untuk semua posisi.

3. Kernel 3x3 digeser di seluruh gambar (stride = 1).

4. Hasilnya disebut FEATURE MAP.

5. Feature map menangkap POLA dari gambar,
   seperti TEPI VERTIKAL.

6. CNN tidak melihat seluruh gambar sekaligus.
   CNN menghitung ribuan konvolusi kecil seperti ini.

7. Pada Xception, konvolusi dilakukan BERTINGKAT:
   tepi sederhana -> kombinasi tepi -> tekstur -> objek.

Pada Step berikutnya kita akan belajar:

- STRIDE  (berapa jauh kernel digeser)
- PADDING (lapisan nol di tepi gambar)

Kedua hal ini menentukan UKURAN feature map.
""")

print("STEP 06 SELESAI")
