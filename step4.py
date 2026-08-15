# ==========================================================
# STEP 04
# MEMAHAMI TENSOR DAN BATCH DIMENSION
# ==========================================================

from PIL import Image
import numpy as np

# ==========================================================
# PATH GAMBAR
# ==========================================================

IMAGE_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\20260113_153057.jpg"

IMG_SIZE = 224

# ==========================================================
# LOAD IMAGE
# ==========================================================

print("=" * 80)
print("STEP 04 - MEMAHAMI TENSOR")
print("=" * 80)

image = Image.open(IMAGE_PATH).convert("RGB")

image = image.resize((IMG_SIZE, IMG_SIZE))

image_array = np.array(image).astype(np.float32)

image_array = image_array / 255.0

# ==========================================================
# SEBELUM MENJADI TENSOR
# ==========================================================

print("\n" + "=" * 80)
print("SHAPE SEBELUM EXPAND_DIMS")
print("=" * 80)

print(image_array.shape)

print()

print("Interpretasi")

print("""
224 = Height

224 = Width

3 = Channel RGB
""")

# ==========================================================
# APA ITU TENSOR?
# ==========================================================

print("\n" + "=" * 80)
print("APA ITU TENSOR?")
print("=" * 80)

print("""
Tensor adalah kumpulan angka yang digunakan
oleh Deep Learning.

Sebenarnya NumPy Array sudah merupakan tensor.

Namun model CNN membutuhkan satu dimensi tambahan,
yaitu Batch.
""")

# ==========================================================
# TAMBAH DIMENSI
# ==========================================================

print("\n" + "=" * 80)
print("MENAMBAHKAN BATCH DIMENSION")
print("=" * 80)

print("Kode yang digunakan:")

print()

print("image_tensor = np.expand_dims(image_array, axis=0)")

image_tensor = np.expand_dims(image_array, axis=0)

# ==========================================================
# SESUDAH
# ==========================================================

print("\n" + "=" * 80)
print("SHAPE SETELAH EXPAND_DIMS")
print("=" * 80)

print(image_tensor.shape)

print()

batch, height, width, channel = image_tensor.shape

print(f"Batch   = {batch}")
print(f"Height  = {height}")
print(f"Width   = {width}")
print(f"Channel = {channel}")

# ==========================================================
# DIAGRAM
# ==========================================================

print("\n" + "=" * 80)
print("DIAGRAM")
print("=" * 80)

print("""
Sebelum

(224,224,3)

↓

expand_dims(axis=0)

↓

(1,224,224,3)

""")

# ==========================================================
# KENAPA HARUS ADA ANGKA 1?
# ==========================================================

print("\n" + "=" * 80)
print("KENAPA ADA ANGKA 1?")
print("=" * 80)

print("""
Model CNN tidak menerima satu gambar.

Model menerima SATU BATCH gambar.

Misalnya

1 gambar

↓

(1,224,224,3)

Kalau

32 gambar

↓

(32,224,224,3)

Kalau

64 gambar

↓

(64,224,224,3)

Angka pertama selalu menunjukkan
jumlah gambar yang diproses bersamaan.
""")

# ==========================================================
# VALIDASI
# ==========================================================

print("\n" + "=" * 80)
print("VALIDASI")
print("=" * 80)

print("Shape sebelum :", image_array.shape)

print("Shape sesudah :", image_tensor.shape)

print()

if image_tensor.shape[0] == 1:
    print("✅ Batch Dimension berhasil ditambahkan")
else:
    print("❌ Gagal")

# ==========================================================
# CONTOH AKSES PIXEL
# ==========================================================

print("\n" + "=" * 80)
print("AKSES PIXEL SETELAH MENJADI TENSOR")
print("=" * 80)

print("Sebelum:")

print("image_array[0,0]")

print(image_array[0,0])

print()

print("Sesudah:")

print("image_tensor[0,0,0]")

print(image_tensor[0,0,0])

print()

print("Nilainya sama.")

print("Yang berubah hanya penambahan dimensi Batch.")

# ==========================================================
# KESIMPULAN
# ==========================================================

print("\n" + "=" * 80)
print("KESIMPULAN")
print("=" * 80)

print("""
1. Gambar telah dinormalisasi.

2. Shape awal:
   (224,224,3)

3. Setelah expand_dims:
   (1,224,224,3)

4. Angka 1 menunjukkan jumlah gambar (batch).

5. Tidak ada perubahan nilai pixel.

6. Data sekarang siap masuk ke model CNN/Xception.
""")