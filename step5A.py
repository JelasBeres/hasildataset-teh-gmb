# ============================================================
# STEP 05A
# MEMAHAMI PATCH PADA CNN
# PART 1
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

print("="*80)
print("STEP 05A")
print("MEMAHAMI PATCH PADA CNN")
print("="*80)

print("""
Hari ini kita BELUM menghitung Convolution.

Hari ini kita hanya memahami

1. Apa itu Patch

2. Mengapa CNN mengambil Patch

3. Dari mana angka-angka pixel berasal

4. Bagaimana Patch dipilih

Nanti pada Part 2 kita baru mulai menghitung Convolution.
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(IMAGE_PATH).convert("RGB")

print("\nGambar berhasil dibuka.")

print("Mode gambar :", image.mode)

print("Ukuran asli :", image.size)

input("\nTekan ENTER untuk resize...")

# ============================================================
# RESIZE
# ============================================================

image = image.resize((IMG_SIZE, IMG_SIZE))

print("\nResize selesai.")

print("Ukuran baru :", image.size)

input("\nTekan ENTER untuk mengubah menjadi NumPy Array...")

# ============================================================
# NUMPY
# ============================================================

image_array = np.array(image)

print("\nShape NumPy")

print(image_array.shape)

print("""

Shape memiliki arti

(Height, Width, Channel)

Height = jumlah baris pixel

Width = jumlah kolom pixel

Channel = RGB

""")

input("\nTekan ENTER melihat gambar...")

# ============================================================
# TAMPILKAN GAMBAR
# ============================================================

plt.imshow(image)
plt.title("Input Image")
plt.axis("off")
plt.show()

# ============================================================
# PENJELASAN
# ============================================================

print("="*80)

print("APAKAH CNN MEMBACA SELURUH GAMBAR?")

print("="*80)

print("""

Jawabannya

TIDAK.

CNN tidak melihat seluruh gambar sekaligus.

Misalkan gambar

224 x 224

CNN tidak menghitung

224 x 224

langsung.

CNN mengambil sebagian kecil.

Bagian kecil inilah yang dinamakan

PATCH.

""")

input("\nTekan ENTER...")
