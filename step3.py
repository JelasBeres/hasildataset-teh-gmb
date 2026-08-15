# ==========================================================
# STEP 03
# RESIZE DAN NORMALISASI
# ==========================================================

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# PATH GAMBAR
# ==========================================================

IMAGE_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\20260113_153057.jpg"

# ==========================================================
# LOAD IMAGE
# ==========================================================

print("=" * 80)
print("STEP 03 - RESIZE DAN NORMALISASI")
print("=" * 80)

image = Image.open(IMAGE_PATH).convert("RGB")

print("\n✅ Gambar berhasil dibuka")

print("\nUkuran asli gambar")

print(image.size)

# ==========================================================
# KENAPA HARUS RESIZE?
# ==========================================================

print("\n" + "=" * 80)
print("KENAPA HARUS RESIZE?")
print("=" * 80)

print("""
Model Xception tidak menerima gambar sembarang ukuran.

Model Xception menerima input:

224 x 224 x 3

Jika gambar masih berukuran:

4000 x 3000

maka model akan ERROR.
""")

# ==========================================================
# RESIZE
# ==========================================================

IMG_SIZE = 224

print("\nMelakukan Resize...")

image_resize = image.resize((IMG_SIZE, IMG_SIZE))

print("✅ Resize berhasil")

print()

print("Ukuran baru")

print(image_resize.size)

# ==========================================================
# TAMPILKAN GAMBAR
# ==========================================================

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(image)
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(image_resize)
plt.title("Resize 224x224")

plt.show()

# ==========================================================
# UBAH KE NUMPY
# ==========================================================

image_array = np.array(image_resize)

print("\n" + "=" * 80)
print("NUMPY ARRAY")
print("=" * 80)

print(image_array.shape)

# ==========================================================
# PIXEL SEBELUM NORMALISASI
# ==========================================================

pixel = image_array[0,0]

print("\n" + "=" * 80)
print("PIXEL SEBELUM NORMALISASI")
print("=" * 80)

print(pixel)

print()

print(f"Red   = {pixel[0]}")
print(f"Green = {pixel[1]}")
print(f"Blue  = {pixel[2]}")

# ==========================================================
# NORMALISASI
# ==========================================================

print("\n" + "=" * 80)
print("NORMALISASI")
print("=" * 80)

print("Rumus")

print("x' = x / 255")

print()

r = pixel[0] / 255
g = pixel[1] / 255
b = pixel[2] / 255

print("Perhitungan")

print(f"Red   : {pixel[0]} / 255 = {r:.6f}")
print(f"Green : {pixel[1]} / 255 = {g:.6f}")
print(f"Blue  : {pixel[2]} / 255 = {b:.6f}")

# ==========================================================
# NORMALISASI SEMUA PIXEL
# ==========================================================

image_norm = image_array.astype(np.float32) / 255.0

print("\nSemua pixel berhasil dinormalisasi")

print()

print("Pixel pertama setelah normalisasi")

print(image_norm[0,0])

# ==========================================================
# VALIDASI
# ==========================================================

print("\n" + "=" * 80)
print("VALIDASI")
print("=" * 80)

manual = pixel[0] / 255
numpy_result = image_norm[0,0,0]

print(f"Manual : {manual:.6f}")
print(f"NumPy  : {numpy_result:.6f}")

if abs(manual - numpy_result) < 1e-6:
    print("\n✅ VALID")
else:
    print("\n❌ TIDAK VALID")

# ==========================================================
# KESIMPULAN
# ==========================================================

print("\n" + "=" * 80)
print("KESIMPULAN")
print("=" * 80)

print("""
1. Gambar berhasil di-resize menjadi 224x224.

2. Setiap pixel dibagi 255.

3. Nilai pixel berubah dari

0 - 255

menjadi

0 - 1

4. Data sekarang siap menjadi input CNN/Xception.
""")