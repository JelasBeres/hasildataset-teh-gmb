# ==========================================================
# STEP 02
# MEMAHAMI PIXEL DAN NUMPY
# ==========================================================

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================================
# PATH GAMBAR
# ==========================================================

IMAGE_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\20260113_153057.jpg"

# ==========================================================
# LOAD GAMBAR
# ==========================================================

print("=" * 80)
print("STEP 02 - MEMAHAMI PIXEL DAN NUMPY")
print("=" * 80)

image = Image.open(IMAGE_PATH).convert("RGB")

print("\n✅ Gambar berhasil dibuka")

# ==========================================================
# UBAH MENJADI NUMPY ARRAY
# ==========================================================

image_array = np.array(image)

print("\n" + "=" * 80)
print("GAMBAR BERHASIL DIUBAH MENJADI NUMPY ARRAY")
print("=" * 80)

print(f"Tipe Data : {type(image_array)}")
print(f"Shape     : {image_array.shape}")
print(f"Datatype  : {image_array.dtype}")

print("\nPenjelasan")
print("- NumPy tidak menghitung nilai pixel.")
print("- NumPy hanya membaca nilai RGB dari file gambar.")
print("- Semua nilai RGB sudah tersimpan di dalam file gambar.")

# ==========================================================
# APA ITU SHAPE
# ==========================================================

height, width, channel = image_array.shape

print("\n" + "=" * 80)
print("MEMAHAMI SHAPE")
print("=" * 80)

print(f"Height  = {height}")
print(f"Width   = {width}")
print(f"Channel = {channel}")

print("\nRumus Shape")

print("(Height, Width, Channel)")

print(f"({height}, {width}, {channel})")

print("\nInterpretasi")

print(f"Gambar mempunyai {height:,} baris pixel")
print(f"Gambar mempunyai {width:,} kolom pixel")
print(f"Setiap pixel mempunyai {channel} channel warna")

# ==========================================================
# TOTAL PIXEL
# ==========================================================

total_pixel = height * width

print("\n" + "=" * 80)
print("TOTAL PIXEL")
print("=" * 80)

print("Rumus")

print("Total Pixel = Height × Width")

print()

print(f"{height} × {width}")

print("=")

print(f"{total_pixel:,} pixel")

# ==========================================================
# PIXEL PERTAMA
# ==========================================================

print("\n" + "=" * 80)
print("PIXEL PERTAMA")
print("=" * 80)

pixel = image_array[0,0]

print("Koordinat Pixel")

print("(0,0)")

print()

print("Nilai RGB")

print(pixel)

print()

print(f"Red   = {pixel[0]}")
print(f"Green = {pixel[1]}")
print(f"Blue  = {pixel[2]}")

print()

print("Penting!")

print("NumPy TIDAK menghitung angka di atas.")

print("NumPy hanya membaca isi file gambar.")

# ==========================================================
# LIHAT BEBERAPA PIXEL
# ==========================================================

print("\n" + "=" * 80)
print("5 PIXEL PERTAMA")
print("=" * 80)

for i in range(5):

    print(f"Pixel (0,{i}) = {image_array[0,i]}")

print()

print("Perhatikan")

print("Setiap pixel memiliki kombinasi RGB yang berbeda.")

# ==========================================================
# MELIHAT SATU CHANNEL
# ==========================================================

print("\n" + "=" * 80)
print("CHANNEL MERAH")
print("=" * 80)

red_channel = image_array[:,:,0]

print(red_channel)

print()

print("Shape Channel Merah")

print(red_channel.shape)

print()

print("Penjelasan")

print("Semua angka di atas adalah intensitas warna merah.")

print("Semakin besar nilainya, semakin terang warna merah.")

# ==========================================================
# CHANNEL HIJAU
# ==========================================================

print("\n" + "=" * 80)
print("CHANNEL HIJAU")
print("=" * 80)

green_channel = image_array[:,:,1]

print(green_channel)

# ==========================================================
# CHANNEL BIRU
# ==========================================================

print("\n" + "=" * 80)
print("CHANNEL BIRU")
print("=" * 80)

blue_channel = image_array[:,:,2]

print(blue_channel)

# ==========================================================
# VISUALISASI
# ==========================================================

plt.figure(figsize=(15,5))

plt.subplot(1,4,1)
plt.imshow(image)
plt.title("Original")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(red_channel,cmap="Reds")
plt.title("Red")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(green_channel,cmap="Greens")
plt.title("Green")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(blue_channel,cmap="Blues")
plt.title("Blue")
plt.axis("off")

plt.show()

print("\n" + "=" * 80)
print("KESIMPULAN STEP 02")
print("=" * 80)

print("""
1. Gambar berhasil diubah menjadi NumPy Array.

2. Shape gambar adalah:
   (Height, Width, Channel)

3. Setiap pixel memiliki 3 angka:
   R
   G
   B

4. Nilai RGB berasal dari file gambar.

5. NumPy hanya membaca data tersebut.

6. CNN belum melakukan perhitungan apa pun.

7. Perhitungan matematika pertama baru dimulai
   saat proses Convolution.
""")