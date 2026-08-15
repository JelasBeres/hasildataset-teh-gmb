from PIL import Image
import numpy as np
import os

print("=" * 60)
print("MEMBACA GAMBAR MENJADI NUMPY ARRAY")
print("=" * 60)

# Input path gambar
image_path = input("Masukkan path gambar: ").strip()

# Cek apakah file ada
if not os.path.exists(image_path):
    print("\n❌ File tidak ditemukan!")
    exit()

# Membaca gambar
image = Image.open(image_path).convert("RGB")

# Mengubah menjadi NumPy Array
image_array = np.array(image)

print("\n✅ Gambar berhasil dibaca")
print("Shape :", image_array.shape)

print("\nIsi NumPy Array:")
print(image_array)