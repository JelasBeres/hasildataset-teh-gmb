
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

print("="*70)
print("STEP 01 - IMPORT DAN MEMAHAMI GAMBAR")
print("="*70)

IMAGE_PATH = input("Masukkan path gambar: ").strip()

if not os.path.exists(IMAGE_PATH):
    print("\n❌ File tidak ditemukan.")
    raise SystemExit

print("\n[1] Membuka gambar...")
image = Image.open(IMAGE_PATH)

print("✓ Berhasil membuka gambar")

print("\n[2] Informasi gambar")
print(f"Nama file : {os.path.basename(IMAGE_PATH)}")
print(f"Format    : {image.format}")
print(f"Mode      : {image.mode}")

w,h=image.size
print(f"Lebar     : {w}")
print(f"Tinggi    : {h}")

print("\nPenjelasan:")
print("- Komputer belum mengetahui isi gambar.")
print("- Komputer hanya mengetahui ukuran dan format gambar.")

print("\n[3] Menampilkan gambar")
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")
plt.show()

print("\n[4] Mengubah gambar menjadi array NumPy")
arr=np.array(image)
print("Shape :",arr.shape)

print("\nRumus Shape:")
print("(Height, Width, Channel)")
print(f"({arr.shape[0]}, {arr.shape[1]}, {arr.shape[2]})")

print("\n[5] Melihat pixel pertama")
pix=arr[0,0]
print("Pixel :",pix)

print("\nPenjelasan RGB")
print(f"Red   = {pix[0]}")
print(f"Green = {pix[1]}")
print(f"Blue  = {pix[2]}")

print("\nInterpretasi:")
print("Semakin besar nilai RGB maka semakin terang warna.")

print("\n[6] Total pixel")
print("Rumus:")
print("Total Pixel = Width x Height")
print(f"{w} x {h} = {w*h:,}")

print("\nSTEP 01 SELESAI")
print("Lanjutkan ke step02_pixel_numpy.py")