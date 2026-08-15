# ============================================================
# STEP 05B
# MEMAHAMI KERNEL PADA CNN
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
print("STEP 05B")
print("MEMAHAMI KERNEL PADA CNN")
print("=" * 80)

print("""
Pada Step sebelumnya kita belajar bahwa CNN mengambil
sebuah PATCH berukuran kecil.

Sekarang pertanyaannya...

Bagaimana CNN memproses patch tersebut?

Jawabannya adalah menggunakan KERNEL.
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((IMG_SIZE, IMG_SIZE))

image_array = np.array(image)

print("\nShape Gambar")

print(image_array.shape)

input("\nTekan ENTER mengambil patch 3x3...")

# ============================================================
# PATCH
# ============================================================

patch = image_array[0:3,0:3]

print("="*80)
print("PATCH RGB")
print("="*80)

print(patch)

input("\nTekan ENTER melihat Channel Merah...")

# ============================================================
# RED
# ============================================================

red = patch[:,:,0]

print("="*80)
print("PATCH CHANNEL MERAH")
print("="*80)

print(red)

input("\nTekan ENTER melihat Channel Hijau...")

green = patch[:,:,1]

print("="*80)
print("PATCH CHANNEL HIJAU")
print("="*80)

print(green)

input("\nTekan ENTER melihat Channel Biru...")

blue = patch[:,:,2]

print("="*80)
print("PATCH CHANNEL BIRU")
print("="*80)

print(blue)

input("\nTekan ENTER melihat Kernel...")

# ============================================================
# KERNEL
# ============================================================

kernel = np.array([
    [1,0,-1],
    [1,0,-1],
    [1,0,-1]
],dtype=np.float32)

print("="*80)
print("KERNEL")
print("="*80)

print(kernel)

print("""
Kernel ini dinamakan

Vertical Edge Kernel

Fungsinya

Mendeteksi tepi vertikal.

Artinya

CNN sedang mencari perubahan warna

Kiri

↓

Tengah

↓

Kanan
""")

input("\nTekan ENTER...")

print("="*80)
print("KENAPA ADA ANGKA 1, 0, -1 ?")
print("="*80)

print("""

1

Memberikan bobot positif.

Pixel akan ditambahkan.

-----------------------------------

0

Diabaikan.

Tidak berpengaruh.

-----------------------------------

-1

Memberikan bobot negatif.

Pixel akan dikurangi.

""")

input("\nTekan ENTER...")

print("="*80)
print("VISUALISASI KERNEL")
print("="*80)

print("""

        KIRI

 +1     +1     +1

--------------------

  0      0      0

--------------------

 -1     -1     -1

        KANAN

""")

print("""
Interpretasi

Jika sisi kiri lebih terang

dibanding sisi kanan

↓

Output menjadi positif

-----------------------------------

Jika sisi kanan lebih terang

↓

Output menjadi negatif

-----------------------------------

Jika keduanya hampir sama

↓

Output mendekati nol

""")

input("\nTekan ENTER melihat gambar...")

plt.imshow(image)
plt.title("Input Image")
plt.axis("off")
plt.show()

print("="*80)
print("KESIMPULAN")
print("="*80)

print("""

Hari ini kita belajar

✓ Apa itu Kernel

✓ Fungsi Kernel

✓ Mengapa Kernel berukuran 3x3

✓ Arti angka

1

0

-1

Pada Step berikutnya

kita akan melakukan

PERKALIAN

Pixel

×

Kernel

satu per satu

seperti yang dilakukan CNN.

""")