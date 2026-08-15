# ============================================================
# STEP 08
# AKTIVASI - MEMBANGKITKAN NILAI NONLINEAR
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
print("STEP 08")
print("AKTIVASI - MEMBANGKITKAN NILAI NONLINEAR")
print("=" * 80)

print("""
Setelah konvolusi, feature map berisi angka:

  POSITIF dan NEGATIF

Contoh hasil STEP 06 / STEP 07:

  [505, -77, -22, 0, 122, ...]

Pertanyaannya:

Apakah angka negatif itu berguna?

Pada kenyataannya, angka negatif menyulitkan model.

Karena itu CNN menambahkan FUNGSI AKTIVASI.

Fungsi aktivasi yang paling populer:

RELU (Rectified Linear Unit)
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# RELU
# ============================================================

print("=" * 80)
print("APA ITU RELU?")
print("=" * 80)

print("""
Rumus ReLU:

  f(x) = max(0, x)

Artinya:

  Jika x positif  -> hasilnya TETAP x
  Jika x negatif  -> hasilnya menjadi 0

ReLU adalah KEPUTUSAN sederhana:

  "Nilai yang tidak berguna dibuang (dijadikan 0)."
""")

# Contoh manual
values = np.array([-5.0, -2.0, -0.5, 0.0, 3.0, 10.0])

print("Contoh penerapan ReLU:")
print("-" * 50)
print(f"{'Input':>10} {'ReLU':>10}")
print("-" * 50)
for v in values:
    print(f"{v:>10.1f} {max(0.0, v):>10.1f}")
print("-" * 50)

input("\nTekan ENTER melihat KENAPA nilai negatif dibuang...")

# ============================================================
# KENAPA RELU
# ============================================================

print("=" * 80)
print("KENAPA NILAI NEGATIF DIBUANG?")
print("=" * 80)

print("""
1. NONLINEARITAS

   Convolution hanyalah penjumlahan (linear).
   Jika ditumpuk terus tanpa aktivasi,
   hasilnya tetap linear (tidak berguna).

   ReLU menambahkan NONLINEARITAS.
   Ini membuat CNN mampu mempelajari pola yang kompleks.

2. SPARSITY (KEKOSONGAN)

   Banyak nilai menjadi 0.
   Model menjadi lebih sederhana dan efisien.

3. MENGATASI VANISHING GRADIENT

   Pada aktivasi lama (sigmoid/tanh),
   nilai ekstrem membuat model berhenti belajar.

   ReLU tidak bermasalah untuk nilai positif.
""")

input("\nTekan ENTER menerapkan ReLU ke feature map...")

# ============================================================
# TERAPKAN RELU KE FEATURE MAP
# ============================================================

print("=" * 80)
print("TERAPKAN RELU KE FEATURE MAP ASLI")
print("=" * 80)

image = Image.open(IMAGE_PATH).convert("L")
image = image.resize((IMG_SIZE, IMG_SIZE))
gray_array = np.array(image)

# Fungsi konvolusi sederhana (stride 1, padding 1)
def convolve2d(image_2d, kernel, stride=1, padding=1):
    h, w = image_2d.shape
    kh, kw = kernel.shape
    image_pad = np.pad(image_2d, padding, mode='constant')
    out_h = (h - kh + 2 * padding) // stride + 1
    out_w = (w - kw + 2 * padding) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            y, x = i * stride, j * stride
            out[i, j] = np.sum(image_pad[y:y+kh, x:x+kw] * kernel)
    return out

kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=np.float32)

print("Menghitung feature map sebelum ReLU...")
fm_raw = convolve2d(gray_array, kernel, stride=1, padding=1)

fm_relu = np.maximum(fm_raw, 0)

print("\nJumlah nilai pada feature map:")
total = fm_raw.size
negatif = int(np.sum(fm_raw < 0))
positif = int(np.sum(fm_raw > 0))
nol     = int(np.sum(fm_raw == 0))
print(f"  Total   : {total}")
print(f"  Negatif : {negatif}  (akan menjadi 0)")
print(f"  Positif : {positif}  (tetap)")
print(f"  Nol     : {nol}")

input("\nTekan ENTER melihat perbandingan angka...")

# ============================================================
# CONTOH ANGKA SEBELUM SESUDAH
# ============================================================

print("=" * 80)
print("CONTOH ANGKA SEBELUM DAN SESUDAH RELU")
print("=" * 80)

print("\nAmbil 10 nilai di sekitar tengah gambar:")
y, x = 100, 100
before = fm_raw[y:y+5, x:x+2].flatten()[:10]
after = np.maximum(before, 0)

print("-" * 30)
print(f"{'Sebelum':>10} {'Sesudah':>10}")
print("-" * 30)
for b, a in zip(before, after):
    print(f"{b:>10.1f} {a:>10.1f}")
print("-" * 30)

input("\nTekan ENTER melihat visualisasi...")

plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(fm_raw, cmap="gray")
plt.title("Feature Map SEBELUM ReLU\n(ada nilai negatif)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(fm_relu, cmap="gray")
plt.title("Feature Map SESUDAH ReLU\n(negatif -> hitam)")
plt.axis("off")

plt.tight_layout()
plt.show()

# ============================================================
# AKTIVASI LAIN
# ============================================================

print("=" * 80)
print("AKTIVASI LAIN YANG SERING DIPAKAI")
print("=" * 80)

print("""
1. SIGMOID
   Rumus: 1 / (1 + exp(-x))
   Keluaran: 0 sampai 1
   Dipakai di layer output klasifikasi BINER.

2. SOFTMAX
   Mirip sigmoid tapi untuk banyak kelas.
   Keluaran: probabilitas yang jumlahnya 1.
   (Akan kita bahas detail di STEP 11)

3. SWISH (SiLU)
   Rumus: x * sigmoid(x)
   Lebih halus daripada ReLU.
   Xception memakai ReLU & Swish di berbagai bagian.
   Script xception_90plus.py memakai 'swish' di head.
""")

input("\nTekan ENTER melihat grafik aktivasi...")

x_vals = np.linspace(-6, 6, 400)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(x_vals, np.maximum(x_vals, 0), linewidth=2)
plt.title("ReLU")
plt.axhline(0, color='gray', lw=0.5)
plt.axvline(0, color='gray', lw=0.5)
plt.ylim(-1, 6)

plt.subplot(1, 3, 2)
plt.plot(x_vals, 1 / (1 + np.exp(-x_vals)), linewidth=2)
plt.title("Sigmoid")
plt.axhline(0, color='gray', lw=0.5)
plt.axvline(0, color='gray', lw=0.5)
plt.ylim(-0.1, 1.1)

plt.subplot(1, 3, 3)
plt.plot(x_vals, x_vals * (1 / (1 + np.exp(-x_vals))), linewidth=2)
plt.title("Swish")
plt.axhline(0, color='gray', lw=0.5)
plt.axvline(0, color='gray', lw=0.5)
plt.ylim(-1, 6)

plt.tight_layout()
plt.show()

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 08")
print("=" * 80)

print("""
1. ReLU = max(0, x).
   Nilai negatif diubah menjadi 0.

2. Fungsi aktivasi membuat model NONLINEAR.
   Tanpa ini, tumpukan konvolusi tidak berguna.

3. ReLU dibuang nilai negatif agar model efisien
   dan mudah dilatih.

4. Urutan blok CNN yang sesungguhnya:

   Konvolusi -> Aktivasi -> Pooling

   (Pooling akan kita pelajari di STEP 09)

5. Softmax dipakai di layer output untuk klasifikasi.
   (Akan kita bahas di STEP 11)
""")

print("STEP 08 SELESAI")
