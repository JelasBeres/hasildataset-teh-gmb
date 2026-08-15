# ============================================================
# STEP 16
# ARSITEKTUR XCEPTION
# ============================================================

import numpy as np

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 16")
print("ARSITEKTUR XCEPTION")
print("=" * 80)

print("""
Sekarang kita sudah paham semua blok dasar CNN:

  Konvolusi -> ReLU -> Pooling
  Flatten / GAP -> Dense -> Softmax

Xception menggabungkan semua itu menjadi satu
model besar yang SANGAT kuat.

Nama "Xception" berasal dari:

  EXtreme Inception

Keistimewaannya: menggunakan

  DEPTHWISE SEPARABLE CONVOLUTION
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# KONVOLUSI BIASA VS SEPARABLE
# ============================================================

print("=" * 80)
print("KONVOLUSI BIASA vs DEPTHWISE SEPARABLE")
print("=" * 80)

print("""
KONVOLUSI BIASA (3x3, 64 filter, input 3 channel):

  Setiap filter menghitung SEMUA channel sekaligus.

  Parameter = 3 x 3 x 3 x 64 = 1728

DEPTHWISE SEPARABLE CONVOLUTION:

  Terdiri dari 2 langkah:

  1. DEPTHWISE : tiap channel diproses SENDIRI
                 dengan kernel 3x3-nya.
                 3 channel -> 3 filter 3x3

     Parameter = 3 x 3 x 3 = 27

  2. POINTWISE : gabungkan channel dengan kernel 1x1.
                 1x1 x 3 x 64

     Parameter = 1 x 1 x 3 x 64 = 192

  Total = 27 + 192 = 219
""")

k_biasa = 3 * 3 * 3 * 64
k_sep = (3 * 3 * 3) + (1 * 1 * 3 * 64)

print(f"  Konvolusi biasa  : {k_biasa} parameter")
print(f"  Separable        : {k_sep} parameter")
print(f"  Penghematan      : {k_biasa / k_sep:.1f}x lebih sedikit")

input("\nTekan ENTER memahami KENAPA lebih efisien...")

print("=" * 80)
print("KENAPA DEPTHWISE SEPARABLE LEBIH BAGUS?")
print("=" * 80)

print("""
1. LEBIH MURAH (sedikit parameter)
   Model lebih ringan, lebih cepat, mudah dilatih.

2. MEMISAHKAN 2 JENIS PELAJARAN:

   - Depthwise: belajar RUANG (spatial)
                di dalam setiap channel.
   - Pointwise: belajar gabungan antar channel.

   Pemisahan ini membuat model belajar
   lebih efektif daripada konvolusi biasa.

3. Karena efisien, Xception bisa dibuat
   SANGAT DALAM (banyak layer) tanpa meledak.
""")

input("\nTekan ENTER melihat struktur Xception...")

# ============================================================
# STRUKTUR XCEPTION
# ============================================================

print("=" * 80)
print("STRUKTUR XCEPTION (input 299x299x3)")
print("=" * 80)

print("""
Xception dibagi menjadi 3 bagian besar:

+----------------------------------------------------------+
|  ENTRY FLOW                                              |
|                                                          |
|  299x299x3  -> 149x149x32  -> 149x149x64                |
|  -> 74x74x128 -> 37x37x256 -> 19x19x728                |
|                                                          |
|  (gambar mengecil, jumlah channel naik)                  |
+----------------------------------------------------------+
|  MIDDLE FLOW                                             |
|                                                          |
|  19x19x728 -> 19x19x728  (diulang 8x / 16x)             |
|                                                          |
|  (ukuran sama, model mempelajari fitur kompleks)         |
+----------------------------------------------------------+
|  EXIT FLOW                                               |
|                                                          |
|  19x19x728 -> 9x9x1024 -> 9x9x2048 -> 10x10x2048        |
|                                                          |
|  (ukuran mengecil lagi, channel naik ke 2048)            |
+----------------------------------------------------------+
|  HEAD (bagian Anda, custom)                              |
|                                                          |
|  GlobalAveragePooling2D()  -> 2048 angka                 |
|  Dense(256, relu)                                       |
|  Dense(128, relu)                                       |
|  Dense(12, softmax)  -> probabilitas 12 kelas            |
+----------------------------------------------------------+
""")

input("\nTekan ENTER melihat detail Entry Flow...")

# ============================================================
# DETAIL ENTRY FLOW
# ============================================================

print("=" * 80)
print("DETAIL ENTRY FLOW")
print("=" * 80)

print("""
ENTRY FLOW (versi asli Xception):

  Conv 3x3, stride 2    : 299x299x3  -> 149x149x32
  Conv 3x3              : 149x149x32 -> 149x149x64
  SeparableConv 3x3     : 149x149x64 -> 149x149x128
  SeparableConv 3x3     : 149x149x128
  MaxPool 3x3, stride 2 : -> 74x74x128
  (residual connection)

  SeparableConv 3x3     : 74x74x128 -> 74x74x256
  SeparableConv 3x3     : 74x74x256
  MaxPool 3x3, stride 2 : -> 37x37x256
  (residual connection)

  SeparableConv 3x3     : 37x37x256 -> 37x37x728
  SeparableConv 3x3     : 37x37x728
  MaxPool 3x3, stride 2 : -> 19x19x728
  (residual connection)

PERHATIKAN POLA:

  Dua SeparableConv -> MaxPool -> ukuran setengah

Residual Connection (sisa garis lompatan):
  Output ditambah dengan input sebelumnya.
  Membantu gradien mengalir ke layer dalam.
""")

input("\nTekan ENTER melihat MIDDLE dan EXIT FLOW...")

print("=" * 80)
print("MIDDLE FLOW & EXIT FLOW")
print("=" * 80)

print("""
MIDDLE FLOW (diulang 8x atau 16x):

  SeparableConv 3x3 -> 19x19x728
  SeparableConv 3x3 -> 19x19x728
  SeparableConv 3x3 -> 19x19x728
  (residual connection)

  Ukuran TIDAK berubah.
  Model menggali fitur kompleks di kedalaman.

EXIT FLOW:

  SeparableConv 3x3     : 19x19x728 -> 19x19x728
  SeparableConv 3x3     : 19x19x728
  MaxPool 3x3, stride 2 : -> 9x9x1024
  (residual)

  SeparableConv 3x3     : 9x9x1024 -> 9x9x1536
  SeparableConv 3x3     : 9x9x1536 -> 9x9x2048
  GlobalAveragePooling  : -> 2048 angka
""")

input("\nTekan ENTER melihat HEAD proyek Anda...")

# ============================================================
# HEAD DI PROYEK ANDA
# ============================================================

print("=" * 80)
print("HEAD XCEPTION DI PROYEK ANDA")
print("=" * 80)

print("""
Dari script evaluasi.py / xception.py:

  base_model = Xception(
      weights='imagenet',      # bobot pretrained
      include_top=False,       # tanpa klasifikasi ImageNet
      input_shape=(299, 299, 3)
  )

  x = base_model.output                  # 10x10x2048
  x = GlobalAveragePooling2D()(x)        # 2048 angka
  x = BatchNormalization()(x)            # stabilkan nilai
  x = Dropout(0.5)(x)                    # anti overfit
  x = Dense(256, relu, l2)(x)            # neuron besar
  x = BatchNormalization()(x)
  x = Dropout(0.3)(x)
  x = Dense(128, relu, l2)(x)
  predictions = Dense(12, softmax)(x)    # 12 kelas

Perhatikan 3 hal penting:

1. include_top=False
   Bagian klasifikasi ImageNet dibuang,
   diganti head kita untuk 12 kelas daun.

2. weights='imagenet'
   Bobot awal sudah dilatih di ImageNet
   (transfer learning, STEP 17).

3. GAP menggantikan Flatten
   Menghemat parameter sangat banyak.
""")

input("\nTekan ENTER mencoba print model asli...")

# ============================================================
# COBA TAMPILKAN MODEL ASLI (OPSIONAL)
# ============================================================

print("=" * 80)
print("COBA TAMPILKAN MODEL XCEPTION ASLI")
print("=" * 80)

try:
    import tensorflow as tf
    from tensorflow.keras.applications import Xception

    print("Membangun model Xception (tanpa bobot agar cepat)...")

    model = Xception(
        weights=None,
        include_top=False,
        input_shape=(299, 299, 3)
    )

    print("Total layer       :", len(model.layers))
    print("Jumlah parameter  :", model.count_params())

    total_params = model.count_params()
    trainable = int(np.sum([l.count_params() for l in model.layers if l.trainable]))
    print("Total trainable   :", trainable)

    print("\nRingkasan 10 layer pertama dan terakhir:")
    print("-" * 60)
    for layer in list(model.layers[:5]):
        print(f"  {layer.name:<35} {layer.output_shape}")
    print("  ...")
    for layer in list(model.layers[-5:]):
        print(f"  {layer.name:<35} {layer.output_shape}")
    print("-" * 60)

except ImportError:
    print("""
TensorFlow tidak terpasang di Python ini.
Tidak masalah! Gunakan diagram teks di atas.
""")
except Exception as e:
    print("\nGagal membangun model:")
    print(" ", e)
    print("""
Tidak masalah! Gunakan diagram teks di atas.
""")

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 16")
print("=" * 80)

print("""
1. Xception = Extreme Inception.
   Kekuatan utamanya: DEPTHWISE SEPARABLE CONVOLUTION.

2. Depthwise Separable = Depthwise (per channel)
   + Pointwise (gabung channel).
   Parameter jauh lebih sedikit dari konvolusi biasa.

3. Struktur:
   ENTRY FLOW (mengecil + channel naik)
   -> MIDDLE FLOW (fitur dalam, ukuran tetap)
   -> EXIT FLOW (mengecil, 2048 channel)
   -> HEAD custom Anda (GAP + Dense + Softmax).

4. Residual connection membantu pelatihan
   model yang sangat dalam.

5. include_top=False -> kita ganti head untuk 12 kelas.

Pada Step terakhir (STEP 17) kita pelajari
bagaimana Xception DIJALANKAN di proyek Anda:
TRANSFER LEARNING & FINE-TUNING.
""")

print("STEP 16 SELESAI")
