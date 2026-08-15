# ============================================================
# STEP 13
# OPTIMIZER DAN LEARNING RATE
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JUDUL
# ============================================================

print("=" * 80)
print("STEP 13")
print("OPTIMIZER DAN LEARNING RATE")
print("=" * 80)

print("""
Setelah menghitung LOSS (STEP 12),
pertanyaannya:

BAGAIMANA model memperbaiki diri?

Jawabannya: OPTIMIZER

Optimizer mengubah BOBOT dan BIAS model
sedikit demi sedikit agar LOSS semakin kecil.

Ini seperti menuruni bukit:

  - Kita di atas bukit (loss besar)
  - Tujuan: turun ke lembah (loss kecil)
  - Setiap langkah, kita cek arah mana yang menurun
  - Lalu melangkah dengan ukuran tertentu

Ukuran langkah inilah yang disebut:

LEARNING RATE
""")

input("\nTekan ENTER untuk lanjut...")

# ============================================================
# GRADIENT DESCENT
# ============================================================

print("=" * 80)
print("GRADIENT DESCENT")
print("=" * 80)

print("""
Rumus memperbarui bobot:

  w_baru = w_lama - learning_rate * gradient

di mana gradient = arah kenaikan loss
jadi dikurangi berarti bergerak MENURUN.

Contoh paling sederhana:

  f(x) = x^2
  Turunan f'(x) = 2x

  Mulai dari x = 5, learning rate = 0.1

  Langkah 1: x = 5 - 0.1*2*5 = 5 - 1 = 4
  Langkah 2: x = 4 - 0.1*2*4 = 4 - 0.8 = 3.2
  ...
  Semakin lama, x mendekati 0 (nilai minimum).
""")

def gradient_descent(start, learning_rate, steps=15):
    x = start
    trajectory = [x]
    for _ in range(steps):
        grad = 2 * x  # turunan dari x^2
        x = x - learning_rate * grad
        trajectory.append(x)
    return trajectory

lr_small_traj = gradient_descent(5, 0.01, 15)
lr_med_traj   = gradient_descent(5, 0.10, 15)
lr_big_traj   = gradient_descent(5, 0.95, 15)
lr_huge_traj  = gradient_descent(5, 1.20, 15)

print("Simulasi: f(x) = x^2, mulai dari x = 5")
print("Perbandingan Learning Rate:")
print("-" * 78)
print(f"{'Langkah':>7} {'LR=0.01':>10} {'LR=0.10':>10} {'LR=0.95':>10} {'LR=1.20':>10}")
print("-" * 78)
for i in range(16):
    print(f"{i:>7} {lr_small_traj[i]:>10.4f} {lr_med_traj[i]:>10.4f} {lr_big_traj[i]:>10.4f} {lr_huge_traj[i]:>10.4f}")
print("-" * 78)

print("""
Interpretasi:

  LR = 0.01  : turun SANGAT lambat (masih jauh dari 0)
  LR = 0.10  : turun bagus, stabil
  LR = 0.95  : turun cepat tapi GONCANG (bolak-balik)
  LR = 1.20  : MALAH MEMBESAR (divergen / rusak!)
""")

input("\nTekan ENTER melihat visualisasi...")

x_curve = np.linspace(-6, 6, 400)
y_curve = x_curve**2

plt.figure(figsize=(14, 4))

for idx, (traj, lr, color, title) in enumerate([
    (lr_small_traj, 0.01, 'steelblue', "LR kecil (0.01) - lambat tapi stabil"),
    (lr_med_traj,   0.10, 'mediumseagreen', "LR sedang (0.10) - optimal"),
    (lr_big_traj,   0.95, 'orange', "LR besar (0.95) - goncang"),
    (lr_huge_traj,  1.20, 'crimson', "LR terlalu besar (1.20) - divergen"),
]):
    plt.subplot(2, 2, idx + 1)
    plt.plot(x_curve, y_curve, color='gray', lw=1.5)
    plt.plot(traj, np.array(traj)**2, 'o-', color=color, lw=1.5, ms=4)
    plt.title(title, fontsize=10)
    plt.xlabel("x")
    plt.ylabel("f(x) = x^2")
    plt.xlim(-6, 6)
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

input("\nTekan ENTER memahami ADAM...")

# ============================================================
# ADAM DAN ADAMW
# ============================================================

print("=" * 80)
print("ADAM DAN ADAMW")
print("=" * 80)

print("""
Di atas kita pakai gradient descent biasa.
Namun di dunia nyata, bobotnya RIBUAN/MILIONAN.

Optimizer modern yang dipakai proyek Anda:

1. ADAM (Adaptive Moment Estimation)

   - Setiap bobot punya learning rate SENDIRI.
   - Bobot yang sering bergerak -> langkah lebih kecil
   - Bobot yang jarang bergerak -> langkah lebih besar
   - Konvergen lebih cepat dan stabil.

2. ADAMW (Adam + Weight Decay)

   - Adam ditambah PENALTI bobot besar (L2).
   - Mencegah overfitting.
   - Dipakai di xception_90plus.py.

Kode di proyek Anda:

  Adam(learning_rate=0.0001)          -> train.py
  Adam(learning_rate=0.00005)         -> evaluasi.py
  AdamW(learning_rate=1e-3, weight_decay=1e-4) -> xception_90plus.py
""")

input("\nTekan ENTER melihat LEARNING RATE di proyek Anda...")

# ============================================================
# LR DI PROYEK
# ============================================================

print("=" * 80)
print("LEARNING RATE DI PROYEK ANDA")
print("=" * 80)

print("""
Perhatikan pola learning rate di script Anda:

1. train.py
   -> Adam(lr=0.0001), langsung fine-tune 30 layer

2. xception.py
   -> Adam(lr=0.0001), fine-tune 50 layer

3. evaluasi.py
   -> Adam(lr=0.00005), fine-tune 100 layer

4. xception_improved.py (2 tahap):
   Tahap 1: head saja, base FREEZE,  lr = 0.001
   Tahap 2: fine-tune 30 layer,      lr = 0.00001

5. xception_90plus.py (3 tahap):
   Tahap 1: head saja, base FREEZE,  lr = 1e-3
   Tahap 2: fine-tune 40 layer,      lr = 3e-5
   Tahap 3: full fine-tune,          lr = 1e-6

Pola penting:

  - Semakin dalam layer di-unfreeze,
    learning rate semakin KECIL.

  - Alasannya: bobot ImageNet sudah bagus.
    Perubahan terlalu besar bisa MERUSAK fitur.
""")

input("\nTekan ENTER melihat ReduceLROnPlateau...")

# ============================================================
# REDUCE LR
# ============================================================

print("=" * 80)
print("REDUCE LEARNING RATE ON PLATEAU")
print("=" * 80)

print("""
Script Anda juga memakai callback:

  ReduceLROnPlateau(
      monitor='val_loss',
      factor=0.3,     # LR dikali 0.3 saat macet
      patience=5,     # tunggu 5 epoch tanpa kemajuan
      min_lr=1e-7     # batas bawah LR
  )

Logika:

  Val loss tidak turun 5 epoch?
  -> LR diperkecil (mis. 0.0001 -> 0.00003)
  -> Model melangkah lebih hati-hati
  -> Mudah masuk ke lembah yang lebih dalam
""")

# ============================================================
# KESIMPULAN
# ============================================================

print("=" * 80)
print("KESIMPULAN STEP 13")
print("=" * 80)

print("""
1. OPTIMIZER memperbarui bobot agar loss turun:
   w = w - lr * gradient

2. LEARNING RATE = ukuran langkah.
   - Terlalu kecil : lambat
   - Terlalu besar : divergen / goncang

3. ADAM memberi LR adaptif per bobot.
   ADAMW = Adam + weight decay (anti overfit).

4. Fine-tuning memakai LR yang lebih kecil
   agar tidak merusak bobot ImageNet.

5. ReduceLROnPlateau memperkecil LR otomatis
   saat model macet.

Pada Step berikutnya kita belajar konsep
EPOCH, BATCH SIZE, dan OVERFITTING.
""")

print("STEP 13 SELESAI")
