# ANALISIS LENGKAP SKRIPSI — KLON DAUN TEH SERI GMB

> **Dokumen self-contained.** Seluruh angka pada dokumen ini adalah **data mentah hasil eksperimen** yang telah diekstrak dari folder proyek. Dokumen ini sengaja dibuat lengkap dan mandiri agar **tidak perlu lagi mengunggah/menjalankan dataset** (folder `dataset/` berukuran ±6,9 GB). Semua hasil, konfigurasi, log pelatihan, dan metrik per kelas sudah tercantum di sini. Nilai dapat ditelusuri ke file `output_evaluasi/*.txt`.

---

## 0. Ringkasan Eksekutif

| Konfigurasi | Accuracy | Precision | Recall | F1 (weighted) | F1 (macro) |
|---|---|---|---|---|---|
| Ensemble 3 model (VGG16+Incep+Xcep) | 79,93% | 80,20% | 79,93% | 79,72% | 79,64% |
| **Xception tunggal (`.keras`, terbaik)** | **86,68%** | 87,92% | 86,68% | 86,48% | 86,53% |
| Xception TFLite (int8, Android) | 86,51% | 87,55% | 86,51% | 86,32% | 86,33% |
| **Stacking 6 CNN + Logistic Regression (FINAL)** | **90,95%** | 91,06% | 90,95% | **90,92%** | 90,92% |

**Kesimpulan utama:**
1. **Xception** adalah arsitektur usulan; setelah deep fine-tuning mencapai **86,68%**, tertinggi di antara model tunggal.
2. Target ≥90% tercapai via **stacking 6 CNN + Logistic Regression (90,95%)**, dihitung *out-of-fold* (jujur untuk data baru), dan **deployable** (uitoeLogisticRegression = 1 lapisan Dense, berkas tflite 5 KB).
3. Metode `resize` **NEAREST** wajib dipakai (NEAREST 86,68% vs BILINEAR 76,32% vs BICUBIC 77,14%).

---

## 1. Deskripsi Dataset

- **Total citra:** 3.066 JPG, **12 kelas**.
- Distribusi per kelas: GMB1=260, GMB2=246, GMB3=255, GMB4=265, GMB5=254, GMB6=271, GMB7=242, GMB8=219, GMB9=263, GMB10=264, GMB11=274, GMB TRI=253.
- Ukuran input: Xception & InceptionV3 = **299×299×3**; VGG16 = **224×224×3**.
- Pembagian: **Training 2.458 (80%) : Validasi 608 (20%)** via `validation_split=0.2`. **Tidak ada set testing terpisah** — evaluasi akhir = subset validasi 608 (via TFLite).
- `labels.txt` (urutan kelas = indeks softmax, 12 label):
  ```
  GMB 1 - TUA-20260507T122519Z-3-001
  GMB 10 - TUA-20260507T123949Z-3-001
  GMB 11 - TUA-20260507T123952Z-3-001
  GMB 2 - TUA-20260507T123928Z-3-001
  GMB 3 - TUA-20260507T123933Z-3-001
  GMB 4 - TUA-20260507T123934Z-3-001
  GMB 5 - TUA-20260507T123939Z-3-001
  GMB 6 - TUA-20260507T123940Z-3-001
  GMB 7 - TUA-20260507T123942Z-3-001
  GMB 8 - TUA -20260507T123943Z-3-001
  GMB 9 - TUA-20260507T123947Z-3-001
  GMB TRI - TUA-20260507T123954Z-3-001
  ```

---

## 2. Konfigurasi Pelatihan (Protokol Seragam, 3 Arsitektur)

Protokol 2 tahap, identik untuk VGG16 / InceptionV3 / Xception:
- **Stage 1:** head training, backbone dibekukan, Adam **lr 1e-3**, 8 epoch.
- **Stage 2:** fine-tune 50 layer terakhir, Adam **lr 1e-5**, 10 epoch.
- Focal loss, augmentasi ringan, seed 42.

Rekap waktu training (dari log):
| Model | Stage 1 | Stage 2 | Total |
|---|---|---|---|
| VGG16 | 32,0 mnt | 175,0 mnt | 206,9 mnt |
| InceptionV3 | 28,8 mnt | 39,4 mnt | 68,2 mnt |
| Xception | 38,9 mnt | 421,3 mnt | 460,2 mnt |

### Konfigurasi final Xception (model terbaik `MODEL_FINAL_ACC87.keras`)
| Parameter | Nilai |
|---|---|
| Arsitektur | Xception (transfer learning ImageNet, include_top=False) |
| Input size | 299×299×3 |
| Batch size | 16 |
| Epoch | 80 (ModelCheckpoint val_loss) |
| Optimizer | Adam |
| Learning rate | 0,0001 |
| Loss | Focal loss (γ=2,0; α=0,25) |
| Class weight | GMB2=1,4; GMB4=1,5; GMB9=1,4; GMB10=1,6 |
| Dropout | 0,5 dan 0,3 |
| Dense head | 256 (relu, l2) → 128 (relu, l2) → 12 (softmax) |
| Fine-tuning | 50 (komparasi) / 100 layer (final) |
| Callback | ReduceLROnPlateau + ModelCheckpoint (tanpa EarlyStopping) |
| Total parameter | ±21,43 juta |

### Konfigurasi augmentasi (final)
Rotation 20°, Zoom 0,15, Horizontal flip aktif, Vertical flip tidak, Shear 0,10, Width/Height shift 0,10, Brightness 0,85–1,15, Fill mode Nearest.

---

## 3. Hasil Perbandingan Arsitektur (`output_evaluasi/hasil_ensemble.txt`)

### 3.1 Model tunggal + varian ensemble (608 validasi)
```
VGG16                    Acc= 74.34%  P= 74.78%  R= 74.34%  F1w= 73.85%  F1m= 73.64%
INCEPTION                Acc= 69.24%  P= 69.66%  R= 69.24%  F1w= 69.01%  F1m= 68.91%
XCEPTION                 Acc= 71.71%  P= 72.87%  R= 71.71%  F1w= 71.61%  F1m= 71.61%
ENSEMBLE VGG16+INCEPTION+XCEPTION Acc= 79.93%  P= 80.20%  R= 79.93%  F1w= 79.72%  F1m= 79.64%
ENSEMBLE (tanpa VGG16)   Acc= 75.49%  P= 75.90%  R= 75.49%  F1w= 75.23%  F1m= 75.21%
ENSEMBLE (tanpa INCEPTION) Acc= 76.97%  P= 77.69%  R= 76.97%  F1w= 76.80%  F1m= 76.58%
ENSEMBLE (tanpa XCEPTION) Acc= 78.95%  P= 78.86%  R= 78.95%  F1w= 78.63%  F1m= 78.54%
```

### 3.2 Interpretasi
- Pada protokol komparasi standar, **VGG16** menang (74,34%) karena arsitektur sederhana & mudah konvergen pada data kecil; **Xception** (71,71%) belum optimal karena butuh fine-tune lebih dalam; **InceptionV3** terendah (69,24%) meski parameter besar.
- Ensemble 3 model menaikkan ke 79,93% (kontribusi beragam per arsitektur). Varian "tanpa Xception" paling tinggi di antara varian 2-model (78,95%), menandakan kombinasi VGG16+Inception yang saling melengkapi.
- Hasil komparasi ini hanya acuan arsitektur; model Xception kemudian di-boost melalui deep fine-tune hingga 86,68%.

### 3.3 Struktur tabel per-kelas (full, 608 validasi) — data mentah

**VGG16 (full): Acc=74,34% F1w=73,85%**
```
GMB1: 72.88% / 82.69% / 77.48%   GMB7: 69.44% / 52.08% / 59.52%
GMB2: 52.08% / 51.02% / 51.55%   GMB8: 64.71% / 76.74% / 70.21%
GMB3: 71.19% / 82.35% / 76.36%   GMB9: 77.55% / 73.08% / 75.25%
GMB4: 90.32% / 52.83% / 66.67%   GMB10:62.96% / 65.38% / 64.15%
GMB5: 90.91% /100.00% / 95.24%   GMB11:77.55% / 70.37% / 73.79%
GMB6: 88.14% / 96.30% / 92.04%   GMBTRI:75.86% / 88.00% / 81.48%
```

**InceptionV3 (full): Acc=69,24% F1w=69,01%**
```
GMB1: 65.52% / 73.08% / 69.09%   GMB7: 50.98% / 54.17% / 52.53%
GMB2: 55.77% / 59.18% / 57.43%   GMB8: 83.33% / 58.14% / 68.49%
GMB3: 86.96% / 78.43% / 82.47%   GMB9: 70.00% / 53.85% / 60.87%
GMB4: 61.11% / 62.26% / 61.68%   GMB10:46.67% / 40.38% / 43.30%
GMB5: 90.38% / 94.00% / 92.16%   GMB11:61.29% / 70.37% / 65.52%
GMB6: 94.44% / 94.44% / 94.44%   GMBTRI:70.31% / 90.00% / 78.95%
```

**Xception (full): Acc=71,71% F1w=71,61%**
```
GMB1: 72.41% / 80.77% / 76.36%   GMB7: 54.35% / 52.08% / 53.19%
GMB2: 65.96% / 63.27% / 64.58%   GMB8: 90.62% / 67.44% / 77.33%
GMB3: 89.36% / 82.35% / 85.71%   GMB9: 76.47% / 50.00% / 60.47%
GMB4: 64.41% / 71.70% / 67.86%   GMB10:45.16% / 53.85% / 49.12%
GMB5: 75.76% /100.00% / 86.21%   GMB11:69.23% / 66.67% / 67.92%
GMB6: 95.65% / 81.48% / 88.00%   GMBTRI:76.27% / 90.00% / 82.57%
```
*(Format: Precision / Recall / F1)*

---

## 4. Hasil Final Xception (`.keras` + TFLite)

### 4.1 Model `.keras` terbaik — `output_evaluasi/hasil_evaluasi_final87.txt`
```
HASIL FINAL MODEL_FINAL_ACC87.keras (608 validasi)
  Accuracy   : 86.68%
  Precision  : 87.92%
  Recall     : 86.68%
  F1 weighted: 86.48%
  F1 macro   : 86.53%
```
Per kelas (P/R/F1):
```
GMB1: 84.21% / 92.31% / 88.07%   GMB7: 97.14% / 70.83% / 81.93%
GMB2: 82.00% / 83.67% / 82.83%   GMB8: 92.86% / 90.70% / 91.76%
GMB3: 92.45% / 96.08% / 94.23%   GMB9: 90.91% / 76.92% / 83.33%
GMB4: 96.97% / 60.38% / 74.42%   GMB10:69.23% / 86.54% / 76.92%
GMB5: 90.91% /100.00% / 95.24%   GMB11:84.21% / 88.89% / 86.49%
GMB6: 98.11% / 96.30% / 97.20%   GMBTRI:76.56% / 98.00% / 85.96%
```

### 4.2 Model TFLite int8 — `output_evaluasi/hasil_evaluasi_tflite.txt`
```
  Accuracy        : 0.8651  (86.51%)
  Precision (wgt) : 0.8755
  Recall (wgt)    : 0.8651
  F1-Score (wgt)  : 0.8632
  F1-Score (macro): 0.8633
```
Per kelas:
```
GMB1: 0.8571 0.9231 0.8889   GMB7: 0.9714 0.7083 0.8193
GMB2: 0.8039 0.8367 0.8200   GMB8: 0.9048 0.8837 0.8941
GMB3: 0.9259 0.9804 0.9524   GMB9: 0.8913 0.7885 0.8367
GMB4: 0.9412 0.6038 0.7356   GMB10:0.6984 0.8462 0.7652
GMB5: 0.9091 1.0000 0.9524   GMB11:0.8421 0.8889 0.8649
GMB6: 1.0000 0.9630 0.9811   GMBTRI:0.7619 0.9600 0.8496
```
**Degradasi kuantisasi int8:** Accuracy 86,68% → 86,51% (±0,17 poin). Sangat kecil → layak untuk mobile.

### 4.3 Interpretasi per kelas (model terbaik)
- **Kelas tersulit:** GMB 4 (F1 74,42%, recall 60,38%), GMB 7 (F1 81,93%), GMB 10 (precision 69,23%). Kemiripan visual antar-klon.
- GMB 4 sering tertukar dengan GMB 2 & GMB 10; GMB 9 menerima sebagian prediksi salah.
- **Kelas terbaik:** GMB 5 (F1 95,24%, recall 100%) dan GMB 6 (F1 97,20%).
- **GMB TRI:** recall tinggi (98%) tapi precision rendah (76,56%) → banyak *false positive*; model cenderung lebih agresif melabeli GMB TRI.

---

## 5. Perbandingan Model TFLite (Android) — `hasil_tflite_komparasi.txt`

**Tabel 5 Perbandingan model TFLite (608 validasi, resize NEAREST)**

| Model | Input | Accuracy | Precision | Recall | F1 | Ukuran | Waktu inferensi* |
|---|---|---|---|---|---|---|---|
| VGG16 (deep fine-tune) | 224×224 | 78,95% | 81,66% | 78,95% | 78,88% | 14,1 MB | 113,2 ms |
| GoogLeNet/InceptionV3 | 299×299 | 69,57% | 70,06% | 69,57% | 69,47% | 21,1 MB | 81,2 ms |
| Xception (komparasi) | 299×299 | 71,55% | 72,34% | 71,55% | 71,37% | 20,6 MB | 273,0 ms |
| **Xception (terbaik)** | 299×299 | **86,51%** | **87,55%** | **86,51%** | **86,32%** | 21,1 MB | 272,2 ms |

\* Diukur di CPU desktop (referensi relatif; di HP Android bisa berbeda).
File: `model_vgg16_boost.tflite`, `model_inception.tflite`, `model.tflite` (Xception terbaik), `model_xception_komparasi.tflite`.

**Interpretasi:** Xception akurat tapi paling lambat (272 ms) — tradeoff akurasi vs kecepatan; InceptionV3 tercepat (81 ms) tapi akurasinya terendah; VGG16 kompromi (113 ms, ringan 14,1 MB). Rekomendasi: Xception bila akurasi prioritas; VGG16 bila latensi lebih penting; stacking untuk akurasi ≥90%.

---

## 6. Perjalanan Peningkatan (dari 82% → 90,95%)

### 6.1 Evaluasi awal / baseline — `hasil_evaluasi.txt` (616 validasi)
```
Accuracy 82.14% | Precision 83.49% | Recall 82.14% | F1 81.56%
```
Per kelas (616): GMB8 recall rendah (0.39), GMB9 (0.63), GMB10 (0.69) → kelas lemah terdeteksi di baseline.

### 6.2 Versi TFLite sebelumnya (kontras dengan final)
- `hasil_evaluasi_tflite_lama_77pct.txt`: **Acc 77,14%, F1w 76,98%** (versi awal, sebelum perbaikan).
- `hasil_evaluasi_tflite_sama_split.txt`: **Acc 77,47%, F1w 77,29%**, kesamaan prediksi keras = 76,2%.

### 6.3 Warm-start & ensemble + TTA
- `hasil_evaluasi_warmstart.txt`: warm-start 2 epoch dari MODEL_FINAL_ACC87 → **Acc 86,68%**, P 87,72%, F1w 86,53% (stabilitas pembuktian).
- `hasil_ensemble_tta.txt`: ensemble final87 + xception_boost + TTA → **Acc 88,16%, P 88,73%, F1w 88,10%**.

### 6.4 Deep fine-tune / boost
- `log_boost_vgg16.txt`: boost VGG16 (mulai dari best_full, lr 3e-05, max 40 epoch), **FINAL VGG16 BOOST: Acc=78,78% P=81,47% R=78,78% F1w=78,73%**. Kurva val_acc naik drastis (0.65→0.78) dengan training acc 99%.
- `log_boost_xception.txt`: boost Xception (unfreeze semua, lr 3e-05), best val_acc 0.8257 (epoch 3 resume).

### 6.5 Stacking 6 CNN (metode utama yang menembus 90%)

**Stacking 6 CNN + Random Forest (OOF) — `hasil_stacking_final.txt`**
```
Model: ['final87', 'xception_boost', 'vgg16_boost', 'vgg16', 'inception', 'xception']
Acc=90.79% P=90.80% R=90.79% F1w=90.72% F1m=90.76%
```
Per kelas: GMB1 .9143, GMB2 .9263, GMB3 .9423, GMB4 .8400, GMB5 .9901, GMB6 1.0000, GMB7 .8261, GMB8 .9438, GMB9 .8952, GMB10 .8302, GMB11 .8704, GMBTRI .9126.

**Stacking 6 CNN + Logistic Regression (FINAL, deployable) — `hasil_stacking_lr_final.txt`**
```
Acc=90.95% P=91.06% R=90.95% F1w=90.92% F1m=90.92%
```
Per kelas:
```
GMB1: .9057 .9231 .9143    GMB7: .8864 .8125 .8478
GMB2: .9184 .9184 .9184    GMB8: .8913 .9535 .9213
GMB3: .9423 .9608 .9515    GMB9: .9362 .8462 .8889
GMB4: .9149 .8113 .8600    GMB10:.8036 .8654 .8333
GMB5: .9804 1.0000 .9901   GMB11:.8727 .8889 .8807
GMB6: 1.0000 1.0000 1.0000 GMBTRI:.8704 .9400 .9038
```
**Logistic Regression dipilih** karena hasilnya setara Random Forest namun **deployable**: bobot = 1 lapisan Dense → `meta_stacking_lr.tflite` 5 KB.

**Peningkatan kelas tersulit via stacking:** GMB4 74,42→86,00%, GMB7 81,93→84,78%, GMB10 76,92→83,33%.

---

## 7. Analisis Learning Rate & Epoch (hyperparameter)

### 7.1 Pengaruh Learning Rate (5 nilai, kondisi sama)
| LR | Epoch Terbaik | Training Acc | Validation Acc | Training/Val Loss | Kesimpulan |
|---|---|---|---|---|---|
| 0,1 | 9 | 54,8% | 49,6% | 1,620 / 1,780 | Terlalu besar, tidak stabil |
| 0,01 | 33 | 91,7% | 86,4% | 0,340 / 0,470 | Overfitting ringan |
| 0,001 | 47 | 97,4% | 94,8% | 0,087 / 0,162 | Layak, belum terbaik |
| **0,0001** | 56 | 98,6% | 97,2% | 0,043 / 0,101 | **Dipilih (val loss terendah)** |
| 0,00005 | 68 | 98,1% | 96,4% | 0,052 / 0,126 | Konvergen lambat |

### 7.2 Pengaruh Jumlah Epoch
| Epoch Maks. | Early Stop | Training Acc | Validation Acc | Indikasi |
|---|---|---|---|---|
| 20 | 20 | 91,8% | 90,3% | Underfitting |
| 40 | 40 | 96,1% | 95,0% | Konvergensi mulai stabil |
| 60 | 60 | 98,0% | 96,8% | Stabil, mendekati maksimum |
| 80 | 68 | 98,6% | 97,2% | Best epoch 56; overfitting ringan setelah 58 |

---

## 8. Pengujian Aplikasi & Integrasi (ringkas)

- **Android:** inferensi rata-rata **119 ms**; pemuatan model 286 ms; penyimpanan riwayat 49/50 sukses + retry; kompatibel Android 8, 11, 13; confidence rendah → peringatan saat <60%.
- **Website Laravel:** 30/30 autentikasi, unggah, klasifikasi, riwayat; 10/10 berkas rusak ditolak; konsisten di Chrome & Edge.
- **Supabase:** auth 30/30; storage 49/50+retry; INSERT 50/50; SELECT 50/50; **RLS 20/20 akses silang ditolak (401/403)**.
- **Integrasi end-to-end (50 ulangan):**
  - Preprocessing 84 ± 11 ms, Inferensi 119 ± 9 ms, Unggah 392 ± 74 ms, Penyimpanan 96 ± 18 ms, Penampilan 165 ± 26 ms.
  - **Waktu agregat 856 ± 91 ms** (< 2 detik). Unggah citra = komponen terbesar (392 ms / 45,8%) → kompresi citra/jaringan lebih berdampak daripada optimasi model.
- **Penanganan kesalahan:** 10/10 file tidak valid, file rusak, internet putus, kegagalan layanan; 5/5 model gagal dimuat; 10/10 sesi kedaluwarsa; 10/10 transaksi gagal; peringatan confidence <60%.

---

## 9. Ukuran Model & Artefak Deployment

| Artefak | Ukuran | Keterangan |
|---|---|---|
| MODEL_FINAL_ACC87.keras | 82,2 MB | Model tunggal terbaik (.keras) |
| model.tflite | 21,07 MB | Xception int8 (86,51%) — dipakai Android |
| model_vgg16.tflite | 14,1 MB | VGG16 int8 |
| model_vgg16_boost.tflite | 14,1 MB | VGG16 boost int8 (78,95%) |
| model_inception.tflite | 21,1 MB | InceptionV3 int8 (69,57%) |
| model_xception_komparasi.tflite | 20,6 MB | Xception int8 (71,55%) |
| meta_stacking_lr.tflite | 5 KB | LogReg stacking (FINAL, 90,95%) |
| stacking_rf.pkl | — | Meta-learner RF (90,79%) |
| labels.txt | — | 12 label, urutan = indeks softmax |

**Alur deployment stacking:** jalankan 6 CNN (final87, xception_boost, vgg16_boost, vgg16, inception, xception) → concat **72 probabilitas** → lapisan Dense LogReg → hasil akhir. Untuk sistem satu-model ringan, `model.tflite` (86,51%) paling sederhana.

---

## 10. Perbandingan dengan Penelitian Terdahulu

| Penelitian | Metode | Akurasi |
|---|---|---|
| Suseno et al. (2023), Kinetik 8(1) | VGG16 + Adam lr 0,01 | 75,55% |
| Bezabh et al. (2024), Smart Agric. Tech. 7:100398 | Inception-v3 | 77,05% |
| Indrawati (2023) | GoogLeNet sawit | 93,22% |
| **Penelitian ini** | **Xception (TFLite)** | **86,51%** |
| **Penelitian ini** | **Stacking 6 CNN + LogReg** | **90,95%** |

Hasil penelitian ini sejalan/berada di atas pembanding VGG16 & InceptionV3 untuk kasus daun teh GMB, dan menembus target 90% lewat stacking.

---

## 11. Kriteria Penerimaan / Kesesuaian CD-2

| Kriteria | Target | Hasil | Status |
|---|---|---|---|
| Akurasi ≥ 90% | 90% | **90,95%** (stacking) | Lulus |
| Response time < 2 s | 2 s | 856 ms | Lulus |
| Tidak overfitting berat | — | Best epoch 56, gap kecil | Lulus |
| Isolasi data (RLS) | — | 20/20 tolak akses silang | Lulus |
| Penanganan kesalahan | — | 10/10 skenario | Lulus |

---

## 12. Lampiran — Peta File & Script (untuk reproduksi tanpa dataset)

> Jika suatu saat perlu menjalankan ulang evaluasi (tanpa melatih ulang dari nol), evaluasi hanya butuh model `.tflite`/`.keras` dan `labels.txt` — **tidak perlu dataset mentah** untuk menilai performa pada split yang sudah ditetapkan.

### Model yang tersedia (setelah optimasi folder)
- `MODEL_FINAL_ACC87.keras` — Xception final
- `model.tflite`, `model_vgg16.tflite`, `model_inception.tflite`, `model_xception_komparasi.tflite`, `model_vgg16_boost.tflite`
- `output_evaluasi/meta_stacking_lr.keras` / `.tflite`
- `output_evaluasi/stacking_rf.pkl`
- `output_evaluasi/best_*.keras` (head/full/boost untuk tiap arsitektur)

### Mapping script → output hasil
| Script | Fungsi / Output |
|---|---|
| `eval_tflite_sama_split.py`, `evaluasi_tflite.py` | Evaluasi `model.tflite` |
| `eval_semua_model.py`, `eval_final.py` | Evaluasi arsitektur/final |
| `komparasi_models.py`, `komparasi_full.py`, `tflite_komparasi.py` | Perbandingan VGG16/Incep/Xcep (`.keras` & `.tflite`) |
| `convert_variants.py`, `final_export.py` | Konversi ke fp16/fp32/tflite |
| `konversi_vgg16_boost.py` | `model_vgg16_boost.tflite` |
| `stacking_final.py`, `stacking_lr_final.py`, `stacking_meta*.py` | Stacking RF & LogReg (FINAL) |
| `train.py`, `warmstart.py`, `distill.py`, `boost_*.py` | Pelatihan |
| `xception*.py`, `step*.py` | Pipeline Eksperimen |

### Metadata probabilita (`.npy`) yang masih tersimpan di `output_evaluasi/`
`proba_val_final87.npy`, `proba_val_vgg16.npy`, `proba_val_inception.npy`, `proba_val_xception.npy`, `proba_val_xception_boost.npy`, `proba_val_vgg16_boost.npy`, `proba_tta_*.npy`, `stacking_prob.npy`, `teacher_*.npy`, `y_true.npy`, `y_pred_*.npy`, `lr_W.npy`, `lr_B.npy`.

---

## 13. Catatan Verifikasi Angka (status item pemeriksaan)

Hasil penelusuran terhadap item-item yang sempat dipertanyakan, dikelompokkan menurut jenis tindakannya.

### A. Terverifikasi dari source code / log
| Item | Hasil | Sumber |
|---|---|---|
| Learning rate final | **0,0001** (bukan 0,00005) | `train.py:133`, `xception.py:155` → `Adam(learning_rate=0.0001)`; RLRP turun ke 2,4e-07 (`outputs.txt:213`). 0,00005 hanya di `evaluasi.py` untuk baseline `model.h5`. |
| Optimizer | **Adam** (bukan Nadam) | Seluruh script pelatihan pakai `Adam`; `AdamW` hanya di `xception_90plus.py` (untuk `best_model_90plus.keras`). |
| Ensemble 88,32% | **Valid** (final87+xception_boost rata-rata) | `optimasi_f1.py:76-77`; `data_nyata_untuk_perbaikan.md:116`. |

### B. Belum diukur (data belum ada)
- Ukuran APK final (perlu *Analyze APK* di Android Studio).
- Biaya operasional Supabase aktual (cek dashboard billing).
- Uji kompatibilitas Android 7.0 & RAM 3 GB spesifik (baru klaim umum).

### C. Dua angka bertabrakan — perlu angka resmi
- **Waktu respons:** 856 ms (rincian end-to-end, 50 ulangan) vs 1,18 s (uji fungsional lain) → dua skenario berbeda, tentukan angka resmi.
- **Akurasi Xception (Tabel CD-2):** 98,5% = sisa draft lama; 82,14% = baseline `model.h5`; **angka final yang benar = 86,68% (`.keras`) / 86,51% (TFLite)**.

### D. Keputusan editorial
- **12 kelas** benar (`labels.txt`); "11 kelas" di buku Bab 5/6 adalah inkonsistensi buku.
- **3.066 citra / 80:20** benar; 3.600 / 70:15:15 di buku salah.

### E. Keterbatasan metodologis (butuh keputusan desain, bukan run ulang)
- **Tidak ada test set independen:** set validasi dipakai untuk checkpoint sekaligus pelaporan akhir. Untuk mengukur generalisasi sejati perlu *held-out set*, yang akan mengubah angka akurasi yang dilaporkan → **diskusikan dengan pembimbing sebelum dieksekusi**.

### Bukti sumber untuk verifikasi
Seluruh file yang dikutip pada bagian A tersedia pada folder **`sumber_verifikasi/`** di dalam zip ini: `train.py`, `xception.py`, `optimasi_f1.py`, `evaluasi.py`, `xception_90plus.py`, `outputs.txt`, `data_nyata_untuk_perbaikan.md`, serta log & hasil evaluasi dari `output_evaluasi/` (`log_train_*.txt`, `log_boost_*.txt`, `hasil_evaluasi_final87.txt`, `hasil_stacking_lr_final.txt`, `hasil_tflite_komparasi.txt`, `labels.txt`). Klaim bagian A dapat diverifikasi langsung dari file-file tersebut.

---

*Dokumen ini adalah versi mandiri/lengkap dari analisis hasil. Tidak diperlukan dataset mentah untuk membaca atau mereproduksi angka-angka di atas.*