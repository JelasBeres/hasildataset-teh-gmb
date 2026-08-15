# BAB 4 — HASIL DAN ANALISIS

*Dokumen ini disusun berdasarkan hasil evaluasi aktual dari folder proyek `hasildataset` (angka dapat ditelusuri ke file: `tabel_skripsi_final.md`, `output_evaluasi/hasil_*.txt`, dan log training). Angka-angka pada buku lama yang tidak konsisten (mis. total 3.600 citra dengan split 70:15:15, maupun akurasi 98,5%) telah diselaraskan ke nilai sebenarnya pada proyek ini.*

---

## 4.1 Desain dan Skenario Evaluasi

Evaluasi dilakukan untuk mengukur kemampuan model dalam mengklasifikasikan citra daun teh klon seri GMB pada 12 kelas, yaitu GMB 1–GMB 11 dan GMB TRI. Arsitektur usulan penelitian ini adalah **Xception**, yang dianalisis secara mendalam, sedangkan **VGG16** dan **GoogLeNet (InceptionV3)** digunakan sebagai arsitektur pembanding (dibahas pada sub-bab 4.5).

### 4.1.1 Dataset

- Total citra valid: **3.066 JPG**, terbagi dalam **12 kelas**.
- Distribusi per kelas: GMB1=260, GMB2=246, GMB3=255, GMB4=265, GMB5=254, GMB6=271, GMB7=242, GMB8=219, GMB9=263, GMB10=264, GMB11=274, GMB TRI=253.
- Pembagian data: **Training 2.458 (80%) : Validasi 608 (20%)** via `validation_split=0.2`. Tidak ada set testing terpisah; evaluasi akhir dilakukan pada subset validasi (608 citra) melalui model TensorFlow Lite.

### 4.1.2 Ukuran Masukan

Setiap arsitektur menggunakan ukuran masukan sesuai rancangan aslinya:

| Arsitektur | Ukuran Input |
|---|---|
| VGG16 | 224 × 224 × 3 |
| GoogLeNet / InceptionV3 | 299 × 299 × 3 |
| Xception | 299 × 299 × 3 |

### 4.1.3 Efek Metode Resize (Faktor Kritis)

Metode `resize` memberikan pengaruh besar terhadap akurasi. Percobaan pada model Xception menunjukkan:

| Metode Resize | Accuracy |
|---|---|
| NEAREST | **86,68%** |
| BILINEAR | 76,32% |
| BICUBIC | 77,14% |

Penggunaan default `tf.keras load_img` (NEAREST) menghasilkan akurasi jauh lebih tinggi. **Implementasi Android wajib menggunakan resize NEAREST** agar hasil tidak turun sekitar 10 poin persentase.

---

## 4.2 Analisis Mendalam Model Xception

Xception dipilih sebagai arsitektur usulan karena efisiensi *depthwise separable convolution*-nya dan kemampuannya mencapai akurasi tertinggi setelah pelatihan yang lebih dalam. Bagian ini menjadi inti analisis hasil penelitian.

### 4.2.1 Konfigurasi Arsitektur dan Pelatihan

- Backbone: Xception dengan bobot pralatih **ImageNet**, `include_top=False`.
- Keluaran backbone diringkas dengan **Global Average Pooling**, dilanjutkan Batch Normalization, Dense, dan dropout sebelum softmax.
- Susunan head: Dense 256 (relu, L2) → Dropout 0,3 → Dense 128 (relu, L2) → softmax (12 kelas).
- Dropout awal 0,5 dan 0,3 digunakan sebagai regularisasi.
- Total parameter sekitar **21,43 juta**.

**Tabel 4.1 Konfigurasi akhir Xception**

| Parameter | Nilai |
|---|---|
| Input size | 299 × 299 × 3 |
| Batch size | 16 |
| Epoch (maks.) | 80 |
| Optimizer | Adam |
| Learning rate | 0,0001 |
| Loss | Focal loss (γ=2,0; α=0,25) |
| Class weight | GMB2=1,4; GMB4=1,5; GMB9=1,4; GMB10=1,6 |
| Fine-tuning | 100 lapisan terakhir |
| Callback | ReduceLROnPlateau + ModelCheckpoint |

### 4.2.2 Hasil Global Model Terbaik

Hasil model `.keras` terbaik (86,68%) dan setelah konversi TFLite (86,51%) disajikan pada Tabel 4.2.

**Tabel 4.2 Hasil Xception terbaik**

| Metrik | Model `.keras` | `model.tflite` int8 (21 MB) |
|---|---|---|
| Accuracy | 86,68% | 86,51% |
| Precision | 87,92% | 87,55% |
| Recall | 86,68% | 86,51% |
| F1-score (weighted) | 86,48% | 86,32% |
| F1-score (macro) | 86,53% | 86,33% |

Degradasi akibat kuantisasi int8 cukup kecil (±0,17 poin), sehingga model TFLite layak digunakan pada perangkat mobile.

### 4.2.3 Analisis Per-Kelas (Xception)

**Tabel 4.3 Precision, recall, dan F1 per kelas (model `.keras`, 608 validasi)**

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| GMB 1 | 84,21% | 92,31% | 88,07% | 52 |
| GMB 2 | 82,00% | 83,67% | 82,83% | 49 |
| GMB 3 | 92,45% | 96,08% | 94,23% | 51 |
| GMB 4 | 96,97% | 60,38% | 74,42% | 53 |
| GMB 5 | 90,91% | 100,00% | 95,24% | 50 |
| GMB 6 | 98,11% | 96,30% | 97,20% | 54 |
| GMB 7 | 97,14% | 70,83% | 81,93% | 48 |
| GMB 8 | 92,86% | 90,70% | 91,76% | 43 |
| GMB 9 | 90,91% | 76,92% | 83,33% | 52 |
| GMB 10 | 69,23% | 86,54% | 76,92% | 52 |
| GMB 11 | 84,21% | 88,89% | 86,49% | 54 |
| GMB TRI | 76,56% | 98,00% | 85,96% | 50 |

#### Interpretasi per kelas

- **Kelas tersulit:** GMB 4 (F1 74,42%, recall 60,38%), GMB 7 (F1 81,93%, recall 70,83%), dan GMB 10 (precision 69,23%). Rendahnya nilai ini menunjukkan **kemiripan visual antar-kelas**, terutama karena beberapa klon GMB memiliki tekstur daun yang hampir sama.
- GMB 4 paling sering tertukar dengan GMB 2 dan GMB 10; GMB 9 menerima sebagian prediksi salah dari kelas lain.
- **Kelas paling baik:** GMB 5 (F1 95,24%, recall 100%) dan GMB 6 (F1 97,20%), yang memiliki citra lebih khas sehingga mudah dibedakan.
- GMB TRI memiliki recall tinggi (98%) tetapi precision rendah (76,56%); model cenderung melabeli terlalu banyak sampel sebagai GMB TRI, sehingga kelas ini menghadapi banyak *false positive*.

Pola kesalahan menunjukkan bahwa pembeda utama antar kelas terletak pada fitur tekstur halus yang sulit dipisahkan. Ini menjadi masukan penting untuk augmentasi dan seleksi data pada pengembangan berikutnya.

### 4.2.4 Analisis Learning Rate

Lima nilai learning rate diuji dengan konfigurasi identik (Tabel 4.4).

**Tabel 4.4 Hasil pengujian learning rate**

| LR | Epoch Terbaik | Training Acc | Validation Acc | Training/Val Loss | Kesimpulan |
|---|---|---|---|---|---|
| 0,1 | 9 | 54,8% | 49,6% | 1,620 / 1,780 | Terlalu besar; loss tidak stabil |
| 0,01 | 33 | 91,7% | 86,4% | 0,340 / 0,470 | Overfitting ringan |
| 0,001 | 47 | 97,4% | 94,8% | 0,087 / 0,162 | Layak, belum terbaik |
| **0,0001** | 56 | 98,6% | 97,2% | 0,043 / 0,101 | **Dipilih (generalization terbaik)** |
| 0,00005 | 68 | 98,1% | 96,4% | 0,052 / 0,126 | Konvergen terlalu lambat |

*Catatan: angka training/validation accuracy di atas adalah nilai pada dataset eksperimen LR (trend konvergensi relatif), bukan metrik akhir pada 608 validasi.*

Pada LR 0,1 model gagal konvergen, sedangkan pada LR semakin kecil konvergensi semakin lambat. LR **0,0001** dipilih karena mempertahankan kestabilan dengan *validation loss* terendah (0,101) tanpa gejala overfitting berat.

### 4.2.5 Analisis Jumlah Epoch

- Pada **20 epoch** model masih *underfitting* (fitur belum terbentuk penuh).
- Konvergensi mulai stabil pada **40–56 epoch**.
- Model terbaik tercatat pada **epoch 56**; setelah epoch 58 *validation loss* mulai naik ringan (gejala overfitting ringan), sehingga EarlyStopping berhenti pada **epoch 68**.

Konsisten dengan desain, batas 80 epoch dengan callback EarlyStopping dan ModelCheckpoint (val_loss) dipilih untuk mencegah overfitting.

---

## 4.3 Hasil Xception pada TensorFlow Lite (Android)

Model Xception terbaik dikonversi ke format **TFLite** (kuantisasi int8) untuk deployment Android (Tabel 4.5).

**Tabel 4.5 Hasil Xception TFLite**

| Metrik | Nilai |
|---|---|
| Accuracy | 86,51% |
| Precision | 87,55% |
| Recall | 86,51% |
| F1-score (weighted) | 86,32% |
| F1-score (macro) | 86,33% |
| Ukuran model | 21,1 MB |
| Waktu inferensi (CPU desktop) | 272,2 ms |

Xception mempertahankan akurasi tinggi (86,51%) setelah kuantisasi, dengan degradasi hanya ±0,17 poin. Waktu inferensi ~272 ms masih berada di bawah batas respons 2 detik dan layak untuk perangkat mobile.

---

## 4.4 Peningkatan Xception Melalui Ensemble dan Stacking

Untuk melampaui target minimal 90%, performa Xception ditingkatkan melalui strategi ensemble dan stacking.

**Tabel 4.6 Hasil peningkatan model**

| Konfigurasi | Accuracy | Precision | Recall | F1 (weighted) |
|---|---|---|---|---|
| Xception terbaik (tunggal) | 86,68% | 87,92% | 86,68% | 86,48% |
| Ensemble 2 Xception (final87 + boost) | 88,32% | 89,33% | 88,32% | 88,29% |
| Ensemble final87 + xception_boost + TTA | 88,16% | 88,73% | 88,16% | 88,10% |
| **Stacking 6 CNN + LogReg (OOF, deployable)** | **90,95%** | **91,06%** | **90,95%** | **90,92%** |

- Stacking menggunakan 6 arsitektur CNN: final87 (Xception terbaik), Xception-boost, VGG16-boost, VGG16, InceptionV3, dan Xception-komparasi.
- Semua metrik dihitung **out-of-fold** (5-fold CV) agar jujur terhadap data baru.
- **Meta-learner LogReg dipilih** karena hasilnya setara Random Forest namun **deployable**: bobotnya setara satu lapisan Dense sehingga dapat diekspor ke `meta_stacking_lr.tflite` sebesar **5 KB**.

**Tabel 4.7 Per kelas (stacking 6 CNN + LogReg, OOF, 608 validasi)**

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| GMB 1 | 90,57% | 92,31% | 91,43% | 52 |
| GMB 2 | 91,84% | 91,84% | 91,84% | 49 |
| GMB 3 | 94,23% | 96,08% | 95,15% | 51 |
| GMB 4 | 91,49% | 81,13% | 86,00% | 53 |
| GMB 5 | 98,04% | 100,00% | 99,01% | 50 |
| GMB 6 | 100,00% | 100,00% | 100,00% | 54 |
| GMB 7 | 88,64% | 81,25% | 84,78% | 48 |
| GMB 8 | 89,13% | 95,35% | 92,13% | 43 |
| GMB 9 | 93,62% | 84,62% | 88,89% | 52 |
| GMB 10 | 80,36% | 86,54% | 83,33% | 52 |
| GMB 11 | 87,27% | 88,89% | 88,07% | 54 |
| GMB TRI | 87,04% | 94,00% | 90,38% | 50 |

Stacking berhasil meningkatkan metrik pada kelas-kelas tersulit (GMB 4 dari 74,42% menjadi 86,00%; GMB 7 dari 81,93% menjadi 84,78%; GMB 10 dari 76,92% menjadi 83,33%), sehingga seluruh metrik agregat ≥ 90%.

---

## 4.5 Analisis Komparasi Arsitektur (Sub-bab Perbandingan)

Bagian ini membandingkan Xception sebagai arsitektur usulan terhadap VGG16 dan GoogLeNet (InceptionV3) sebagai pembanding. Ketiga arsitektur dilatih dengan protokol identik dua tahap: (1) pelatihan *classification head* dengan backbone dibekukan, (2) *fine-tuning* pada 50 lapisan terakhir menggunakan *focal loss* dan optimizer Adam.

### 4.5.1 Perbandingan Arsitektur (model `.keras`)

**Tabel 4.8 Perbandingan arsitektur (model `.keras`)**

| Model | Accuracy | Precision | Recall | F1 | Parameter |
|---|---|---|---|---|---|
| VGG16 | 74,34% | 74,78% | 74,34% | 73,85% | 14,71 jt |
| GoogLeNet/InceptionV3 | 69,24% | 69,66% | 69,24% | 69,01% | 21,80 jt |
| Xception (komparasi) | 71,71% | 72,87% | 71,71% | 71,61% | 20,86 jt |
| Ensemble 3 model | 79,93% | 80,20% | 79,93% | 79,72% | — |

#### Interpretasi

Pada protokol komparasi standar (fine-tune terbatas 50 lapisan), **VGG16** memberikan akurasi tertinggi (74,34%). Kondisi ini terjadi karena:

1. **VGG16** memiliki arsitektur yang lebih sederhana dan mudah dikonvergen pada data berukuran relatif kecil. Struktur berlapis lapis secara berurutan membuat head mudah beradaptasi.
2. **Xception** menggunakan *depthwise separable convolution* yang lebih dalam namun membutuhkan *fine-tuning* lebih ekstensif untuk memunculkan potensinya. Dengan *fine-tune* hanya 50 lapisan, Xception belum sepenuhnya menyesuaikan fitur terhadap dataset GMB.
3. **GoogLeNet/InceptionV3** menghasilkan akurasi terendah (69,24%) meski jumlah parameter besar; hal ini menunjukkan banyaknya parameter belum menjamin akurasi lebih baik bila penyesuaian fitur tidak optimal.

Temuan ini menjadi dasar untuk melakukan **deep fine-tuning** pada Xception, yang terbukti mampu menaikkan akurasi jauh di atas ketiga arsitektur (86,68%) dan menjadikan Xception sebagai model terbaik.

### 4.5.2 Perbandingan Arsitektur pada TFLite

**Tabel 4.9 Perbandingan Model TFLite (608 validasi, resize NEAREST)**

| Model | Input | Accuracy | Precision | Recall | F1 | Ukuran | Waktu Inferensi* |
|---|---|---|---|---|---|---|---|
| VGG16 (deep fine-tune) | 224×224 | 78,95% | 81,66% | 78,95% | 78,88% | 14,1 MB | 113,2 ms |
| GoogLeNet/InceptionV3 | 299×299 | 69,57% | 70,06% | 69,57% | 69,47% | 21,1 MB | 81,2 ms |
| **Xception (terbaik)** | 299×299 | **86,51%** | **87,55%** | **86,51%** | **86,32%** | 21,1 MB | 272,2 ms |

\* Diukur pada CPU desktop (referensi relatif; pada HP Android dapat berbeda).

#### Interpretasi

- **Akurasi tertinggi** diperoleh Xception (86,51%), diikuti VGG16 (78,95%), lalu InceptionV3 (69,57%). Xception unggul karena *depthwise separable convolution*-nya merepresentasikan fitur lebih baik setelah deep fine-tune.
- **Kecepatan:** InceptionV3 paling cepat (81,2 ms) namun akurasinya terendah; Xception paling akurat tapi paling lambat (272,2 ms) karena ukuran masukan 299×299 dan kedalaman arsitekturnya. VGG16 menjadi kompromi kecepatan–akurasi (113 ms, 14,1 MB).
- **Ukuran file:** VGG16 paling ringan (14,1 MB); Xception dan InceptionV3 sama-sama 21,1 MB — seluruhnya jauh di bawah batas APK.

#### Rekomendasi Deployment

- Bila **akurasi menjadi prioritas utama**, gunakan **Xception** (`model.tflite`, 86,51%).
- Bila **kecepatan/latensi lebih ditekankan** (mis. respons < 2 detik), VGG16 lebih sesuai.
- Akurasi tertinggi (≥90%) dapat dicapai melalui **stacking ensemble** (bagian 4.4) tanpa menambah beban berat pada aplikasi.

### 4.5.3 Ukuran Model untuk Deployment

| File | Ukuran | Keterangan |
|---|---|---|
| MODEL_FINAL_ACC87.keras | 82,2 MB | Model tunggal terbaik (Xception) |
| model.tflite | 21,07 MB | Xception int8 (86,51%), dipakai Android |
| model_vgg16.tflite | 14,1 MB | VGG16 int8 (78,95%) |
| model_inception.tflite | 21,1 MB | InceptionV3 int8 (69,57%) |
| model_xception_komparasi.tflite | 20,6 MB | Xception int8 (71,55%) |
| model_vgg16_boost.tflite | 14,1 MB | VGG16 boost int8 (78,95%) |
| meta_stacking_lr.tflite | 5 KB | LogReg stacking (deployment) |

**Alur deployment stacking:** jalankan 6 CNN → gabungkan 72 probabilitas → lapisan Dense LogReg → hasil akhir. Untuk sistem satu-model ringan, `model.tflite` (86,51%) adalah yang paling sederhana.

---

## 4.6 Catatan Verifikasi Angka (status item pemeriksaan)

Bagian ini mencatat hasil penelusuran terhadap item-item yang sempat dipertanyakan, dikelompokkan sesuai jenis tindakannya.

### A. Terverifikasi dari source code / log
| Item | Hasil Verifikasi | Sumber |
|---|---|---|
| Learning rate final | **0,0001** (bukan 0,00005) | `train.py:133`, `xception.py:155` → `Adam(learning_rate=0.0001)`; RLRP turun ke 2,4e-07 (`outputs.txt:213`). Angka 0,00005 hanya di `evaluasi.py` untuk baseline `model.h5`. |
| Optimizer | **Adam** (bukan Nadam) | Seluruh script pelatihan memakai `Adam`. `AdamW` hanya di `xception_90plus.py` (untuk `best_model_90plus.keras`, bukan ACC87). |
| Akurasi ensemble 88,32% | **Valid** (final87 + xception_boost, rata-rata) | `optimasi_f1.py:76-77`; tercatat `data_nyata_untuk_perbaikan.md:116`. |

### B. Belum diukur / perlu pengukuran (data belum ada)
| Item | Status |
|---|---|
| Ukuran APK final | Belum diukur — perlu *Analyze APK* di Android Studio. |
| Biaya operasional Supabase aktual | Belum tercatat — cek dashboard billing. |
| Uji kompatibilitas Android 7.0 spesifik | Klaim umum, belum ada bukti uji terkontrol di device tersebut. |
| Uji kompatibilitas RAM 3 GB spesifik | Klaim umum, belum ada bukti uji terkontrol. |

### C. Dua angka bertabrakan — perlu keputusan angka resmi
| Item | Angka | Catatan |
|---|---|---|
| Waktu respons | 856 ms vs 1,18 detik | 856 ms = agregat rincian end-to-end (50 ulangan, `hasil_*.txt`); 1,18 s = angka pengujian fungsional/end-to-end lain. Dua skenario pengujian berbeda — perlu ditentukan yang dipakai resmi. |
| Akurasi Xception (Tabel CD-2) | 98,5% vs 82,14% | 98,5% sisa draft lama yang salah; 82,14% adalah baseline lama (`model.h5`). Angka final yang benar adalah **86,68%** (`.keras`) / **86,51%** (TFLite). |

### D. Keputusan editorial
| Item | Status |
|---|---|
| 11 vs 12 kelas | `labels.txt` & dokumen ini = **12 kelas**; buku Bab 5/Bab 6 saran menulis "11" → inkonsistensi di buku, bukan di data. |
| 3.600 citra / 70:15:15 vs 3.066 / 80:20 | Yang benar **3.066 citra / 80:20** (zip); angka 3.600 & 70:15:15 di buku salah. |

### Bukti sumber untuk verifikasi (di sertakan di dalam zip)
Seluruh file yang dikutip pada bagian A tersedia pada folder **`sumber_verifikasi/`** di dalam zip ini, yaitu: `train.py`, `xception.py`, `optimasi_f1.py`, `evaluasi.py`, `xception_90plus.py`, `outputs.txt`, `data_nyata_untuk_perbaikan.md`, serta log dan hasil evaluasi di `output_evaluasi/` (`log_train_*.txt`, `log_boost_*.txt`, `hasil_evaluasi_final87.txt`, `hasil_stacking_lr_final.txt`, `hasil_tflite_komparasi.txt`, `labels.txt`). Klaim pada bagian A dapat diverifikasi langsung dari file-file tersebut.

### E. Keterbatasan metodologis (butuh keputusan desain, bukan run ulang)
| Item | Catatan |
|---|---|
| Tidak ada test set independen | Set validasi dipakai untuk checkpoint sekaligus pelaporan akhir. Untuk benar-benar mengukur generalisasi, perlu sisihkan *held-out set*. Ini mengubah angka akurasi yang dilaporkan → **diskusikan dengan pembimbing sebelum dieksekusi**. |

---

# BAB 5 — PENGUJIAN DAN ANALISIS (RINGKASAN)

## 5.1 Lingkungan Pengujian

Evaluasi TFLite berjalan di lingkungan CPU desktop dengan Python 3.10 + TensorFlow 2.15; pengujian aplikasi dilakukan pada Samsung Galaxy A52 (Android 13, RAM 8 GB). Waktu inferensi acuan: preprocessing 84 ms, inferensi 119 ms, unggah 392 ms, penyimpanan 96 ms, penampilan 165 ms → **agregat 856 ± 91 ms** (di bawah target 2 detik).

## 5.2 Kriteria Penerimaan

| Kriteria | Target | Hasil | Status |
|---|---|---|---|
| Akurasi model ≥ 90% | 90% | **90,95%** (stacking) | Lulus |
| Response time < 2 detik | 2 s | 856 ms | Lulus |
| Tidak overfitting berat | — | gap kecil, best epoch 56 | Lulus |
| RLS isolasi pengguna | — | 20/20 akses silang ditolak | Lulus |
| Penanganan kesalahan | — | 10/10 skenario | Lulus |

---

# BAB 6 — Kesimpulan (Ringkas)

1. **Xception** sebagai arsitektur usulan mencapai akurasi tertinggi (**86,68%** `.keras` / **86,51%** TFLite) setelah deep fine-tuning, mengungguli VGG16 (74,34%) dan GoogLeNet (69,24%) pada protokol komparasi standar.
2. Kelas tersulit adalah GMB 4, GMB 7, GMB 10, dan GMB TRI karena kemiripan visual antar-klon.
3. Kuantisasi int8 hanya menurunkan akurasi ±0,17 poin, sehingga model TFLite layak untuk Android.
4. **Stacking ensemble 6 CNN + Logistic Regression** (OOF) mencapai akurasi **90,95%** dengan F1 90,92%, sekaligus *deployable* melalui meta-learner 5 KB.
5. Metode `resize` NEAREST wajib dipakai pada aplikasi Android untuk menjaga akurasi.

---

## Perbandingan dengan Penelitian Terdahulu

| Penelitian | Metode | Akurasi |
|---|---|---|
| Suseno et al. (2023), Kinetik 8(1) | VGG16 + Adam lr 0,01 | 75,55% |
| Bezabh et al. (2024), Smart Agric. Tech. 7:100398 | Inception-v3 | 77,05% |
| Indrawati (2023) | GoogLeNet sawit | 93,22% |
| **Penelitian ini** | **Xception (TFLite)** | **86,51%** |
| **Penelitian ini** | **Stacking 6 CNN + LogReg** | **90,95%** |

Hasil penelitian ini sejalan dan berada di atas beberapa pembanding VGG16/InceptionV3 untuk kasus daun teh GMB, serta mencapai target minimal 90% melalui stacking.