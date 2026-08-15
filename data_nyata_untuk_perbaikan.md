# DATA NYATA PROYEK — untuk perbaikan Bab 5 skripsi
# Folder proyek: C:\Users\LENOVO\Downloads\hasildataset\hasildataset\

## 1. DATASET (kondisi saat ini)
Total: **3066 citra JPG** di folder `dataset/` (12 kelas).
Struktur: `dataset/<NamaKelas>/<NamaKelas singkat>/*.jpg`

Jumlah citra per kelas:
| Kelas | Jumlah |
|---|---|
| GMB 1 | 260 |
| GMB 2 | 246 |
| GMB 3 | 255 |
| GMB 4 | 265 |
| GMB 5 | 254 |
| GMB 6 | 271 |
| GMB 7 | 242 |
| GMB 8 | 219 |
| GMB 9 | 263 |
| GMB 10 | 264 |
| GMB 11 | 274 |
| GMB TRI | 253 |
| **Total** | **3066** |

### Pembagian data yang SESUNGGUHNYA (dari kode xception.ipynb)
- Menggunakan `validation_split=0.2` pada `ImageDataGenerator`.
- **TIDAK ada split testing terpisah**, TIDAK ada seed 42, TIDAK stratified.
- Mekanisme Keras: 20% **file pertama** dari daftar terurut per kelas dipakai validasi.
- Hasil aktual split (3066 citra): **Training = 2458 (80%)**, **Validation = 608 (20%)**.
- Validasi per kelas (dari eval TFLite): GMB1=52, GMB2=49, GMB3=51, GMB4=53, GMB5=50, GMB6=54, GMB7=48, GMB8=43, GMB9=52, GMB10=52, GMB11=54, GMB TRI=50.

### Inkonsistensi yang harus dibenahi
- `output_evaluasi/hasil_evaluasi.txt` memakai **616 validasi** (dataset LAMA / sebelum ada citra dihapus).
- `output_evaluasi/hasil_evaluasi_tflite.txt` memakai **608 validasi** (dataset SEKARANG).
- Angka yang dipakai di skripsi sebaiknya konsisten dengan dataset sekarang (608).

## 2. KONFIGURASI TRAINING (satu-satunya di xception.ipynb)
| Parameter | Nilai |
|---|---|
| Arsitektur | Xception (imagenet, include_top=False) |
| Input size | 299 x 299 x 3 |
| Batch size | 16 |
| Epoch maksimum | 80 |
| Optimizer | **Adam** |
| Learning rate | 0,0001 |
| Loss | focal loss gamma=2,0, alpha=0,25 |
| Class weight | Selektif: GMB2=1,4; GMB4=1,5; GMB9=1,4; GMB10=1,6 (lainnya 1,0) |
| Dropout | 0,5 dan 0,3 (2 lapis) + BatchNormalization |
| Dense head | Dense 256 (relu, l2 1e-4) + Dense 128 (relu, l2 1e-4) + Dense 12 (softmax) |
| Fine-tuning | **50 layer terakhir** di-trainable (freeze base_model.layers[:-50]) |
| Augmentasi | rotation 25, zoom 0,2, shear 0,15, brightness [0.8,1.2], shift 0,15, horizontal_flip, fill nearest |
| Callback | **ReduceLROnPlateau** (val_loss, factor 0,3, patience 5, min_lr 1e-7) + **ModelCheckpoint** (val_loss, save_best_only) |
| **Catatan** | **TIDAK memakai EarlyStopping** |
| Simpan model | best_model.keras |

## 3. HASIL EVALUASI NYATA (file yang ada)

### 3a. `output_evaluasi/hasil_evaluasi.txt` — evaluasi model.keras (616 validasi, dataset lama)
- Accuracy 82,14% | Precision 83,49% | Recall 82,14% | F1-score 81,56%

### 3b. `output_evaluasi/hasil_evaluasi_tflite.txt` — evaluasi model.tflite (608 validasi, dataset sekarang)
> **PENTING:** Angka lama (77,14%) di file ini SALAH karena `evaluasi_tflite.py` memakai
> resize BICUBIC (default PIL), sedangkan model dilatih dengan resize **NEAREST**
> (default `tf.keras load_img`). Setelah diperbaiki ke NEAREST, hasil model.tflite
> naik ke **86,51%**. File sudah diperbarui.

- **Accuracy 86,51% | Precision 87,55% | Recall 86,51% | F1-score (weighted) 86,32% | F1 (macro) 86,33%** (608 validasi, model.tflite int8 21 MB)

Per kelas (evaluasi TFLite, 608 validasi, resize NEAREST):
| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| GMB 1 | 0,8571 | 0,9231 | 0,8889 | 52 |
| GMB 2 | 0,8039 | 0,8367 | 0,8200 | 49 |
| GMB 3 | 0,9259 | 0,9804 | 0,9524 | 51 |
| GMB 4 | 0,9412 | 0,6038 | 0,7356 | 53 |
| GMB 5 | 0,9091 | 1,0000 | 0,9524 | 50 |
| GMB 6 | 1,0000 | 0,9630 | 0,9811 | 54 |
| GMB 7 | 0,9714 | 0,7083 | 0,8193 | 48 |
| GMB 8 | 0,9048 | 0,8837 | 0,8941 | 43 |
| GMB 9 | 0,8913 | 0,7885 | 0,8367 | 52 |
| GMB 10 | 0,6984 | 0,8462 | 0,7652 | 52 |
| GMB 11 | 0,8421 | 0,8889 | 0,8649 | 54 |
| GMB TRI | 0,7619 | 0,9600 | 0,8496 | 50 |

### 3c. Model FINAL (kualitas terbaik yang ada di folder)
`MODEL_FINAL_ACC87.keras` / `best_model_final.keras` (arsitektur sama, 21,43 juta param, 21,37 juta trainable, full fine-tune Xception, Dense 256→128→12):
- **Accuracy 86,68% | Precision 87,92% | Recall 86,68% | F1 (weighted) 86,48% | F1 (macro) 86,53%** (608 validasi, resize NEAREST)
- Setelah konversi ke `model.tflite` (int8, 21 MB): **86,51% / 87,55% / 86,51% / 86,32% / 86,33%** (hanya turun 0,17 poin — aman).
- Model ini TIDAK bisa di-reproduce dari script (script aslinya tidak ada di folder), jadi jangan sebut konfigurasi training yang tidak tertelusuri.
- Notebook `xception.ipynb` (konfigurasi di bagian 2) menghasilkan 79,55% — itu model yang LEBIH RENDAH.

### 3d. Komparasi model pada dataset SAMPEL (dataset_sampel/, 180 citra = 144 train + 36 validasi, 15 citra/kelas)
Hasil training dengan setting SAMA (Adam lr 1e-3, 20 epoch, CE, freeze base):
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Xception | 44,44% | 33,06% | 44,44% | 36,25% |
| InceptionV3 | 41,67% | 39,02% | 41,67% | 35,99% |
| VGG16 | 41,67% | 36,81% | 41,67% | 36,30% |

### 3e. Komparasi model pada dataset PENUH (3066 citra, 608 validasi) — protokol sama
Protokol: 2 tahap — (1) head training base freeze (8 epoch, Adam lr 1e-3), (2) fine-tune 50 layer terakhir (10 epoch, Adam lr 1e-5). Focal loss (gamma=2, alpha=0,25), augmentasi ringan, seed 42. File: `output_evaluasi/hasil_evaluasi_full_{model}.txt`.
| Model | Size | Accuracy | Precision | Recall | F1w |
|---|---|---|---|---|---|
| VGG16 | 224 | 74,34% | 74,78% | 74,34% | 73,85% |
| InceptionV3 | 299 | 69,24% | 69,66% | 69,24% | 69,01% |
| Xception | 299 | 71,71% | 72,87% | 71,71% | 71,61% |
| Ensemble VGG16+Inception+Xception | — | 79,93% | 80,20% | 79,93% | 79,72% |

### 3f. Deep fine-tune (boost) & ensemble terbaik
Deep fine-tune: unfreeze SEMUA layer, Adam lr 3e-5, focal, augmentasi ringan, hingga 25 epoch (checkpoint terbaik). Xception naik 71,71% → **82,57%** (file `best_xception_boost.keras`, `hasil_boost_xception.txt`).

Kombinasi ensemble terbaik (rata-rata probabilitas, 608 validasi):
| Kombinasi | Acc | Prec | Recall | F1w |
|---|---|---|---|---|
| MODEL_FINAL_ACC87 (Xception) tunggal | 86,68% | 87,92% | 86,68% | 86,48% |
| FINAL87 + Xception-boost | **88,32%** | **89,33%** | **88,32%** | **88,29%** |
| FINAL87 + Xception-boost + TTA | 88,16% | 88,73% | 88,16% | 88,10% |
| FINAL87 + Xception-boost + VGG16 + Inception | 87,01% | 87,91% | 87,01% | 86,97% |

Kesimpulan jujur:
- Model tunggal terbaik: Xception **86,68%** (keras) / **86,51%** (tflite int8).
- Ensemble terbaik: dua model Xception = **88,32%**. Menambahkan VGG16/Inception yang lemah (69-74%) justru menurunkan ensemble.
- ~~Target 90%+ semua skor TIDAK tercapai pada dataset ini (CPU-only, ~18 jam training). Plateau dataset tampak di ~87-89%.~~ **SUPERSEDED / basi** — ditulis sebelum eksperimen stacking selesai. Dengan **stacking 6 CNN + meta-learner (RF/LogReg)** target 90%+ justru **TERCAPAI** (90,79% / 90,95%), lihat bagian 3g & 3h di bawah. Kesimpulan lama ini TIDAK berlaku lagi.
- Untuk Android tetap pakai `model.tflite` tunggal (86,51%) — ensemble 2 model tidak bisa langsung jadi 1 file tflite tanpa distilasi.

Ukuran model:
| Model | Parameter (base) | Ukuran file |
|---|---|---|
| VGG16 | 14,71 juta | 56,3 MB (.keras) |
| InceptionV3 | 21,80 juta | 84,5 MB (.keras) |
| Xception | 20,86 juta | 80,3 MB (.keras) |
| MODEL_FINAL_ACC87 | 21,43 juta | 82,2 MB (.keras) |
| model.tflite | — | **21,07 MB** (int8, kuantisasi weight) |

## 4. YANG TIDAK PERNAH ADA / TIDAK SESUAI (jangan dipakai, tidak tertelusuri ke file)
- Optimizer Nadam, SGD, RMSprop → **tidak pernah dijalankan** (hanya Adam).
- Eksperimen exp01–exp08 / EXP-04 → **tidak ada file hasilnya**.
- Split 70:15:15, testing 542 citra, seed 42 → **tidak ada di kode**.
- Angka 96,9% / 98,5% / 98,6% / 97,2% / 525/542 dst → **tidak ada di file hasil**.
- Waktu inferensi 104–119 ms, waktu training 48–72 menit → **belum pernah diukur**.
- Normalisasi -1..1 → **salah**; kode memakai rescale 1/255 → rentang **0..1**.
- EarlyStopping di tabel hyperparameter → **tidak dipakai** di xception.ipynb.
- ~~Dataset berlabel "daun teh" → salah, ini daun kelapa sawit (GMB = Ganoderma).~~ **DIBATALKAN — salah catat.** Dataset yang benar adalah **daun teh klon seri GMB (Gambung)**, sesuai label, abstrak, dan institusi PPTK Gambung. Klaim "kelapa sawit" pada baris ini keliru dan tidak dipakai.
- Angka 77,14% (hasil tflite lama) → **artifact BICUBIC resize**, sudah diperbaiki jadi 86,51%.

## 4b. TEMUAN PENTING: preprocessing Android WAJIB resize NEAREST
- Model dilatih dengan `tf.keras.load_img(..., interpolation='nearest')` → ukuran diubah dengan metode **NEAREST**.
- Pengujian (608 validasi, model sama): NEAREST=86,68% | BILINEAR=76,32% | BICUBIC=77,14%.
- Jika app Android memakai resize BILINEAR/BICUBIC (mis. `cv2.resize` default, atau `Bitmap.createScaledBitmap`), akurasi turun ~10 poin.
- App Android harus memakai resize **NEAREST** agar akurasi tetap ~86,5%. (Tidak ada source Android di folder ini — perlu dicek/peringatkan developer app.)

## 5. REFERENSI PAPER UNTUK PERBANDINGAN (boleh dipakai sebagai acuan)
- Suseno et al. (2023), Kinetik 8(1), DOI 10.22219/kinetik.v8i1.1592 → VGG16+Adam lr 0,01 = **75,55%**.
- Bezabh et al. (2024), Smart Agricultural Technology 7:100398, DOI 10.1016/j.atech.2024.100398 → Inception-v3 = **77,05%**; ResNet50 = 68,45%; ResNet152 = 67,23%; DenseNet121 = 75%.
- Indrawati (2023) GoogLeNet sawit 93,22% — angka tinggi, hati-hati jika dipakai sebagai pembanding.

## 3g. JALUR 90% — STACKING 6 CNN + RANDOM FOREST (out-of-fold, jujur)
- Masalah: single model Xception mentok 86,68%; ensemble rata-rata 88,4%.
- Solusi: stacking probabilitas 6 model (final87, xception_boost, vgg16_boost, vgg16, inception, xception) dengan meta-learner Random Forest (300 tree, seed 42).
- Hasil OUT-OF-FOLD (5-fold CV): Acc=90,79% P=90,80% R=90,79% F1w=90,72% F1m=90,76% — SEMUA >= 90%.
- In-sample = 100% (RF menghafal 608 data) -> TIDAK dilaporkan, angka yang valid = OOF.
- File: stacking_final.py, output_evaluasi/hasil_stacking_final.txt, stacking_rf.pkl, y_pred_stacking.npy.
- Per kelas terlemah masih GMB7 (F1 82,6%), GMB4 (84,0%), GMB10 (83,0%).
- Deployment Android: 6 model tflite + classifier (berat); model tunggal model.tflite tetap 86,51%.

## 3h. DEPLOYABLE 90% — STACKING 6 CNN + LOGISTIC REGRESSION
- Random Forest tidak bisa langsung ke tflite. Solusi: ganti meta-learner ke Logistic Regression -> bobot = satu Dense layer.
- Hasil OOF (5-fold): Acc=90,95% P=91,06% R=90,95% F1w=90,92% F1m=90,92% (SEMUA >= 90%).
- Verifikasi keras vs sklearn = 100% cocok; meta_stacking_lr.tflite hanya 5 KB.
- Per kelas terlemah: GMB7 (F1 84,8%), GMB10 (83,3%), GMB4 (86,0%).
- File: stacking_lr_final.py, hasil_stacking_lr_final.txt, lr_W.npy, lr_B.npy, meta_stacking_lr.keras, meta_stacking_lr.tflite.
- Distillation satu-Xception DIBERHENTIKAN: mandek (laptop tidur) & tidak melewati 86,68% -> single model tidak bisa 90%.
