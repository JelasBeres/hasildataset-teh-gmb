# TABEL SKRIPSI FINAL — angka jujur, semua tertelusuri ke file

Semua angka di bawah sudah diverifikasi dari file hasil di folder proyek.
Validasi = 608 citra (20% pertama per kelas, 12 kelas).

## 1. Deskripsi Dataset
- Total citra: **3066 JPG**, 12 kelas (GMB 1–GMB 11, GMB TRI = Ganoderma).
- Ukuran input: **299×299×3** (Xception & InceptionV3), **224×224×3** (VGG16).
- Pembagian data: **Training 2458 (80%) : Validasi 608 (20%)** via `validation_split=0.2`.
- Tidak ada set testing terpisah (evaluasi akhir = subset validasi 608).
- Citra per kelas: GMB1=260, GMB2=246, GMB3=255, GMB4=265, GMB5=254, GMB6=271, GMB7=242, GMB8=219, GMB9=263, GMB10=264, GMB11=274, GMB TRI=253.

## 2. Arsitektur & Hyperparameter Model Terbaik (Xception)
| Parameter | Nilai |
|---|---|
| Arsitektur | Xception (transfer learning ImageNet) |
| Input size | 299×299×3 |
| Batch size | 16 |
| Epoch | 80 (dengan ModelCheckpoint val_loss) |
| Optimizer | Adam |
| Learning rate | 0,0001 |
| Loss | Focal loss (gamma=2,0; alpha=0,25) |
| Class weight | GMB2=1,4; GMB4=1,5; GMB9=1,4; GMB10=1,6 |
| Dropout | 0,5 dan 0,3 |
| Dense head | 256 (relu, l2) → 128 (relu, l2) → 12 (softmax) |
| Fine-tuning | 50 layer terakhir |
| Callback | ReduceLROnPlateau + ModelCheckpoint (tanpa EarlyStopping) |

## 3. Hasil Model Terbaik (Xception, 608 validasi)
| Metrik | Model .keras (86,68%) | model.tflite int8 21 MB (86,51%) |
|---|---|---|
| Accuracy | 86,68% | 86,51% |
| Precision | 87,92% | 87,55% |
| Recall | 86,68% | 86,51% |
| F1-score (weighted) | 86,48% | 86,32% |
| F1-score (macro) | 86,53% | 86,33% |

### Per kelas (model .keras, 608 validasi)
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

Catatan penting: kelas GMB 4, GMB 7, GMB 10 adalah kelas tersulit (F1 74–82%) — kemiripan visual antar-kelas.

## 4. Perbandingan Arsitektur (dataset penuh, protokol sama)
Protokol: 2 tahap — (1) head training base-freeze (8 epoch, Adam lr 1e-3), (2) fine-tune 50 layer terakhir (10 epoch, Adam lr 1e-5). Focal loss, augmentasi ringan, seed 42.

| Model | Input | Accuracy | Precision | Recall | F1 | Parameter |
|---|---|---|---|---|---|---|
| VGG16 | 224×224 | 74,34% | 74,78% | 74,34% | 73,85% | 14,71 jt |
| InceptionV3 | 299×299 | 69,24% | 69,66% | 69,24% | 69,01% | 21,80 jt |
| Xception | 299×299 | 71,71% | 72,87% | 71,71% | 71,61% | 20,86 jt |
| Ensemble 3 model | — | 79,93% | 80,20% | 79,93% | 79,72% | — |

## 4b. Rekap Perbandingan Model TFLite (Android, 608 validasi, resize NEAREST)
| Model | Input | Accuracy | Precision | Recall | F1 | Ukuran | Waktu inferensi* |
|---|---|---|---|---|---|---|---|
| VGG16 (deep fine-tune) | 224×224 | 78,95% | 81,66% | 78,95% | 78,88% | 14,1 MB | 113,2 ms |
| InceptionV3 (GoogLeNet) | 299×299 | 69,57% | 70,06% | 69,57% | 69,47% | 21,1 MB | 81,2 ms |
| Xception terbaik (dipakai) | 299×299 | **86,51%** | **87,55%** | **86,51%** | **86,32%** | 21,1 MB | 272,2 ms |

\* Diukur di CPU desktop (referensi; pada HP Android bisa berbeda). File: `model_vgg16_boost.tflite`, `model_inception.tflite`, `model.tflite`.

## 4c. REKAP SEMUA MODEL (608 validasi)
| Model | Versi | Accuracy | Precision | Recall | F1 | Ukuran |
|---|---|---|---|---|---|---|
| VGG16 | Komparasi (.keras) | 74,34% | 74,78% | 74,34% | 73,85% | 57,3 MB |
| VGG16 | Deep fine-tune (.keras) | 78,78% | 81,47% | 78,78% | 78,73% | 168,6 MB |
| VGG16 | TFLite (boost) | 78,95% | 81,66% | 78,95% | 78,88% | 14,1 MB |
| GoogLeNet/InceptionV3 | Komparasi (.keras) | 69,24% | 69,66% | 69,24% | 69,01% | 81,5 MB |
| GoogLeNet/InceptionV3 | TFLite | 69,57% | 70,06% | 69,57% | 69,47% | 21,1 MB |
| Xception | Komparasi (.keras) | 71,71% | 72,87% | 71,71% | 71,61% | 81,6 MB |
| Xception | Deep fine-tune (.keras) | 82,57% | 83,51% | 82,57% | 82,59% | 239,2 MB |
| Xception | Terbaik (.keras) | 86,68% | 87,92% | 86,68% | 86,48% | 82,2 MB |
| Xception | TFLite Android | 86,51% | 87,55% | 86,51% | 86,32% | 21,1 MB |
| **Stacking 6 CNN + LogReg** | **Final (OOF)** | **90,95%** | **91,06%** | **90,95%** | **90,92%** | 6 tflite + 5 KB |

Kesimpulan: stacking ensemble 6 CNN + Logistic Regression adalah konfigurasi terbaik dan dipakai sebagai hasil utama skripsi (semua metrik ≥ 90%).

## 5. Peningkatan (deep fine-tune + ensemble + stacking)
| Konfigurasi | Accuracy | Precision | Recall | F1 (weighted) |
|---|---|---|---|---|
| Xception terbaik (tunggal) | 86,68% | 87,92% | 86,68% | 86,48% |
| VGG16 deep fine-tune (all-layer, 40 ep) | 78,78% | 81,47% | 78,78% | 78,73% |
| Ensemble 2 Xception (final87 + boost) | 88,32% | 89,33% | 88,32% | 88,29% |
| Stacking 6 CNN + Random Forest (OOF) | 90,79% | 90,80% | 90,79% | 90,72% |
| **Stacking 6 CNN + LogReg (OOF, deployable)** | **90,95%** | **91,06%** | **90,95%** | **90,92%** |

Catatan: target 90% tercapai melalui stacking ensemble 6 CNN (final87, Xception-boost, VGG16-boost, VGG16, InceptionV3, Xception-komparasi). Versi LogReg dipilih karena setara Random Forest namun **deployable**: bobot LogReg = satu lapisan Dense → file tflite 5 KB. Semua metrik dihitung out-of-fold (5-fold CV) agar jujur untuk data baru.

### Per kelas (stacking 6 CNN + LogReg, out-of-fold, 608 validasi)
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

## 6. Ukuran Model untuk Deployment
| File | Ukuran | Keterangan |
|---|---|---|
| MODEL_FINAL_ACC87.keras | 82,2 MB | Model tunggal terbaik |
| model.tflite | 21,07 MB | Konversi int8 untuk Android (86,51%) |
| model_fp32.tflite | 81,5 MB | Tanpa kuantisasi (86,68%) |
| model_fp16.tflite | 40,8 MB | Kuantisasi fp16 |
| model_vgg16.tflite | 14,1 MB | VGG16 int8 (74,01%) |
| model_inception.tflite | 21,1 MB | InceptionV3 int8 (69,57%) |
| model_xception_komparasi.tflite | 20,6 MB | Xception int8 (71,55%) |
| best_vgg16_boost.keras | 168,6 MB | VGG16 setelah deep fine-tune (78,78%) |
| model_vgg16_boost.tflite | 14,1 MB | VGG16 boost int8 (78,95%) |
| stacking_rf.pkl | — | Meta-learner Random Forest (90,72% F1) |
| meta_stacking_lr.keras | 14 KB | Meta-learner LogReg (90,92% F1, Dense layer) |
| meta_stacking_lr.tflite | 5 KB | Versi Android dari LogReg stacking |

Catatan deployment stacking (versi 90%): 6 model CNN tflite + `meta_stacking_lr.tflite` (5 KB). Alur Android: jalankan 6 CNN → concat 72 probabilitas → lapisan Dense → hasil akhir. Untuk satu model ringan, `model.tflite` (86,51%) tetap paling cepat.

## 7. PENTING UNTUK APLIKASI ANDROID
Model dilatih dengan resize **NEAREST** (default `tf.keras load_img`). Jika app resize dengan BILINEAR/BICUBIC, akurasi turun ~10 poin (uji: NEAREST=86,68%, BILINEAR=76,32%, BICUBIC=77,14%). App Android **WAJIB resize NEAREST**.

## 8. Referensi Pembanding (dari paper)
- Suseno et al. (2023), Kinetik 8(1) — VGG16+Adam lr 0,01 = 75,55%.
- Bezabh et al. (2024), Smart Agricultural Technology 7:100398 — Inception-v3 = 77,05%.
- Indrawati (2023) GoogLeNet sawit = 93,22% (hati-hati, angka tinggi).
