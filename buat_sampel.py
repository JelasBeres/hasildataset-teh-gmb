import os
import random
import shutil

SRC = "dataset"
DST = "dataset_sampel"
PER_CLASS = 15
SEED = 42

random.seed(SEED)

classes = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))

os.makedirs(DST, exist_ok=True)
print(f"Membuat {DST} dengan {PER_CLASS} gambar per kelas...")

for c in classes:
    all_files = []
    for root, _, files in os.walk(os.path.join(SRC, c)):
        for f in sorted(files):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                all_files.append(os.path.join(root, f))

    random.shuffle(all_files)
    sample = all_files[:PER_CLASS]

    out_dir = os.path.join(DST, c)
    os.makedirs(out_dir, exist_ok=True)
    for i, fp in enumerate(sample):
        dst = os.path.join(out_dir, f"{i:03d}_{os.path.basename(fp)}")
        shutil.copy(fp, dst)

    print(f"  {c[:22]:<24} sample={len(sample)}")

total = sum(1 for _, _, f in os.walk(DST) for _ in f)
print(f"\nTotal gambar sampel: {total}")
print(f"Validasi 20%: {int(total * 0.2)} | Training 80%: {total - int(total * 0.2)}")
