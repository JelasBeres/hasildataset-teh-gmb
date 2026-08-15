import os
import time
import numpy as np
import tensorflow as tf
from PIL import Image

# ============================================================
# KONFIGURASI
# ============================================================
MODEL_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\model.tflite"
IMAGE_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\WhatsApp Image 2026-06-08 at 01.26.39.jpeg"
LABELS_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\labels.txt"
IMG_SIZE = 299

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_slow(text, delay=0.02):
    for char in text:
        print(char, end='', flush=True)
        time.sleep(delay)
    print()

def print_pixel_grid(image_array, size=10):
    """Menampilkan representasi ASCII/Angka dari sebagian kecil gambar"""
    print_slow(f"\n[+] Mengekstrak patch {size}x{size} pixel dari tengah gambar...")
    h, w, _ = image_array.shape
    start_y, start_x = h//2 - size//2, w//2 - size//2
    patch = image_array[start_y:start_y+size, start_x:start_x+size]
    
    print("-" * 50)
    for y in range(size):
        row_str = ""
        for x in range(size):
            # Ambil rata-rata RGB untuk visualisasi terminal
            val = int(np.mean(patch[y, x]))
            if val < 50: row_str += "XX"
            elif val < 100: row_str += "xx"
            elif val < 150: row_str += "::"
            elif val < 200: row_str += ".."
            else: row_str += "  "
        print(row_str + f" | Baris {y}")
        time.sleep(0.1)
    print("-" * 50)

def main():
    clear_screen()
    print("=" * 60)
    print(" VISUALISASI STEP-BY-STEP CNN XCEPTION TFLITE")
    print("=" * 60)
    
    # 1. LOAD LABELS
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r") as f:
            labels = [line.strip() for line in f.readlines() if line.strip()]
    else:
        labels = [f"Kelas {i}" for i in range(12)]

    # 2. LOAD TFLITE MODEL
    print_slow(f"\n[1] MEMUAT MODEL TFLITE: {os.path.basename(MODEL_PATH)}")
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    time.sleep(1)

    # 3. MEMUAT GAMBAR
    print_slow(f"\n[2] MEMBACA GAMBAR: {os.path.basename(IMAGE_PATH)}")
    if not os.path.exists(IMAGE_PATH):
        print(f"File gambar tidak ditemukan: {IMAGE_PATH}")
        return
        
    image = Image.open(IMAGE_PATH).convert("RGB")
    image_resized = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.array(image_resized)
    
    # Tampilkan Matrix Pixel Mentah (Visualisasi)
    print_pixel_grid(image_array, size=15)
    time.sleep(1)

    # 4. PREPROCESSING
    print_slow("\n[3] PREPROCESSING & NORMALISASI")
    print_slow("Rumus: Pixel_Baru = Pixel_Lama / 255.0")
    print_slow("Contoh perhitungan pada 1 pixel:")
    contoh_pixel = image_array[IMG_SIZE//2, IMG_SIZE//2]
    contoh_norm = contoh_pixel / 255.0
    print(f"   Raw RGB    : {contoh_pixel}")
    print(f"   Normalized : [{contoh_norm[0]:.4f}, {contoh_norm[1]:.4f}, {contoh_norm[2]:.4f}]")
    
    image_norm = np.array(image_array, dtype=np.float32) / 255.0
    image_input = np.expand_dims(image_norm, axis=0)
    time.sleep(1)

    # 5. FORWARD PASS (PROSES CNN)
    print_slow("\n[4] MASUK KE ARSITEKTUR XCEPTION (FORWARD PASS)")
    stages = [
        ("Entry Flow (Conv2D, SeparableConv2D)", "299x299x3 -> 74x74x728", 1.5),
        ("Middle Flow (16x Repeated Blocks)", "74x74x728 -> 74x74x728", 2.5),
        ("Exit Flow (SeparableConv2D)", "74x74x728 -> 10x10x2048", 1.5),
        ("Global Average Pooling", "10x10x2048 -> 1x2048 (Vektor Fitur)", 1.0),
        ("Dense Layer (Classifier Head)", "1x2048 -> 1x512 -> 1x256 -> 1x12", 1.0)
    ]
    
    for name, shape, delay in stages:
        print(f"   > Proses: {name:<40} | Dimensi: {shape}")
        time.sleep(delay)

    # Eksekusi TFLite sesungguhnya
    interpreter.set_tensor(input_details[0]["index"], image_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])[0]

    # 6. LOGITS & SOFTMAX
    print_slow("\n[5] PERHITUNGAN SOFTMAX & CONFIDENCE")
    print_slow("Mengubah Raw Output (Logits) menjadi Probabilitas (0 - 100%)")
    print("Rumus Softmax: exp(logit_i) / sum(exp(logits))")
    time.sleep(1)
    
    if not np.isclose(np.sum(output), 1.0, atol=1e-2):
        print_slow("Output berupa Logits, menghitung Softmax...")
        exp_preds = np.exp(output - np.max(output))
        probabilities = exp_preds / np.sum(exp_preds)
    else:
        print_slow("Output sudah berupa Probabilitas (Softmax diterapkan di model).")
        probabilities = output

    predicted_idx = np.argmax(probabilities)
    confidence = probabilities[predicted_idx] * 100.0

    print("-" * 60)
    for i, prob in enumerate(probabilities):
        label_name = labels[i] if i < len(labels) else f"Kelas {i}"
        marker = " <-- TERTINGGI" if i == predicted_idx else ""
        print(f"Kelas [{i:2d}]: {prob:.6f} -> {prob*100:6.2f}% | {label_name}{marker}")
        time.sleep(0.1)
    print("-" * 60)

    # 7. PENJELASAN F1-SCORE
    print_slow("\n[6] BAGAIMANA F1-SCORE DIHITUNG DARI PREDIKSI INI?")
    time.sleep(1)
    print(f"Model menebak gambar ini adalah: '{labels[predicted_idx]}'")
    print("Untuk menghitung F1-Score (Evaluasi), kita butuh 'Label Asli' (Ground Truth).")
    print("\n   Skenario A (True Positive):")
    print(f"   Jika label asli BENAR '{labels[predicted_idx]}', maka True Positive (TP) bertambah.")
    print("   Precision & Recall naik -> F1-Score ikut naik mendekati 100%.")
    
    print("\n   Skenario B (False Positive / False Negative):")
    print(f"   Jika label asli TERNYATA 'GMB Lain', maka:")
    print(f"   - '{labels[predicted_idx]}' mendapat False Positive (FP).")
    print(f"   - 'GMB Lain' mendapat False Negative (FN).")
    print("   Precision & Recall turun -> F1-Score akan anjlok.")
    
    print("\nRumus F1-Score: 2 * (Precision * Recall) / (Precision + Recall)")
    print("Nilai F1-Score keseluruhan didapat dengan mengakumulasi TP, FP, FN dari SELURUH gambar dataset uji.")

    print("\n" + "=" * 60)
    print(" VISUALISASI SELESAI")
    print("=" * 60)

if __name__ == "__main__":
    main()

