import os
import numpy as np
import tensorflow as tf
from PIL import Image

# ============================================================
# 1. PATH MODEL & LABELS
# ============================================================
MODEL_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\model.tflite"
LABELS_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\labels.txt"

# ============================================================
# 2. LOAD LABELS (DAFTAR NAMA KELAS)
# ============================================================
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
else:
    # Fallback daftar kelas default jika file labels.txt belum dibuat
    labels = [f"Kelas {i}" for i in range(12)]

# ============================================================
# 3. LOAD MODEL TFLITE
# ============================================================
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

IMG_HEIGHT = input_details[0]["shape"][1]
IMG_WIDTH = input_details[0]["shape"][2]

print("✅ Model TFLite berhasil dimuat")
print(f"Resolusi Input Model: {IMG_WIDTH} x {IMG_HEIGHT}")
print(f"Tipe Data Input     : {input_details[0]['dtype']}\n")

# ============================================================
# 4. FUNGSI PREDIKSI GAMBAR JUJUR
# ============================================================
def predict_image(image_path):
    # Bersihkan tanda kutip jika user copy path dari File Explorer
    clean_path = image_path.strip('"').strip("'")
    
    if not os.path.exists(clean_path):
        print(f"❌ Error: File tidak ditemukan di path: {clean_path}\n")
        return

    # Load & Preprocess Gambar Murni
    image = Image.open(clean_path).convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    
    image_array = np.array(image, dtype=np.float32) / 255.0
    
    if input_details[0]["dtype"] == np.uint8:
        image_array = np.array(image, dtype=np.uint8)
        
    image_array = np.expand_dims(image_array, axis=0)
    
    # Inferensi TFLite
    interpreter.set_tensor(input_details[0]["index"], image_array)
    interpreter.invoke()
    
    output = interpreter.get_tensor(output_details[0]["index"])
    prediction = output[0]
    
    # Garansi Softmax Murni (jika output berupa raw logits)
    if not np.isclose(np.sum(prediction), 1.0, atol=1e-2):
        exp_preds = np.exp(prediction - np.max(prediction))
        prediction = exp_preds / np.sum(exp_preds)
        
    predicted_idx = np.argmax(prediction)
    confidence = prediction[predicted_idx] * 100.0
    predicted_label = labels[predicted_idx] if predicted_idx < len(labels) else f"Kelas {predicted_idx}"

    # Tampilkan Hasil
    print("=" * 65)
    print("📊 HASIL PREDIKSI JUJUR MODEL TFLITE")
    print("=" * 60)
    print("Path Gambar     :", clean_path)
    print("Hasil Prediksi  :", predicted_label)
    print(f"Confidence Utama: {confidence:.2f}%")
    print("=" * 60)
    
    print("\nConfidence Lengkap Setiap Kelas:")
    for i, score in enumerate(prediction):
        label_name = labels[i] if i < len(labels) else f"Kelas {i}"
        indicator = "👈 (PREDIKSI)" if i == predicted_idx else ""
        print(f"  [{i:2d}] {label_name:<40} : {score * 100:6.2f}% {indicator}")
    print("=" * 60 + "\n")

# ============================================================
# 5. INTERAKTIF: MASUKKAN PATH GAMBAR LALU KELUAR OUTPUT
# ============================================================
if __name__ == "__main__":
    print("------------------------------------------------------------")
    print("  PROGRAM PREDIKSI & CONFIDENCE JUJUR (MODEL.TFLITE)")
    print("------------------------------------------------------------")
    
    # Contoh langsung testing path bawaan Anda
    DEFAULT_PATH = r"C:\Users\LENOVO\Downloads\hasildataset\hasildataset\WhatsApp Image 2026-06-08 at 01.26.39.jpeg"
    print(f"🔍 Menguji gambar default: {DEFAULT_PATH}\n")
    predict_image(DEFAULT_PATH)
    
    # Loop interaktif agar Anda bisa copy-paste path gambar terus menerus
    while True:
        user_input = input("Masukkan Path Gambar (atau ketik 'exit' / 'q' untuk keluar): ").strip()
        if user_input.lower() in ['exit', 'q', 'quit']:
            print("Terima kasih! Program selesai.")
            break
        if user_input:
            predict_image(user_input)
